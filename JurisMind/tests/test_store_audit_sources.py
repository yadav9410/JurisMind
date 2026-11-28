import unittest
from dataclasses import replace

from jurismind.audit import (build_audit_trail, coverage_ratio, coverage_score, extract_tags,
                             strip_tags)
from jurismind.sources import fit_to_budget, format_source, format_sources
from jurismind.state import Evidence
from jurismind.store import Chunk, PassageStore, split_text
from jurismind.textutil import estimate_tokens


def ev(label=None, jur="California", title="Edwards v. Arthur Andersen LLP", text="Section 16600 voids non-competes.",
       citation="44 Cal. 4th 937", eid="cl-1"):
    return Evidence(evidence_id=eid, jurisdiction=jur, source_type="case", title=title, url="https://x/" + eid,
                    text=text, citation=citation, date_filed="2008-08-07", court="California Supreme Court",
                    label=label)


class StoreTests(unittest.TestCase):
    def test_split_text_overlaps_and_respects_size(self):
        text = " ".join(f"word{i}" for i in range(400))
        chunks = split_text(text, size=300, overlap=50)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c) <= 300 for c in chunks))
        self.assertIn(chunks[0].split()[-1], chunks[1])  # overlap carries words forward

    def test_keyword_backend_ranks_relevant_chunk_first(self):
        store = PassageStore(use_chroma=False)
        store.add([Chunk("The court discussed venue and procedural history at length.", {"evidence_id": "a"}),
                   Chunk("Noncompete covenants restraint of trade section 16600 void employee.", {"evidence_id": "a"}),
                   Chunk("Damages calculation for breach of the lease agreement.", {"evidence_id": "b"})])
        top = store.query("non-compete restraint of trade 16600", k=1)
        self.assertIn("16600", top[0].text)

    def test_where_filter_limits_to_one_case(self):
        store = PassageStore(use_chroma=False)
        store.add([Chunk("restraint of trade section 16600 alpha", {"evidence_id": "a"}),
                   Chunk("restraint of trade section 16600 beta", {"evidence_id": "b"})])
        out = store.query("restraint of trade", k=5, where={"evidence_id": "b"})
        self.assertEqual([c.meta["evidence_id"] for c in out], ["b"])

    def test_empty_store_returns_nothing(self):
        self.assertEqual(PassageStore(use_chroma=False).query("anything"), [])

    def test_missing_chroma_falls_back_gracefully(self):
        import sys
        from unittest.mock import patch
        with patch.dict(sys.modules, {"chromadb": None}):      # makes `import chromadb` fail
            store = PassageStore(use_chroma=True)
        self.assertEqual(store.backend, "keyword")
        self.assertIn("Chroma unavailable", store.backend_note)
        store.add([Chunk("restraint of trade section 16600", {"evidence_id": "a"})])
        self.assertEqual(len(store.query("restraint of trade")), 1)


class AuditTests(unittest.TestCase):
    DRAFT = (
        "## Question Presented\nIs the covenant enforceable under California law in this deal?\n\n"
        "## Analysis\n### California\n"
        "California voids most employee non-competes under section 16600 [E1]. "
        "The court rejected a narrow-restraint exception in that case [E1][E2]. "
        "This sentence makes a legal claim but carries no tag at all.\n\n"
        "| Jurisdiction | Rule | Risk |\n|---|---|---|\n| California | Void by statute [E1] | High |\n"
    )

    def test_extract_tags_handles_all_forms(self):
        self.assertEqual(extract_tags("a [E1] b [E2, E3] c [E4][E5]"), ["E1", "E2", "E3", "E4", "E5"])
        self.assertEqual(strip_tags("Rule applies [E1][E2]."), "Rule applies .")

    def test_coverage_ignores_deal_sections_and_counts_tagged_share(self):
        ratio = coverage_ratio(self.DRAFT)
        self.assertAlmostEqual(ratio, 3 / 4)   # 2 tagged sentences + 1 tagged table row, 1 untagged sentence
        self.assertEqual(coverage_score(0.75), 4)
        self.assertEqual(coverage_score(0.95), 5)
        self.assertEqual(coverage_score(0.1), 1)

    def test_audit_trail_maps_claims_to_sources(self):
        sources = [ev("E1"), ev("E2", title="Other v. Case", eid="cl-2", citation=None)]
        rows = build_audit_trail(self.DRAFT, sources)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1]["sources"][1]["label"], "E2")
        self.assertEqual(rows[0]["sources"][0]["title"], "Edwards v. Arthur Andersen LLP")
        self.assertNotIn("[E1]", rows[0]["claim"])


class SourcesTests(unittest.TestCase):
    def test_format_source_includes_label_citation_and_text(self):
        out = format_source(ev("E7"))
        self.assertIn("[E7] Edwards v. Arthur Andersen LLP, 44 Cal. 4th 937 (2008)", out)
        self.assertIn("Section 16600", out)

    def test_missing_citation_is_stated_explicitly(self):
        self.assertIn("no reporter citation", format_source(ev("E1", citation=None)))

    def test_fit_to_budget_shortens_then_drops_and_keeps_every_jurisdiction(self):
        long_text = "word " * 400
        groups = {j: [ev(None, jur=j, text=long_text, eid=f"{j}{i}") for i in range(3)]
                  for j in ("California", "New York", "Texas")}
        out = fit_to_budget(groups, budget_tokens=900)
        flat = [e for items in out.values() for e in items]
        self.assertLessEqual(estimate_tokens(format_sources([replace(e, label="E1") for e in flat])), 900)
        self.assertTrue(all(len(items) >= 1 for items in out.values()))

    def test_small_evidence_is_left_alone(self):
        groups = {"California": [ev(None)]}
        out = fit_to_budget(groups, budget_tokens=5000)
        self.assertEqual(out["California"][0].text, "Section 16600 voids non-competes.")


if __name__ == "__main__":
    unittest.main()
