"""Shared fakes for the offline tests: a scripted LLM, a fake CourtListener, and a
PlainGraph that runs the SAME node functions and routing as graph.py without LangGraph."""
import re

from jurismind import routing
from jurismind.critic import make_critic_node
from jurismind.deps import Dependencies
from jurismind.llm import LLMError
from jurismind.memo import finalize_node
from jurismind.planner import make_planner_node
from jurismind.researcher import make_researcher_node
from jurismind.sources import collect_node
from jurismind.state import Citation, Evidence
from jurismind.store import PassageStore
from jurismind.tools.courtlistener import CourtListenerBudgetError
from jurismind.verifier import make_verifier_node
from jurismind.writer import make_writer_node

CA_URL = "https://www.courtlistener.com/opinion/4772471/ixchel-pharma-llc-v-biogen-inc/"
NY_URL = "https://www.courtlistener.com/opinion/2000002/bdo-seidman-v-hirshberg/"
TX_URL = "https://www.courtlistener.com/opinion/3000003/marsh-usa-inc-v-cook/"

LONG_OPINION = (
    "Procedural history and background facts about the parties and the contract at issue. " * 6
    + "Business and Professions Code section 16600 provides that every contract by which anyone is restrained "
      "from engaging in a lawful profession, trade, or business is to that extent void, and courts apply a "
      "rule of reason only to contracts between businesses, not to employee non-compete covenants. " * 2
    + "Further discussion of damages and the standard of review on appeal. " * 6
)


def case(eid, jur, title, cite, url, text, opinion_id=None):
    return Evidence(evidence_id=f"cl-{eid}", jurisdiction=jur, source_type="case", title=title, url=url,
                    text=text, citation=cite, date_filed="2020-08-03", court=f"{jur} Supreme Court",
                    opinion_id=opinion_id)


SNIPPET = ("The court considered whether the covenant not to compete is enforceable and applied the governing "
           "reasonableness test to the employee restriction at issue in this case, citing the controlling statute.")


def default_results():
    return {
        "California": [case(4772471, "California", "Ixchel Pharma, LLC v. Biogen, Inc.", "9 Cal. 5th 1130", CA_URL,
                            "Section 16600 voids restraints on trade. " + SNIPPET, opinion_id=111)],
        "New York": [case(2000002, "New York", "BDO Seidman v. Hirshberg", "93 N.Y.2d 382", NY_URL, SNIPPET)],
        "Texas": [case(3000003, "Texas", "Marsh USA Inc. v. Cook", "354 S.W.3d 764", TX_URL, SNIPPET)],
    }


class FakeCL:
    """Fake CourtListener: canned search results and a lookup that knows three real cases."""
    KNOWN = {
        "9 Cal. 5th 1130": ("Ixchel Pharma, LLC v. Biogen, Inc.", CA_URL),
        "93 N.Y.2d 382": ("BDO Seidman v. Hirshberg", NY_URL),
        "354 S.W.3d 764": ("Marsh USA Inc. v. Cook", TX_URL),
    }
    UNKNOWN = ["999 Cal. 4th 123"]

    def __init__(self, results=None, texts=None, lookup_error=None):
        self.results = default_results() if results is None else results
        self.texts = {111: LONG_OPINION} if texts is None else texts
        self.lookup_error = lookup_error
        self.network_calls = 0
        self.cache_hits = 0
        self.lookups = 0
        self.fetched = []         # opinion ids whose full text was downloaded

    def search_opinions(self, query, jurisdiction, courts=None, max_results=5, filed_after=None):
        self.network_calls += 1
        return list(self.results.get(jurisdiction, []))

    def get_opinion_text(self, opinion_id, max_chars=8000):
        self.network_calls += 1
        self.fetched.append(opinion_id)
        return self.texts.get(opinion_id, "")[:max_chars]

    def lookup_citations(self, text):
        self.lookups += 1
        if self.lookup_error:
            raise self.lookup_error
        out = []
        for cite, (name, url) in self.KNOWN.items():
            if cite in text:
                out.append(Citation(raw=cite, status="verified", matched_url=url, matched_case_name=name))
        for cite in self.UNKNOWN:
            if cite in text:
                out.append(Citation(raw=cite, status="not_found", detail="Citation not found"))
        return out


class FakeLLM:
    """Scripted LLM. Writer outputs are popped in order; JSON replies are looked up by label."""
    def __init__(self, drafts, critic=None, planner="default", fail_planner=False):
        self.drafts = list(drafts)
        self.critic = list(critic) if critic is not None else []
        self.planner = planner
        self.fail_planner = fail_planner
        self.calls = []           # (label, user_prompt)
        self.tokens_used = 4321
        self.calls_count = 0

    @property
    def calls_made(self):
        return len(self.calls)

    def ask(self, system, user, **kw):
        label = kw.get("label", "")
        self.calls.append((label, user))
        if label.startswith("writer"):
            return self.drafts.pop(0) if len(self.drafts) > 1 else self.drafts[0]
        raise AssertionError(f"unexpected ask() for label {label}")

    def ask_json(self, system, user, **kw):
        label = kw.get("label", "")
        self.calls.append((label, user))
        if label == "planner":
            if self.fail_planner:
                raise LLMError("planner down")
            if self.planner == "default":
                return {"sub_issues": ["Enforceability of employee non-competes"],
                        "tasks": [{"jurisdiction": "California", "focus": "section 16600"},
                                  {"jurisdiction": "new york", "focus": "reasonableness test"},
                                  {"jurisdiction": "Texas", "focus": "ancillary agreement rule"}]}
            return self.planner
        if label.startswith("queries"):
            return {"case_queries": ['"section 16600" "restraint of trade"'], "statute_query": "non-compete statute"}
        if label == "critic":
            if self.critic:
                return self.critic.pop(0) if len(self.critic) > 1 else self.critic[0]
            return {"completeness": 5, "legal_accuracy": 4, "feedback": "", "unsupported_claims": []}
        raise AssertionError(f"unexpected ask_json() for label {label}")

    def count(self, prefix):
        return sum(1 for label, _ in self.calls if label.startswith(prefix))


def make_deps(llm, cl=None):
    return Dependencies(llm=llm, courtlistener=cl or FakeCL(),
                        store_factory=lambda: PassageStore(use_chroma=False), statutes=None)


class PlainGraph:
    """Test double for the compiled LangGraph: same nodes, same routing, same stream() shape."""
    def __init__(self, deps):
        self.nodes = {
            "planner": make_planner_node(deps.llm), "researcher": make_researcher_node(deps),
            "collect": collect_node, "writer": make_writer_node(deps.llm),
            "verifier": make_verifier_node(deps.courtlistener), "critic": make_critic_node(deps.llm),
            "finalize": finalize_node,
        }

    def stream(self, state0, config=None, stream_mode=None):
        state = dict(state0)

        def step(node, arg):
            update = self.nodes[node](arg)
            for key, value in update.items():
                state[key] = (list(state.get(key, [])) + list(value)) if key in ("evidence", "log", "warnings") else value
            yield ("updates", {node: update})
            yield ("values", dict(state))

        yield from step("planner", state)
        for payload in routing.fan_out_payloads(state):
            yield from step("researcher", payload)
        yield from step("collect", state)
        nxt = routing.route_after_collect(state)
        while nxt != "finalize":
            if nxt == "writer":
                yield from step("writer", state)
                yield from step("verifier", state)
                nxt = routing.route_after_verifier(state)
            else:  # critic
                yield from step("critic", state)
                nxt = routing.route_after_critic(state)
        yield from step("finalize", state)


GOOD_DRAFT = """## Question Presented
Are the employee non-compete covenants in the target's agreements enforceable in California, New York and Texas?

## Short Answer
California voids most employee non-competes under section 16600 [E1]. New York enforces only reasonable restraints tied to a legitimate interest [E3]. Texas enforces reasonable covenants that are ancillary to an enforceable agreement [E4].

## Facts and Assumptions
The target employs staff in three states and uses a standard non-compete covenant.

## Analysis
### California
Ixchel Pharma, LLC v. Biogen, Inc., 9 Cal. 5th 1130 (2020) discusses section 16600 and restraints on trade [E1].
### New York
BDO Seidman v. Hirshberg, 93 N.Y.2d 382 (1999) applies a reasonableness test to the restriction [E3].
### Texas
Marsh USA Inc. v. Cook, 354 S.W.3d 764 (2011) addresses reasonable covenants not to compete [E4].

## Cross-Jurisdiction Comparison
| Jurisdiction | Rule | Risk | Key authority |
|---|---|---|---|
| California | Void by statute [E1] | High | Ixchel [E1] |
| New York | Reasonableness test [E3] | Medium | BDO Seidman [E3] |
| Texas | Reasonableness test [E4] | Medium | Marsh [E4] |

## Risk Assessment and Recommendations
- Remove California non-competes from the deal assumptions and rely on other protections [E1].
- Review New York covenants for a documented legitimate business interest [E3].
- Confirm Texas covenants are ancillary to an otherwise enforceable agreement [E4].
"""

BAD_DRAFT = GOOD_DRAFT.replace(
    "Ixchel Pharma, LLC v. Biogen, Inc., 9 Cal. 5th 1130 (2020) discusses section 16600 and restraints on trade [E1].",
    "Smith v. Imaginary Corp., 999 Cal. 4th 123 (2031) discusses section 16600 and restraints on trade [E1].")
