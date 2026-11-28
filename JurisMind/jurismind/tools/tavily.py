"""Statute search through Tavily (OPTIONAL).

CourtListener only has case law, so statutes come from here: we ask Tavily to search ONLY
official/trusted legal websites (see STATUTE_DOMAINS in config.py). If no TAVILY_API_KEY is
set, `enabled` is False and the researchers simply skip statute search.

Tavily is a plain REST API, so we use `requests` (no extra package to install).
Free tier: 1,000 credits/month; a "basic" search costs 1 credit.
"""
from __future__ import annotations

import hashlib
from typing import Optional

import requests

from jurismind import config
from jurismind.state import Evidence
from jurismind.textutil import shorten

TAVILY_URL = "https://api.tavily.com/search"


class StatuteSearch:
    def __init__(self, api_key: Optional[str] = None, session: Optional[requests.Session] = None):
        self.api_key = api_key if api_key is not None else config.TAVILY_API_KEY
        self.session = session or requests.Session()
        self._cache: dict[tuple, list[Evidence]] = {}   # in-memory, saves credits on repeats

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def search(self, query: str, jurisdiction: str, max_results: int = 2) -> list[Evidence]:
        """Return up to `max_results` statute pages as Evidence (source_type='statute')."""
        if not self.enabled:
            return []
        key = (query, jurisdiction, max_results)
        if key in self._cache:
            return self._cache[key]

        body = {
            "query": query,
            "search_depth": "basic",
            "max_results": max_results,
            "include_domains": config.STATUTE_DOMAINS.get(jurisdiction, []) or None,
        }
        body = {k: v for k, v in body.items() if v is not None}
        resp = self.session.post(
            TAVILY_URL,
            json=body,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=30,
        )
        resp.raise_for_status()
        results = []
        for item in (resp.json().get("results") or [])[:max_results]:
            url = item.get("url") or ""
            results.append(
                Evidence(
                    evidence_id="web-" + hashlib.sha1(url.encode()).hexdigest()[:10],
                    jurisdiction=jurisdiction,
                    source_type="statute",
                    title=item.get("title") or url,
                    url=url,
                    text=shorten(item.get("content") or "", config.PASSAGE_CHARS),
                )
            )
        self._cache[key] = results
        return results
