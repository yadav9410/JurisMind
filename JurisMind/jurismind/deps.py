"""The 'toolbox' handed to every agent.

Agents never create their own API clients; they receive them here. That makes the code
easy to test (we pass fakes) and keeps API keys in one place.
"""
from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class Dependencies:
    llm: Any                         # jurismind.llm.LLMClient (or a test fake)
    courtlistener: Any               # jurismind.tools.courtlistener.CourtListenerClient
    store_factory: Callable[[], Any] # returns a fresh PassageStore (vector store) when called
    statutes: Optional[Any] = None   # jurismind.tools.tavily.StatuteSearch (optional)
