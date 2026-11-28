"""The LangGraph pipeline: this file only WIRES the agents together.

            +---------+     one researcher per jurisdiction (parallel, via Send)
  START --> | planner | ---> researcher x N ---> collect ---> writer --> verifier
            +---------+                                          ^          |
                                                                 |   fail   |  pass
                                                                 +----------+---> critic ---> finalize --> END
                                                                  (reflection      |  low score
                                                                   loop, capped)   +--> writer (again)

All decisions ("which step next?") live in routing.py; all work lives in the agent modules.
LangGraph is imported INSIDE build_graph so the rest of the project can be imported (and
tested) on a machine that does not have it installed.
"""
from jurismind import routing
from jurismind.critic import make_critic_node
from jurismind.deps import Dependencies
from jurismind.memo import finalize_node
from jurismind.planner import make_planner_node
from jurismind.researcher import make_researcher_node
from jurismind.sources import collect_node
from jurismind.state import JurisMindState
from jurismind.verifier import make_verifier_node
from jurismind.writer import make_writer_node


def build_graph(deps: Dependencies):
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Send

    builder = StateGraph(JurisMindState)

    # --- the nodes (agents and deterministic steps) --------------------------------
    builder.add_node("planner", make_planner_node(deps.llm))                 # LLM agent (fast model)
    builder.add_node("researcher", make_researcher_node(deps))               # LLM agent + tools, x N in parallel
    builder.add_node("collect", collect_node)                                # plain code: merge, trim, label
    builder.add_node("writer", make_writer_node(deps.llm))                   # LLM agent (big model)
    builder.add_node("verifier", make_verifier_node(deps.courtlistener))     # plain code, NO LLM
    builder.add_node("critic", make_critic_node(deps.llm))                   # LLM-as-judge + coverage metric
    builder.add_node("finalize", finalize_node)                              # plain code: assemble the memo

    # --- the edges -----------------------------------------------------------------
    def fan_out(state):
        # One Send per jurisdiction: LangGraph runs these researcher nodes in parallel.
        return [Send("researcher", payload) for payload in routing.fan_out_payloads(state)]

    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", fan_out, ["researcher"])
    builder.add_edge("researcher", "collect")        # waits until ALL researchers are done
    builder.add_conditional_edges("collect", routing.route_after_collect,
                                  {"writer": "writer", "finalize": "finalize"})
    builder.add_edge("writer", "verifier")
    builder.add_conditional_edges("verifier", routing.route_after_verifier,
                                  {"writer": "writer", "critic": "critic", "finalize": "finalize"})
    builder.add_conditional_edges("critic", routing.route_after_critic,
                                  {"writer": "writer", "finalize": "finalize"})
    builder.add_edge("finalize", END)
    return builder.compile()
