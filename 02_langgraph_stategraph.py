"""
LangGraph internals demo — no API key needed.

StateGraph.compile() returns a CompiledStateGraph, which IS a Pregel
instance (langgraph/graph/state.py -> langgraph/pregel/main.py).
Pregel runs nodes in discrete "super-steps" (PregelLoop.tick(), in
langgraph/pregel/_loop.py) until no channel has pending writes.

This graph has a fan-out/fan-in shape so you can see two nodes land in
the SAME super-step (they run in parallel because neither depends on
the other's output).
"""

import operator
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    # operator.add is the *reducer*: each node's return value is combined
    # into the channel with this function instead of overwriting it.
    log: Annotated[list[str], operator.add]


def node_a(state: State) -> dict:
    return {"log": ["A ran"]}


def node_b(state: State) -> dict:
    return {"log": ["B ran"]}


def node_c(state: State) -> dict:
    return {"log": [f"C ran, saw: {state['log']}"]}


builder = StateGraph(State)
builder.add_node("A", node_a)
builder.add_node("B", node_b)
builder.add_node("C", node_c)

builder.add_edge(START, "A")
builder.add_edge(START, "B")   # A and B both start from START -> same super-step
builder.add_edge("A", "C")
builder.add_edge("B", "C")     # C waits for both A and B before its super-step
builder.add_edge("C", END)

graph = builder.compile()

print("type(graph) ->", type(graph))          # CompiledStateGraph
print("class hierarchy ->", [c.__name__ for c in type(graph).__mro__])
print("Pregel is in there:", "Pregel" in [c.__name__ for c in type(graph).__mro__])

result = graph.invoke({"log": []})
print("final state ->", result)

print("\n--- streaming per super-step (debug mode shows the BSP execution) ---")
for step in graph.stream({"log": []}):
    print(step)
