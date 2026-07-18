"""
Live LangGraph tool-calling agent -- needs a real key in .env.

create_agent (langchain.agents, built on langgraph.prebuilt) builds
exactly the graph shape from 02_langgraph_stategraph.py: an "agent" node
(calls the LLM) and a "tools" node (executes tool calls), wired in a
loop, then StateGraph.compile() returns a CompiledStateGraph -- a Pregel
program. We print the compiled graph structure so you can see the
node/edge layout create_agent actually built, then run one live turn
with tool calls.
"""

from langchain_core.tools import tool

from model_picker import get_chat_model


@tool
def get_weather(city: str) -> str:
    """Return a canned weather report for a city (stand-in for a real API call)."""
    fake_data = {
        "san francisco": "58F, foggy",
        "new york": "82F, humid",
        "london": "64F, light rain",
    }
    return fake_data.get(city.lower(), "72F, clear (no data for that city)")


provider, llm = get_chat_model()
print(f"Using provider: {provider}")

from langchain.agents import create_agent  # noqa: E402 (after provider print)

graph = create_agent(llm, tools=[get_weather])

print("type(graph) ->", type(graph))
print("nodes ->", list(graph.get_graph().nodes.keys()))
print("edges ->", [(e.source, e.target) for e in graph.get_graph().edges])

result = graph.invoke(
    {"messages": [("human", "What's the weather in London right now?")]}
)

print("\n--- final message ---")
print(result["messages"][-1].content)

print("\n--- full transcript (see the tool-call super-step) ---")
for m in result["messages"]:
    print(f"[{m.type}] {getattr(m, 'content', '') or m.additional_kwargs}")
