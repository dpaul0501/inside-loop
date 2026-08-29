# Anatomy of an Agent: A Four-Chapter Field Guide

What an agent actually is, traced all the way down — from "an LLM plus a loop" through real framework source, into a five-way architecture comparison, back through the 35-year history of the scheduler underneath it, and out the other side into the engineering minutiae of building one in production. Four chapters, each standalone-readable, each building on the last.

| # | Chapter | What it covers | Read this if... |
|---|---|---|---|
| 1 | [**Anatomy of an Agent**](ch1-anatomy-of-an-agent.md)<br>Concept → LangChain → LangGraph → OpenClaw | What an agent is (memory, tools, the loop), the ReAct pattern, then the same idea traced through real source: LangChain's `Runnable`, LangGraph's `Pregel` graph, OpenClaw's harness, connectors, skills, and steering. The main talk — 30-40 min core, with clearly marked optional depth. | You want the concept-to-code walkthrough, or you're presenting this live. |
| 2 | [**Multi-Agent Architectures**](ch2-multi-agent-architectures.md)<br>Bare Python → LangChain → Strands → LangGraph → CrewAI | One running example — **TripSage**, a multi-agent travel planner (Orchestrator + 5 specialists, tools, KB, KG, memory, skills) — built five different ways, so the real differences between frameworks show up as code, not adjectives. | You need to decide between frameworks, or explain why "just write a while loop" stops working at scale. |
| 3 | [**Pregel and BSP**](ch3-pregel-and-bsp.md)<br>One Idea, Four Reincarnations Across 35 Years | Starts at Valiant's actual 1990 problem, follows the same superstep idea through graph processing (Pregel), distributed ML (parameter servers), and agent orchestration (LangGraph) — three unrelated fields independently rediscovering the same shape. | Someone asks "why is it called a superstep" and you want the real answer, not a plausible-sounding one. |
| 4 | [**Graph Engineering**](ch4-graph-engineering.md)<br>A Field Guide to Every Primitive | The how, not the why: custom reducers and the associativity gotcha, `Send` for dynamic fan-out, static vs. dynamic `interrupt()` (and the resume-reruns-the-node trap), subgraph schema boundaries, time-travel, node caching, and testing a graph without a live model. Every primitive grounded in TripSage code. | You're actually building one and want the failure modes before you hit them, not after. |

**Reading order:** 1 → 2 → 3 → 4, though each chapter names what it assumes up front and links back, so starting anywhere and following the links works too. Chapter 1 is the only one built for live delivery — it has its own timeboxed agenda and marks exactly what to cut if you're short on time; 2–4 are reference depth, not a talk script.

---

## Also in this repo

- **`ch1_*`/`02_*`/`03_*` example scripts** — `01_langchain_lcel.py`, `02_langgraph_stategraph.py`, `03_openclaw_harness.ts`: minimal, runnable proof of the claims in Chapter 1 (LCEL composition, Pregel super-steps via `graph.stream()`, the real `AgentHarness` registration shape). Numbered by which section of Chapter 1 they support, not by reading order relative to the chapters.
- **`examples/`** — live versions of the same demos against your own Anthropic/OpenAI/Groq key (`model_picker.py`, `01_lcel_chain_live.py`, `02_langgraph_agent_live.py`).
- **`figures/`** — standalone SVG diagrams referenced from Chapter 2 (TripSage's topology, the snapshot-vs-replay durability contrast) — kept as separate files rather than inline SVG so they render on GitHub and in any markdown viewer, not just ones with raw-HTML passthrough.
