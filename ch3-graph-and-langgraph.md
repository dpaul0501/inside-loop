**[◀ Index](README.md)** · **[◀ Chapter 2](ch2-loop-engineering.md)** · **Chapter 3 of 8** · **[Chapter 4 — Graph Engineering ▶](ch4-graph-engineering.md)**

# Chapter 3 · Graph & LangGraph: the Loop, Formalized

Chapter 2 closed on a pattern: every loop-engineering framework eventually reaches for a graph to solve the same five problems. This chapter covers the first and most thoroughly-traced one — LangGraph — as **one specific instance** of graph engineering, not the discipline itself. Chapter 4 takes the general shape apart; this chapter is about what LangGraph, concretely, chose to build.

---

## Repo

[github.com/langchain-ai/langgraph](https://github.com/langchain-ai/langgraph) (branch `main`)

```
libs/
├── langgraph/langgraph/
│   ├── graph/            <- StateGraph, MessageGraph (the builder API)
│   ├── pregel/            <- the actual execution engine
│   │   ├── main.py         <- class Pregel (base runtime)
│   │   └── _loop.py        <- class PregelLoop, tick() = one super-step
│   ├── channels/          <- state reducers (how updates get merged)
│   └── func/              <- @entrypoint / @task functional API
├── prebuilt/              <- create_react_agent / create_agent and friends
├── checkpoint*/           <- persistence backends (memory, sqlite, postgres)
└── sdk-py/, sdk-js/
```

## 1. A compiled graph is still a `Runnable` — plus cycles

[`StateGraph.compile`](https://github.com/langchain-ai/langgraph/blob/main/libs/langgraph/langgraph/graph/state.py#L1164) returns a `CompiledStateGraph`, whose real MRO is:

```
CompiledStateGraph → Pregel → PregelProtocol → Runnable → ABC → Generic → object
```

(confirmed live in `02_langgraph_stategraph.py`) — it *is* a `Runnable`, so it still has `.invoke()` / `.stream()` / `.batch()`. LangGraph is built **on top of** Chapter 1's layer, not next to it. The difference is that its nodes are connected by a graph with **edges that can point backward** — exactly the cycle a plain `RunnableSequence` couldn't express. `create_agent` builds precisely the ReAct shape from Chapter 2: a `model` node, a `tools` node, and a conditional edge routing `tools → model` whenever the last message has a pending tool call.

Strip the cycle out for a second and a graph's branching shapes aren't new — they're the ones workflow-modeling research catalogued decades before agents existed ([van der Aalst et al., Workflow Patterns, 2003](http://www.workflowpatterns.com/)): **sequence** (one node then another — a chain, just drawn as boxes), **AND-split / fan-out** (one node's output makes several independent nodes ready at once — `Send`, in Chapter 4's vocabulary), **AND-join / synchronization** (several branches converge and the next node waits for *all* of them — a reducer combining simultaneous writes), **XOR-split / exclusive choice** (exactly one of several branches fires, based on state — a conditional edge), and **XOR-join / simple merge** (multiple possible paths reconverge without waiting, since only one was ever going to fire). A `StateGraph` is built entirely out of these five shapes, wired together in whatever combination the problem needs — TripSage's Orchestrator fanning out to Flight and Hotel is an AND-split; Budget Agent's route back to Orchestrator versus onward to booking is an XOR-split. The one pattern in that same 2003 catalog that a *DAG-only* scheduler like Airflow explicitly refuses to run is **arbitrary cycles** — tools → model → tools again — which is precisely Chapter 1's `Runnable` problem restated in workflow-pattern vocabulary, and precisely what Section 2's Pregel scheduler is built to allow safely, one barrier at a time, instead of an unstructured loop.

## 2. The execution model: Pregel super-steps

The scheduler is Google's **Pregel** — bulk-synchronous parallel (BSP). Each "tick" runs every node whose inputs became ready, in parallel, then checkpoints, then recomputes what's ready next.

[`PregelLoop.tick`](https://github.com/langchain-ai/langgraph/blob/main/libs/langgraph/langgraph/pregel/_loop.py#L599-L681):

```python
# libs/langgraph/langgraph/pregel/_loop.py, lines 599-681 (trimmed)

def tick(self) -> bool:
    """Execute a single iteration of the Pregel loop."""
    if self.step > self.stop:
        self.status = "out_of_steps"
        return False

    self.tasks = prepare_next_tasks(
        self.checkpoint, self.checkpoint_pending_writes, self.nodes,
        self.channels, self.managed, self.config, self.step, self.stop,
        for_execution=True, manager=self.manager, store=self.store,
        checkpointer=self.checkpointer, trigger_to_nodes=self.trigger_to_nodes,
        updated_channels=self.updated_channels, retry_policy=self.retry_policy,
        cache_policy=self.cache_policy,
    )

    if not self.tasks:
        self.status = "done"
        return False

    if self.interrupt_before and should_interrupt(self.checkpoint, self.interrupt_before, self.tasks.values()):
        self.status = "interrupt_before"
        raise GraphInterrupt()

    return True
```

Our fan-out/fan-in demo graph, and which nodes land in which super-step:

```mermaid
flowchart LR
    START((START)) --> A[Node A]
    START --> B[Node B]
    A --> C[Node C]
    B --> C
    C --> END((END))
```

`A` and `B` both depend only on `START`, so they land in the **same** super-step (run in parallel); `C` depends on both, so it waits for the next tick. `02_langgraph_stategraph.py` proves this with `graph.stream()`:

```
{'A': {'log': ['A ran']}}          <- super-step 1 (A and B, same tick)
{'B': {'log': ['B ran']}}
{'C': {'log': ["C ran, saw: [...]"]}}   <- super-step 2
```

**Why this matters:** the super-step boundary is exactly where checkpointing and `interrupt_before`/`interrupt_after` attach. "Human-in-the-loop" isn't a bolted-on feature — it's `tick()` refusing to start the next super-step. This solves the loop *and* gives pause/resume for free — the two things `Runnable` couldn't do.

**Worth naming plainly, because the scheduler's *shape* stays identical while the *cost* it's scheduling around does not:** [Chapter 7](ch7-pregel-and-bsp.md) traces this exact mechanism back through distributed graph processing and distributed ML, where "expensive" meant CPU cycles, network bytes between machines, and latency measured in milliseconds. None of those units are what actually constrain an agent graph. Every node that calls a model spends **tokens** (a hard ceiling on how much history and state can even fit in one request), **real money** per call (a badly-designed retry policy or an accidental cycle multiplies a dollar cost, not a CPU-cycle cost), **wall-clock latency in whole seconds** rather than milliseconds (a model call is slow compared to a CPU instruction by something like nine orders of magnitude), and **provider-side infrastructure limits** — requests-per-minute and tokens-per-minute rate limits, a cap on concurrent connections, a circuit breaker that starts rejecting calls under load. A superstep that fans out to five parallel model calls isn't "free parallelism" the way it would be across five idle CPU cores — it's five simultaneous draws against the same rate limit, and the graph's actual throughput ceiling is usually that limit, not anything about the scheduler. Chapter 4 covers the direct engineering response — node-level caching to avoid paying twice for an identical call, and node granularity treated as a latency-and-cost budget, not just a readability preference.

One more translation worth a pointer rather than a full detour here: Pregel's vertices talk to each other two different ways — point-to-point messages along edges, and **aggregators**, a global value every vertex contributes to and reads back combined next round. LangGraph's shared state (the `TripState` schema, its channels) descends from the aggregator side, not the message side — [Chapter 7](ch7-pregel-and-bsp.md) §9 works out exactly why, and why a reducer is mechanically the same thing as a Pregel aggregator's combine function.

**Where it still isn't enough:** `graph.invoke()` is one call, in one process, for one conversation. It doesn't listen on WhatsApp, doesn't decide which model/runtime to use per incoming message, and doesn't persist memory across days on its own — that's Chapter 5's harness layer.

**Try it:** `02_langgraph_stategraph.py` (offline) and `examples/02_langgraph_agent_live.py` (your key — prints the actual node/edge graph `create_agent` builds and runs the London-weather example from Chapter 0 live: `__start__ → model → tools → model → ... → __end__`).

## 3. Engineering the graph: what changes once you actually build one

Everything so far explains why the loop is shaped like a graph. None of it yet explains what it's actually like to build and run one — and that's where most of the real decisions live. Push the London-weather example one notch further: the agent now also has a `get_traffic` tool, and a user asks "should I leave for the airport now — check both weather and traffic." Both tools become ready in the same super-step and fire in parallel. That one change is enough to surface every engineering decision graph-building actually involves.

First casualty: what is `state`, concretely? It's tempting to just widen the `TypedDict` every time something new needs to flow through — full message history, every tool's raw JSON, running totals, the user's whole profile — because it's *convenient* for any node to reach in and grab whatever it wants. The cost shows up quietly: every checkpoint now serializes the entire object, every node re-reads fields it never touches, and nothing in the code says which node is actually supposed to own which piece of data. The fix isn't a framework feature, it's a habit — keep the schema to a handful of narrow, purpose-scoped fields, each with one clear owner, the same way you'd design any shared data structure that many callers touch concurrently.

Second casualty, and the one that actually loses data silently: `get_weather` and `get_traffic` both finish in the same super-step and both want to append their result to `messages`. A channel with no declared merge behavior defaults to last-write-wins — whichever node's write lands second simply overwrites the first, and the weather result vanishes with no error, no exception, nothing in the logs. This is exactly what a **reducer** is for: `messages: Annotated[list[AnyMessage], add_messages]` tells the channel *how* to combine two simultaneous writes instead of picking one. `add_messages` specifically isn't just "append" — it merges by message ID, so if the same tool call gets retried (next paragraph) and produces a message with an ID that's already in the list, it updates that entry in place instead of duplicating it. The reducer is doing real work: turning "two things happened at once" into "here's the one correct combined state," which is precisely the fan-in problem from the superstep model, now showing up as a line of code instead of a diagram.

Third: the traffic API times out. Without a retry policy, the node throws, the whole run dies, and — worse on a hand-rolled `while` loop than here — you'd have already thrown away the weather result that *did* succeed, since nothing was checkpointed independently per branch. `add_node("traffic", traffic_node, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.5, backoff_factor=2.0, retry_on=(ConnectionError, TimeoutError)))` re-runs just that node, with backoff, up to three times. The detail worth knowing cold: `retry_on` defaults to a narrow, specific list — connection errors, 5xx responses — and deliberately does *not* include `ValueError` or `TypeError`. Those are almost always a real bug in your own code, not a transient failure, and retrying a bug three times with exponential backoff doesn't fix it — it just delays the failure by several seconds and burns an extra LLM call or two along the way.

Fourth, a granularity judgment call rather than an API: as the graph grows past two tools into something like TripSage's five specialists (Chapter 6), the natural mistake is one node per function call — dozens of tiny nodes, edges everywhere, a diagram nobody can read at a glance. The rule of thumb that actually holds up: a node is one coherent unit of reasoning-plus-action, not one function call. A specialist that itself loops over several tools belongs in a *single* node whose body is a compiled subgraph — nested, not flattened into the parent's own node list. Section 1's "cycles as edges" property applies recursively here: a subgraph is just a smaller version of the same machine, which is also why its checkpoints get their own namespace nested under the parent's rather than needing a separate bookkeeping system.

Fifth, and the payoff for having declared any of this as structure instead of leaving it inside a model's free-form decision: the routing function — "does the last message have a pending tool call, or not" — is a plain Python function you can call directly, with a fabricated `state` dict, no LLM involved. Feed it a state where `messages[-1].tool_calls` is set, assert it returns `"tools"`; feed it one where it isn't, assert it returns `END`. That's a deterministic, sub-millisecond unit test in CI. The equivalent test against a bare `while` loop means either mocking deep into the loop body or actually paying for a live model call just to confirm the branch logic still works — the same "control flow as data, not as an emergent property of a prompt" idea from Chapter 1, now paying rent in the test suite instead of in a diagram.

Last, and easy to skip until it costs a production incident: which checkpointer backend, and what happens when the schema underneath it changes. `MemorySaver` for local dev (gone on restart), `SqliteSaver` for a single process, `PostgresSaver` once more than one instance needs to see the same threads — same interface, swap the constructor. The gotcha nobody reaches for until it bites: checkpoints are serialized against *today's* state schema, and old checkpoints already sitting in that database were serialized against whatever schema existed when they were written. Add a required field, rename one, change a type — and a checkpoint from last week can fail to deserialize, or silently come back missing the new field, on resume. It's a database migration problem wearing a different name, and it needs the same discipline: version the schema, or write a migration step, rather than treating the checkpoint store as a schema-free bucket that will always just work.

Six beats, six problems — but each one has a lot more underneath it: custom reducers and the associativity gotcha, `Send` for runtime-determined fan-out, the difference between a static `interrupt_before` and a dynamic `interrupt()` (and the resume-reruns-the-whole-node trap that follows from it), same-schema vs. different-schema subgraphs, and time-travel via `get_state_history`/`update_state`. All of it, with TripSage code for every primitive, is in [Chapter 4 — Graph Engineering](ch4-graph-engineering.md).

## 4. The lineage: PRAM → BSP → MapReduce → Pregel

Four systems, fifty years, one example threaded through all of them — computing **PageRank** — because each one exists as a direct reaction to a specific, nameable pain point in the one before it, not a fancier abstraction for its own sake.

| System | Year | PageRank, concretely | The catch |
|---|---|---|---|
| **PRAM** (theory only) | 1978 | Unlimited processors share one giant memory; any processor reads/writes any page's rank instantly, for free, perfectly lock-stepped on every instruction | Purely imaginary — no real machine gives thousands of processors free, instant, perfectly-synced shared memory |
| **Valiant's BSP** (theory → practice) | 1990 | Same idea, but processors only synchronize occasionally — a **superstep** — not on every instruction, and communication has a real, accounted-for cost | Fixes PRAM's unrealism; still just a model until Google needed to ship something |
| **MapReduce** (Google, shipped) | 2004 | One iteration = one **Map** (each page emits its rank-contribution to every page it links to) + one **Reduce** (each page sums what it received) | **No memory between iterations.** PageRank needs 20+ rounds to converge, and MapReduce has no notion of "keep going" — each round is a brand-new job that reloads the *entire* graph from disk first. Real production PageRank: hundreds of chained jobs, hours to days, disk I/O costing 5–20x the actual computation. |
| **Pregel** (Google, shipped) | 2010 | Same Map/Reduce-shaped math, but the whole graph stays resident in memory for the entire run; "next iteration" = next **superstep** — vertices message each other directly, no disk round-trip | Built specifically because Google's own engineers watched PageRank crawl on MapReduce — the fix was reaching back for Valiant's 20-year-old BSP model, not inventing a new one |
| **LangGraph** | 2024 | Same superstep engine; the "vertex" is redefined from "a webpage computing its rank" to "call the model" / "run this tool," and "iteration" is one round of the ReAct loop | — |

```mermaid
flowchart LR
    PRAM["PRAM · 1978\n(theory: free, instant,\nlock-step shared memory)"] --> BSP["Valiant's BSP · 1990\n(sync only at superstep\nboundaries, real comm cost)"]
    BSP --> MR["MapReduce · 2004\n(shipped, but no memory\nbetween iterations)"]
    MR -->|"PageRank was too slow —\nreach back for BSP"| Pregel["Pregel · 2010\n(graph stays in memory,\nBSP superstep loop)"]
    Pregel -->|"same engine,\nvertex redefined"| LG["LangGraph · 2024\n(vertex = model call / tool call)"]
```

**The word "superstep" itself** is Valiant's, not Pregel's or LangGraph's — coined for that BSP round in 1990, decades before agents. "Super" is used the way it's used in "superset": a round that is a superset of many simultaneous per-vertex steps happening at once, not "an extra-good step." The **barrier** at the end of each round (nobody starts the next round until everyone's finished this one) is also exactly why it's a clean checkpoint boundary — it's the one moment nothing is mid-flight.

**The one sentence that carries across all five:** every system in this chain exists because the previous one was either too unrealistic to build (PRAM) or too expensive to repeat (MapReduce) — Pregel's and LangGraph's whole reason for existing is *"keep state in memory, synchronize only at well-defined boundaries, and let the same running process loop as many times as needed."* Chapter 7 traces this lineage in full, including two more fields that independently rediscovered the same shape, and where the name "Pregel" itself actually comes from — worth reading now if you want that payoff before the word shows up again in this chapter, or afterward if you'd rather see the mechanism work first.

## 5. Why Pregel instead of a DAG engine or Temporal

In LangChain's own account of building LangGraph: they tried DAG-style engines (Airflow-shaped) first and hit the obvious wall — agent loops are cyclical, DAGs by definition forbid revisiting a node. They then looked at **Temporal**, a general-purpose durable-execution engine, and passed on it for a more specific reason: Temporal recovers by **replaying** your orchestration code from the top on every crash, treating each already-completed side effect (an "Activity") as a cached, instant lookup — cheap for recovery, but Activities are atomic ("done, here's the result"), which sits awkwardly against streaming an LLM's response token-by-token *while it's still generating*. Pregel's per-superstep snapshot avoids that: durability only kicks in at node boundaries, so nothing about it touches what happens *inside* a node's execution, streaming included. Different trade-offs, not one being objectively better — Temporal's replay-log model is more general and gives a full action-by-action audit trail; LangGraph's snapshot model is cheaper per step and streaming-friendly, at the cost of trusting the framework's snapshot to be complete rather than replayable from an event log.

This is also the direct answer to a question worth asking before Chapter 4: **is LangGraph "graph engineering" in general, or one instance of it?** Every choice in this chapter — cycles over a DAG's restriction, snapshots over Temporal's replay log, channels-and-reducers over a JSON blob passed along each transition — is a decision made *for the agent-orchestration niche specifically*. A nightly ETL pipeline has no need for cycles and would gain nothing from LangGraph's token-aware cost model; that's why Airflow still exists. Chapter 4 treats graph engineering as the larger discipline these choices are drawn from, with LangGraph as its most detailed case study, not its only shape.

---

**[◀ Index](README.md)** · **[◀ Chapter 2](ch2-loop-engineering.md)** · **Chapter 3 of 8** · **[Chapter 4 — Graph Engineering ▶](ch4-graph-engineering.md)**
