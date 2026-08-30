**[◀ Index](README.md)** · **Chapter 1 of 4** · **[Chapter 2 — Multi-Agent Architectures ▶](ch2-multi-agent-architectures.md)**

# Chapter 1 · Anatomy of an Agent: Concept → LangChain → LangGraph → OpenClaw

A code-first walkthrough of what an agent actually *is* — memory, tools, the loop — and how that differs from a plain LLM call or RAG. From there, the same idea is traced through three real codebases: LangChain's `Runnable` (one call), LangGraph's `Pregel` graph (a stateful loop of calls), and OpenClaw's agent harness (a whole long-running, multi-channel process). Every code snippet is pulled from actual source, with line-linked GitHub references, plus runnable examples using your own Claude/OpenAI/Groq key.

**The rest of the series:** [Chapter 2 — Multi-Agent Architectures](ch2-multi-agent-architectures.md) builds TripSage — the multi-agent travel planner used as the running example below — five different ways (bare Python, LangChain, Strands, LangGraph, CrewAI). [Chapter 3 — Pregel and BSP](ch3-pregel-and-bsp.md) follows the superstep engine's ancestry from Valiant's 1990 BSP paper through three unrelated fields to LangGraph. [Chapter 4 — Graph Engineering](ch4-graph-engineering.md) is the full primitive-by-primitive field guide — reducers, `Send`, `interrupt()`, subgraph schemas, time-travel, caching — for everything Section 5.3 below only has time to gesture at.

**The core arc, in one line:** first there was a **chain** (Section 3) — a single call, no cycles. Its one gap (can't loop) got filled by a **loop** (Section 4) — ReAct and its whole family, running on a hand-rolled `while` statement. The loop's own gaps (no checkpoint, no parallelism, no pause point) are what a **graph** (Section 5) formalizes into named, testable primitives, which Chapter 4 covers in full depth.

---

## Contents

0. What is an agent? — the big picture
1. How an agent works: memory, knowledge base, tools — vs. a raw LLM call or RAG
2. Step-by-step: one full agent turn, traced end to end, framework-agnostic
3. Layer 1 — LangChain: the `Runnable` — and where it breaks
4. The loop: ReAct, MRKL, the whole `AgentExecutor` family, and exactly where each one runs out of road
5. Layer 2 — LangGraph: `StateGraph` → `Pregel`, the loop formalized, the classic DAG-branching taxonomy, engineering the graph, the real cost model, and the Pregel/BSP lineage
6. Layer 3 — OpenClaw: the agent harness, the loop made long-running, plus connectors, skills, and steering
7. Naming the whole stack: Model → Loop → Graph → Harness
8. Running the examples yourself
9. Questions worth sitting with

---

## 0. What is an agent?

The one-line version: **an agent is an LLM wired into a loop, given tools it can call and memory it can read/write, that decides its own next step until it's done.**

```mermaid
flowchart TD
    subgraph Agent["Agent"]
        LLM["LLM\n(reasons, decides next action)"]
        Tools["Tools\n(search, code exec, APIs, DB writes...)"]
        Mem["Memory\n(short-term: this conversation\nlong-term: persisted across sessions)"]
        LLM -->|"emits a tool call"| Tools
        Tools -->|"observation"| LLM
        LLM <-->|"read / write"| Mem
    end
    User(["User / trigger"]) --> LLM
    LLM -->|"final answer, when done"| Out(["Response / side effect"])
```

Contrast with a plain chatbot completion: one prompt in, one completion out. No memory beyond that single context window, no ability to act on anything outside the text, no way to revise course based on what happened. An agent's defining feature isn't a smarter model — it's the **loop**: act → observe → decide → act again, autonomously, until the task is done.

---

## 1. How an agent works: memory, knowledge base, tools

### 1.1 Tools

A tool call is the model emitting *structured* output (a name + JSON args) instead of prose. The harness — not the model — executes the real code (an API call, a DB query, a shell command) and feeds the result back in as a new message ("observation"). This is the mechanism that lets a language model affect and perceive the outside world at all; without it, the model only ever produces text.

### 1.2 Memory

Two axes worth separating:

- **Short-term / working memory** — the conversation transcript sitting in the current context window. Free, automatic, but capped by context length and gone once the session ends unless something persists it.
- **Long-term memory** — a store *outside* the context window (vector DB, key-value store, structured facts) that's read from and written to across sessions, so the agent "remembers" a user's name, preferences, or a decision from last week without it being re-typed every time.

Within long-term memory it's also common to distinguish **episodic** memory (a log of past events/turns — "what happened") from **semantic** memory (distilled facts/summaries — "what's true").

### 1.3 Knowledge base / RAG

A knowledge base lookup — embed the query, similarity-search a document store, inject the top-k chunks into context — is, from the agent's point of view, **just another tool**: `search_docs(query) → observation`. Nothing structurally different from `get_weather(city)`.

### 1.4 How this differs from a raw LLM call, or from RAG

| | Raw LLM call | RAG (typical) | Agent |
|---|---|---|---|
| Memory | none beyond this context window | none beyond this context window | short-term + persisted long-term |
| Tools | none | one fixed retrieval step | any number, chosen adaptively |
| Iteration | single pass | single pass (retrieve once, generate once) | loops until the model decides it's done |
| Decides its own next step? | no | no | yes |

RAG is usually a fixed pipeline: retrieve once, stuff into the prompt, generate once — there's no decision about *whether* to retrieve, no ability to retrieve again if the first pass came back thin, no other tools in play. An agent can use RAG as one tool among several, decide adaptively whether/how many times to call it, and combine it with other actions based on what it finds. The loop is what makes it an agent rather than a pipeline.

---

## 2. Step-by-step: one full agent turn

Worked example — same one the live demo (`examples/02_langgraph_agent_live.py`) actually runs: *"What's the weather in London right now?"*, with one tool, `get_weather(city)`. Framework-agnostic on purpose — every section from here on names a different way to actually build this.

1. **Setup** — system prompt + tool schema (`get_weather`) registered with the model ahead of time.
2. **User message arrives** — "What's the weather in London right now?"
3. **Context assembled** — system prompt + tool schema + conversation history (+ any relevant long-term memory, e.g. a saved home city, if the question needed it).
4. **LLM call #1** — the model has no weather data. It doesn't answer; it emits a tool call: `get_weather(city="London")`.
5. **Harness executes the tool** — this is real code, not the model — and gets back an observation: `"64F, light rain"`.
6. **Harness appends the observation** as a new message and calls the model again — **LLM call #2**.
7. **Model reasons over the observation**, decides no more tools are needed, emits the final natural-language answer: *"It's 64°F with light rain in London right now."*
8. **Harness delivers the answer** to the channel (CLI, Slack, WhatsApp...), and optionally writes a new fact to long-term memory.

Map this onto what's coming next:

- **Steps 4 or 6 alone** (one model call in, one completion out) = one LangChain `Runnable.invoke()` — Section 3, next.
- **Steps 4 → 5 → 6 → 7**, the whole cycle-back-to-the-model loop = the shape Section 4's ReAct family runs, and later, one LangGraph `graph.invoke()` (Section 5) where "model" and "tools" are two nodes and the conditional edge is "does the last message have a tool call?"
- **All of steps 1–8**, plus "this could also start from a scheduled trigger, needs to land in WhatsApp, and memory has to survive to tomorrow" = what an OpenClaw harness's `runAttempt()` wraps (Section 6).

---

## 3. Layer 1 — LangChain: the `Runnable`, and where it breaks

**Repo:** [github.com/langchain-ai/langchain](https://github.com/langchain-ai/langchain) (branch `master`)

```
libs/
├── core/langchain_core/        <- the actual engine, few dependencies
│   ├── runnables/               <- Runnable, RunnableSequence, LCEL operators
│   ├── prompts/                 <- ChatPromptTemplate etc.
│   ├── output_parsers/
│   ├── language_models/         <- BaseChatModel
│   └── messages/
├── langchain/                   <- create_agent, high-level chains
├── partners/                    <- langchain-anthropic, langchain-openai, ...
└── text-splitters/
```

### 3.1 `prompt | llm | parser` is just an operator

[`Runnable.__or__`](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/runnables/base.py#L648-L667):

```python
# libs/core/langchain_core/runnables/base.py, lines 648-667

def __or__(
    self,
    other: Runnable[Output, Other] | Callable[[Output], Other] | Mapping[str, Any],
) -> RunnableSerializable[Input, Any]:
    """Compose this Runnable with another object to create a RunnableSequence."""
    return RunnableSequence(self, coerce_to_runnable(other))
```

`prompt | llm | parser` is `prompt.__or__(llm).__or__(parser)` — two calls, one flat `RunnableSequence` holding `[prompt, llm, parser]`.

### 3.2 `invoke()` is a plain for-loop — fixed length, no cycles

[`RunnableSequence.invoke`](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/runnables/base.py#L3418-L3451):

```python
# libs/core/langchain_core/runnables/base.py, lines 3418-3451

def invoke(self, input, config=None, **kwargs):
    config = ensure_config(config)
    callback_manager = get_callback_manager_for_config(config)
    run_manager = callback_manager.on_chain_start(...)
    input_ = input
    try:
        for i, step in enumerate(self.steps):
            config = patch_config(config, callbacks=run_manager.get_child(f"seq:step:{i+1}"))
            with set_config_context(config) as context:
                input_ = context.run(step.invoke, input_, config)
    except BaseException as e:
        run_manager.on_chain_error(e)
        raise
    else:
        run_manager.on_chain_end(input_)
        return input_
```

**Why this matters:** `.batch()`, `.stream()`, `.ainvoke()` are all defined once on the base `Runnable` class, not reimplemented per chain — every LangChain object gets them for free, however it's composed.

**Where it breaks:** `self.steps` is a fixed list, known at *compose* time, executed once each, in order. There is no way to conditionally jump back to an earlier step. That's fine for `prompt | llm | parser` — but step 4→7 of the agent turn above (*model → tool → back to model → maybe another tool → back to model...*) is a **cycle of unknown length**, decided at *run* time by the model's own output. A `Runnable` sequence literally cannot express that. This is a real, unavoidable gap, not a missing feature someone forgot — and it's not graphs that filled it first. Section 4 covers what did.

**Try it:** `01_langchain_lcel.py` (offline) and `examples/01_lcel_chain_live.py` (your key) both assert `isinstance(chain, RunnableSequence)` and print `.steps`.

---

## 4. The loop: ReAct and the agent family

Section 3 ended on a gap: a `Runnable` sequence can't cycle, so a model that needs to call a tool, look at the result, and maybe call another tool has nowhere to put that "maybe" inside the abstraction. The fix that existed *before* graphs did wasn't a new data structure — it was a loop wrapped around the chain from the outside, plus a specific recipe for what the model inside that loop should say at each turn.

**ReAct** (*Reason + Act*, Yao et al. 2022) is that recipe, and it didn't appear from nowhere — it extends **MRKL** ("Modular Reasoning, Knowledge and Language," Karpas et al., AI21 Labs, 2022), which established the underlying idea a few months earlier: route a query to whichever external module — a calculator, a search index, a database — can actually answer it, rather than making the LLM guess at arithmetic or facts it was never going to know reliably. MRKL's routing was a separate, discrete decision made by a router; ReAct's contribution was folding that decision *into* the model's own generated text, interleaved with the reasoning that justifies it: the model emits `Thought → Action → Action Input`, the harness runs the action and appends `Observation`, and the model keeps going until it emits a `Final Answer`. The reasoning step isn't decorative — it's what lets the model justify *why* this tool, *now*, in its own words, which turned out to make the tool choice itself more reliable than a bare router picking blind.

That recipe shipped as real, runnable code — not as one agent type but as a small family, because "make the model reason about actions" needed different scaffolding for different jobs:

- **Zero-shot ReAct** (`ZERO_SHOT_REACT_DESCRIPTION`) — the "pure" version: no memory, one question in, tool descriptions in the prompt, reason-then-act until done. Every call starts cold.
- **Conversational ReAct** (`CONVERSATIONAL_REACT_DESCRIPTION`) — the same loop with a memory buffer threaded through the prompt, so "it" in a follow-up question resolves against the last few turns instead of failing.
- **Self-ask-with-search** (Press et al. — a ReAct sibling, not ReAct itself) — decomposes one compound question into an explicit chain of sub-questions, answering each with a search tool before composing the final answer. Narrower than ReAct — one tool, one decomposition strategy — but the same "make the reasoning explicit, then act on it" bet.
- **OpenAI Functions / Tools agents** — the pivot point. Everything above gets the model's action out of *free text*: `Action: search_flights`, `Action Input: {"city": "London"}`, parsed line by line, and a stray extra space or a missing colon throws a parsing exception that kills the whole run. Once OpenAI fine-tuned models to emit a structured, typed function call directly instead, that entire parsing layer became unnecessary — the modern tool-calling shift already named in Section 2: ReAct's shape, kept, with the fragile text-parsing step deleted.
- **Plan-and-Execute** — commits to a multi-step plan *up front* rather than deciding one step at a time, re-planning only on failure. Fewer round-trips than ReAct; less able to react to a surprise mid-plan.
- **Reflexion / self-critique** — a loop wrapped around the loop: after an attempt, the model critiques its own output and retries, adding a verification pass plain ReAct doesn't have.
- **Multi-agent / orchestrator-worker** — one agent's "tool" is literally invoking another agent. The loop nests.

```mermaid
flowchart LR
    S["state in\n(messages + memory)"] --> C["model call"]
    C --> D{"tool call,\nor final answer?"}
    D -->|"tool call"| A["act: execute tool"]
    A --> O["observation"]
    O --> S
    D -->|"final answer"| End(["done"])
```

Every variant above is a different dialect of that one diagram — different rules for memory, planning, or verification, wrapped around the same reason → act → observe skeleton.

### 4.1 The actual prompt, and the actual parser

None of this is paraphrased — the "fragile text parsing" claim above is a specific, checkable property of real code still in the LangChain repository today (moved into a `langchain_classic` package, but unchanged in substance). The model is instructed with a literal string template:

```python
# libs/langchain/langchain_classic/agents/mrkl/prompt.py
FORMAT_INSTRUCTIONS = """Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question"""
```

And the model's raw completion — plain text, nothing structured — gets pulled apart by a regular expression:

[`ReActSingleInputOutputParser.parse`](https://github.com/langchain-ai/langchain/blob/master/libs/langchain/langchain_classic/agents/output_parsers/react_single_input.py#L52-L91):

```python
# libs/langchain/langchain_classic/agents/output_parsers/react_single_input.py, lines 52-66 (trimmed)
def parse(self, text: str) -> AgentAction | AgentFinish:
    includes_answer = FINAL_ANSWER_ACTION in text
    regex = r"Action\s*\d*\s*:[\s]*(.*?)Action\s*\d*\s*Input\s*\d*\s*:[\s]*(.*)"
    action_match = re.search(regex, text, re.DOTALL)
    if action_match:
        if includes_answer:
            msg = f"{FINAL_ANSWER_AND_PARSABLE_ACTION_ERROR_MESSAGE}: {text}"
            raise OutputParserException(msg)
        action = action_match.group(1).strip()
        action_input = action_match.group(2)
        tool_input = action_input.strip(" ").strip('"')
        return AgentAction(action, tool_input, text)
    # ...if neither an Action nor a Final Answer matched the regex:
    #     raise OutputParserException(f"Could not parse LLM output: `{text}`")
```

That regex is the entire contract between "the model said something" and "the harness knows what to do next." If the model writes `Action:search_flights` with no space, or numbers its steps as `Action 1:` in a way the regex doesn't expect, or produces both an `Action` and a `Final Answer` in the same completion, `parse` raises `OutputParserException` and the run stops — not because the model's *reasoning* was wrong, but because its formatting didn't match a hand-written pattern. This is the concrete, verifiable version of the claim two paragraphs up: tool-calling APIs replaced this exact file with a typed field on the API response, and the failure mode it enabled simply stopped being possible.

In LangChain specifically, this whole family ran on one execution mechanism: **`AgentExecutor`**, a hand-rolled Python `while` loop sitting *outside* the `Runnable` abstraction from Section 3, calling a chain repeatedly until it produced a final answer. It worked — and it's exactly where the next set of problems came from, each one a direct consequence of "the loop is a bare `while` statement, not a data structure":

- **No persisted, inspectable state.** The loop's progress lives in local Python variables inside one function call. There's no checkpoint boundary — Section 5.2's superstep snapshot doesn't exist here — so a crash mid-loop loses everything, with no equivalent of "reload and continue from step 4."
- **No native parallelism.** If the model decides it needs weather *and* traffic in the same turn, `AgentExecutor` has no concept of "these two don't depend on each other, run them together" — tool calls go one at a time, unlike the same-superstep fan-out from Section 5.2.
- **No structured pause point.** Stopping mid-loop for a human to approve a booking means hand-rolling a sentinel value or an exception and catching it in the calling code — there's no equivalent of `interrupt_before`.
- **Multi-agent composition stays opaque.** Nesting one `AgentExecutor` inside another as a "tool" works, but the inner loop's intermediate steps are invisible to anything trying to coordinate several agents against shared state — no schema a supervisor could reason about, just a black box that eventually returns text.
- **Observability is a transcript, not data.** `AgentExecutor` gives a verbose `Thought/Action/Observation` log — readable, but not a structure you can query, diff, or assert against, the way Chapter 4's routing-function tests can.

None of this is a knock on ReAct the *idea* — the idea is exactly right, and it's still what every LangGraph agent's model-and-tools loop actually does, turn to turn. What changed is the engineering underneath it: Section 5 takes this same loop and gives it a data structure instead of a `while` statement, which is what turns each bullet above into a named, solved primitive. In order: **checkpointing**, **`Send`**, **`interrupt()`**, **subgraphs**, and **structured state** — all five with full TripSage code in [Chapter 4](ch4-graph-engineering.md).

---

## 5. Layer 2 — LangGraph: the loop, formalized

**Repo:** [github.com/langchain-ai/langgraph](https://github.com/langchain-ai/langgraph) (branch `main`)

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

### 5.1 A compiled graph is still a `Runnable` — plus cycles

[`StateGraph.compile`](https://github.com/langchain-ai/langgraph/blob/main/libs/langgraph/langgraph/graph/state.py#L1164) returns a `CompiledStateGraph`, whose real MRO is:

```
CompiledStateGraph → Pregel → PregelProtocol → Runnable → ABC → Generic → object
```

(confirmed live in `02_langgraph_stategraph.py`) — it *is* a `Runnable`, so it still has `.invoke()` / `.stream()` / `.batch()`. LangGraph is built **on top of** the LangChain layer, not next to it. The difference is that its nodes are connected by a graph with **edges that can point backward** — exactly the cycle a plain `RunnableSequence` couldn't express. `create_agent` builds precisely the ReAct shape from Section 4: a `model` node, a `tools` node, and a conditional edge routing `tools → model` whenever the last message has a pending tool call.

Strip the cycle out for a second and a graph's branching shapes aren't new — they're the ones workflow-modeling research catalogued decades before agents existed ([van der Aalst et al., Workflow Patterns, 2003](http://www.workflowpatterns.com/)): **sequence** (one node then another — a chain, just drawn as boxes), **AND-split / fan-out** (one node's output makes several independent nodes ready at once — `Send`, in Chapter 4's vocabulary), **AND-join / synchronization** (several branches converge and the next node waits for *all* of them — a reducer combining simultaneous writes), **XOR-split / exclusive choice** (exactly one of several branches fires, based on state — a conditional edge), and **XOR-join / simple merge** (multiple possible paths reconverge without waiting, since only one was ever going to fire). A `StateGraph` is built entirely out of these five shapes, wired together in whatever combination the problem needs — TripSage's Orchestrator fanning out to Flight and Hotel is an AND-split; Budget Agent's route back to Orchestrator versus onward to booking is an XOR-split. The one pattern in that same 2003 catalog that a *DAG-only* scheduler like Airflow explicitly refuses to run is **arbitrary cycles** — tools → model → tools again — which is precisely Section 3's `Runnable` problem restated in workflow-pattern vocabulary, and precisely what Section 5.2's Pregel scheduler is built to allow safely, one barrier at a time, instead of an unstructured loop.

### 5.2 The execution model: Pregel super-steps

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

**Worth naming plainly, because the scheduler's *shape* stays identical while the *cost* it's scheduling around does not:** [Chapter 3](ch3-pregel-and-bsp.md) traces this exact mechanism back through distributed graph processing and distributed ML, where "expensive" meant CPU cycles, network bytes between machines, and latency measured in milliseconds. None of those units are what actually constrain an agent graph. Every node that calls a model spends **tokens** (a hard ceiling on how much history and state can even fit in one request), **real money** per call (a badly-designed retry policy or an accidental cycle multiplies a dollar cost, not a CPU-cycle cost), **wall-clock latency in whole seconds** rather than milliseconds (a model call is slow compared to a CPU instruction by something like nine orders of magnitude), and **provider-side infrastructure limits** — requests-per-minute and tokens-per-minute rate limits, a cap on concurrent connections, a circuit breaker that starts rejecting calls under load. A superstep that fans out to five parallel model calls isn't "free parallelism" the way it would be across five idle CPU cores — it's five simultaneous draws against the same rate limit, and the graph's actual throughput ceiling is usually that limit, not anything about the scheduler. Chapter 4 §7 covers the direct engineering response — node-level caching to avoid paying twice for an identical call, and node granularity treated as a latency-and-cost budget, not just a readability preference.

One more translation worth a pointer rather than a full detour here: Pregel's vertices talk to each other two different ways — point-to-point messages along edges, and **aggregators**, a global value every vertex contributes to and reads back combined next round. LangGraph's shared state (the `TripState` schema, its channels) descends from the aggregator side, not the message side — [Chapter 3](ch3-pregel-and-bsp.md) §9 works out exactly why, and why a reducer is mechanically the same thing as a Pregel aggregator's combine function.

**Where it still isn't enough:** `graph.invoke()` is one call, in one process, for one conversation. It doesn't listen on WhatsApp, doesn't decide which model/runtime to use per incoming message, and doesn't persist memory across days on its own — that's the next layer.

**Try it:** `02_langgraph_stategraph.py` (offline) and `examples/02_langgraph_agent_live.py` (your key — prints the actual node/edge graph `create_agent` builds and runs the London-weather example from Section 2 live: `__start__ → model → tools → model → ... → __end__`).

### 5.3 Engineering the graph: what changes once you actually build one

Everything so far explains why the loop is shaped like a graph. None of it yet explains what it's actually like to build and run one — and that's where most of the real decisions live. Push the London-weather example one notch further: the agent now also has a `get_traffic` tool, and a user asks "should I leave for the airport now — check both weather and traffic." Both tools become ready in the same super-step and fire in parallel. That one change is enough to surface every engineering decision graph-building actually involves.

First casualty: what is `state`, concretely? It's tempting to just widen the `TypedDict` every time something new needs to flow through — full message history, every tool's raw JSON, running totals, the user's whole profile — because it's *convenient* for any node to reach in and grab whatever it wants. The cost shows up quietly: every checkpoint now serializes the entire object, every node re-reads fields it never touches, and nothing in the code says which node is actually supposed to own which piece of data. The fix isn't a framework feature, it's a habit — keep the schema to a handful of narrow, purpose-scoped fields, each with one clear owner, the same way you'd design any shared data structure that many callers touch concurrently.

Second casualty, and the one that actually loses data silently: `get_weather` and `get_traffic` both finish in the same super-step and both want to append their result to `messages`. A channel with no declared merge behavior defaults to last-write-wins — whichever node's write lands second simply overwrites the first, and the weather result vanishes with no error, no exception, nothing in the logs. This is exactly what a **reducer** is for: `messages: Annotated[list[AnyMessage], add_messages]` tells the channel *how* to combine two simultaneous writes instead of picking one. `add_messages` specifically isn't just "append" — it merges by message ID, so if the same tool call gets retried (next paragraph) and produces a message with an ID that's already in the list, it updates that entry in place instead of duplicating it. The reducer is doing real work: turning "two things happened at once" into "here's the one correct combined state," which is precisely the fan-in problem from the superstep model, now showing up as a line of code instead of a diagram.

Third: the traffic API times out. Without a retry policy, the node throws, the whole run dies, and — worse on a hand-rolled `while` loop than here — you'd have already thrown away the weather result that *did* succeed, since nothing was checkpointed independently per branch. `add_node("traffic", traffic_node, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.5, backoff_factor=2.0, retry_on=(ConnectionError, TimeoutError)))` re-runs just that node, with backoff, up to three times. The detail worth knowing cold: `retry_on` defaults to a narrow, specific list — connection errors, 5xx responses — and deliberately does *not* include `ValueError` or `TypeError`. Those are almost always a real bug in your own code, not a transient failure, and retrying a bug three times with exponential backoff doesn't fix it — it just delays the failure by several seconds and burns an extra LLM call or two along the way.

Fourth, a granularity judgment call rather than an API: as the graph grows past two tools into something like TripSage's five specialists, the natural mistake is one node per function call — dozens of tiny nodes, edges everywhere, a diagram nobody can read at a glance. The rule of thumb that actually holds up: a node is one coherent unit of reasoning-plus-action, not one function call. A specialist that itself loops over several tools belongs in a *single* node whose body is a compiled subgraph — nested, not flattened into the parent's own node list. Section 5.1's "cycles as edges" property applies recursively here: a subgraph is just a smaller version of the same machine, which is also why its checkpoints get their own namespace nested under the parent's rather than needing a separate bookkeeping system.

Fifth, and the payoff for having declared any of this as structure instead of leaving it inside a model's free-form decision: the routing function — "does the last message have a pending tool call, or not" — is a plain Python function you can call directly, with a fabricated `state` dict, no LLM involved. Feed it a state where `messages[-1].tool_calls` is set, assert it returns `"tools"`; feed it one where it isn't, assert it returns `END`. That's a deterministic, sub-millisecond unit test in CI. The equivalent test against a bare `while` loop means either mocking deep into the loop body or actually paying for a live model call just to confirm the branch logic still works — the same "control flow as data, not as an emergent property of a prompt" idea from much earlier, now paying rent in the test suite instead of in a diagram.

Last, and easy to skip until it costs a production incident: which checkpointer backend, and what happens when the schema underneath it changes. `MemorySaver` for local dev (gone on restart), `SqliteSaver` for a single process, `PostgresSaver` once more than one instance needs to see the same threads — same interface, swap the constructor. The gotcha nobody reaches for until it bites: checkpoints are serialized against *today's* state schema, and old checkpoints already sitting in that database were serialized against whatever schema existed when they were written. Add a required field, rename one, change a type — and a checkpoint from last week can fail to deserialize, or silently come back missing the new field, on resume. It's a database migration problem wearing a different name, and it needs the same discipline: version the schema, or write a migration step, rather than treating the checkpoint store as a schema-free bucket that will always just work.

Six beats, six problems — but each one has a lot more underneath it: custom reducers and the associativity gotcha, `Send` for runtime-determined fan-out, the difference between a static `interrupt_before` and a dynamic `interrupt()` (and the resume-reruns-the-whole-node trap that follows from it), same-schema vs. different-schema subgraphs, and time-travel via `get_state_history`/`update_state`. All of it, with TripSage code for every primitive, is in [Chapter 4 — Graph Engineering](ch4-graph-engineering.md).

### 5.4 The lineage: PRAM → BSP → MapReduce → Pregel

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

**The one sentence that carries across all five:** every system in this chain exists because the previous one was either too unrealistic to build (PRAM) or too expensive to repeat (MapReduce) — Pregel's and LangGraph's whole reason for existing is *"keep state in memory, synchronize only at well-defined boundaries, and let the same running process loop as many times as needed."*

### 5.5 Why Pregel instead of a DAG engine or Temporal

In LangChain's own account of building LangGraph: they tried DAG-style engines (Airflow-shaped) first and hit the obvious wall — agent loops are cyclical, DAGs by definition forbid revisiting a node. They then looked at **Temporal**, a general-purpose durable-execution engine, and passed on it for a more specific reason: Temporal recovers by **replaying** your orchestration code from the top on every crash, treating each already-completed side effect (an "Activity") as a cached, instant lookup — cheap for recovery, but Activities are atomic ("done, here's the result"), which sits awkwardly against streaming an LLM's response token-by-token *while it's still generating*. Pregel's per-superstep snapshot avoids that: durability only kicks in at node boundaries, so nothing about it touches what happens *inside* a node's execution, streaming included. Different trade-offs, not one being objectively better — Temporal's replay-log model is more general and gives a full action-by-action audit trail; LangGraph's snapshot model is cheaper per step and streaming-friendly, at the cost of trusting the framework's snapshot to be complete rather than replayable from an event log.

---

## 6. Layer 3 — OpenClaw: the agent harness, made long-running

**Repo:** [github.com/openclaw/openclaw](https://github.com/openclaw/openclaw) (branch `main`) — a newer (2026), open-source personal-agent runtime: memory, tools, triggers, and channel delivery (WhatsApp, Discord, Slack, iMessage, CLI) wrapped around a model so it can act between turns, not just answer one prompt.

```
src/
├── agents/
│   ├── harness/                     <- the harness contract + selection policy
│   │   ├── types.ts                  <- AgentHarness type (the plugin contract)
│   │   ├── policy.ts                 <- resolveAgentHarnessPolicy (which harness wins)
│   │   ├── selection.ts              <- runtime selection + invocation
│   │   ├── builtin-openclaw.ts       <- the embedded (default) harness
│   │   └── registry.ts               <- where plugin harnesses register
│   ├── embedded-agent-runner/       <- OpenClaw's own built-in harness impl
│   └── model-runtime-policy.ts
├── plugin-sdk/
│   ├── agent-harness.ts              <- public export surface for plugin authors
│   └── agent-harness-runtime.ts      <- runtime helpers plugins call into
├── channels/                        <- WhatsApp / Slack / Discord / iMessage adapters
├── gateway/                         <- the always-on process that owns sessions
└── context-engine/                  <- memory
```

### 6.1 The harness contract

[`AgentHarness`](https://github.com/openclaw/openclaw/blob/main/src/agents/harness/types.ts#L221-L229) — a composition of capability types, most optional:

```typescript
// src/agents/harness/types.ts, lines ~148-229 (trimmed)
type AgentHarnessRunCapability = {
  id: string;
  label: string;
  pluginId?: string;
  autoSelection?: { providerIds: readonly string[] };
  supports(ctx: AgentHarnessSupportContext): AgentHarnessSupport;
  authBootstrap?: "harness";
  runAttempt(params: AgentHarnessAttemptParams): Promise<AgentHarnessAttemptResult>;
};

export type AgentHarness = AgentHarnessRunCapability &
  AgentHarnessSideQuestionCapability &      // runSideQuestion?()
  AgentHarnessClassificationCapability &    // classify?()
  AgentHarnessCompactionCapability &        // compact?()
  AgentHarnessRuntimeArtifactCapability &
  AgentHarnessAuthBindingCapability &
  AgentHarnessProviderUsageCapability &
  AgentHarnessSessionLifecycleCapability;   // reset?(), dispose?()
```

Only `id`, `label`, `supports()`, and `runAttempt()` are required — same shape as `Runnable`: a small required interface, optional richer capabilities layered on.

### 6.2 Where LangGraph plugs in

```mermaid
flowchart TD
    Msg(["Incoming message on a channel"]) --> Core["OpenClaw core resolves:\nprovider, model, auth, transcript,\nworkspace/sandbox/tool policy"]
    Core --> P3{"which harness?\n(.supports(ctx))"}
    P3 --> Run["harness.runAttempt(params)\n= ONE prepared turn"]
    Run --> Transcript["Mirror output into OpenClaw\ntranscript + channel delivery + memory"]
```

`runAttempt(params)` is a black box to OpenClaw — a harness author can implement it *as* a compiled LangGraph graph (`params` → build initial state → `graph.invoke()` → shape the result into `AgentHarnessAttemptResult`). OpenClaw doesn't know or care that a Pregel BSP loop ran inside; it only cares that `runAttempt` returns the right shape. This is the layer that turns "a loop that answers one question" into "an agent that lives in your life": always-on, listening across channels, picking a runtime per message, and persisting memory across sessions — everything Section 1 called "long-term memory" is what `context-engine/` actually is, and triggers (introduced here) are what let `gateway/` start a turn without a human typing anything.

**Try it:** `03_openclaw_harness.ts` (real registration shape — requires a full OpenClaw install to run standalone).

### 6.3 The plugin surface: connectors, skills, steering

`AgentHarness` (6.1) is only **one** of the things a plugin can register. The [Plugin SDK](https://docs.openclaw.ai/plugins/sdk-overview) is a general contract: every plugin exports a `register(api)` callback, and calls typed methods on the `OpenClawPluginApi` object to add a capability — a harness, a channel, a provider, a tool, a hook:

```typescript
import { definePluginEntry } from "openclaw/plugin-sdk/plugin-entry";

export default definePluginEntry(async (api) => {
  api.registerProvider({ id: "my-llm", handler: (...) });
  api.registerChannel({ id: "my-channel", ... });   // a "connector"
  api.registerTool(myTool, { optional: true });
  api.registerHook("before_tool_call", handler);
});
```

**Connectors** are what OpenClaw calls a channel plugin — the thing that registers via `registerChannel`/`ChannelPlugin` and moves messages in and out of a specific medium (Slack, Discord, WhatsApp, or something more exotic — see MeshClaw below). It's the same "small typed contract, register with core, core decides when to call you" shape as `AgentHarness`; a harness answers "who runs this turn," a connector answers "where did this message come from / where does the reply go."

**Skills** close the loop back to Section 1.1. A tool is the *capability* (a function the model can call); a **skill** is a markdown instruction file — `SKILL.md`, YAML frontmatter (`name`, `description`, `user-invocable`, `disable-model-invocation`, `command-dispatch`) plus a body — that teaches the model *when and how* to reach for a tool. Skills are discovered from six locations in precedence order (workspace → project → personal → managed → bundled → extra dirs), and can be gated on requirements (`requires.bins`, `requires.env`, `requires.config`) so a skill only becomes eligible if its dependencies are actually present. In other words: tools give the agent hands, skills are the instructions taped to the wall telling it which hand to use for which job. ([docs](https://docs.openclaw.ai/tools/skills))

**Steering** is `/steer <message>` — a way to inject guidance into a run that's *already in progress*, instead of queuing a new message behind it. It targets the active run for the current session and delivers at "the next supported runtime boundary" — if that's ringing a bell, it's the same seam as `interrupt_before` in Section 5.2: LangGraph's super-step boundary is *a* runtime boundary a harness can expose steering through. If the runtime can't accept mid-run injection, `/steer` degrades gracefully to a normal queued prompt. ([docs](https://docs.openclaw.ai/tools/steer))

**Concrete connector example — MeshClaw:** an OpenClaw channel plugin from Seeed Studio that bridges an agent to a [Meshtastic](https://meshtastic.org/) LoRa radio mesh network — USB, WiFi, or MQTT into the mesh node, no internet required. Messages come in off-grid over radio, get routed to a harness (cloud model or a fully local one via Ollama/llama.cpp), and the reply goes back out over the mesh — or gets bridged to a completely different channel (Telegram, Discord). It's a good concrete answer to "what is a connector, actually": one plugin, `registerChannel`, and suddenly the same agent loop from Section 2 is reachable from a radio with no internet at all. ([repo](https://github.com/Seeed-Solution/MeshClaw))

---

## 7. Naming the whole stack: Model → Loop → Graph → Harness

Everything above is one walk through four layers — worth naming explicitly as the closer, because it's the same four layers [aman.ai's "Loop and Graph Engineering" primer](https://aman.ai/primers/ai/loop-and-graph-engineering/) uses, independently, to describe this whole field:

- **Model** — the atomic call. Section 3's `Runnable`: `prompt | llm | parser`, one input, one output, no state.
- **Loop** — "one feedback-controlled unit." Section 4's ReAct cycle: Observe → Plan → Act → Verify → Update, repeated until a termination condition fires. A Loop is a Graph's degenerate case — one or two nodes, one cycle.
- **Graph** — "multiple units connected by explicit dependencies." Section 5's LangGraph: many Loops (or plain functions, routers, barriers) wired together, only where a real dependency requires it.
- **Harness** — "the operational environment surrounding a model invocation." Section 6's OpenClaw: decides *when* a Loop or Graph runs at all (a channel message, a scheduled trigger), persists memory *between* runs, delivers the result. It doesn't implement the Loop — `runAttempt()` is a black box that could contain any of the above.

**Where the frameworks not covered as their own section sit on this same stack**, for context: Strands defaults to collapsing Plan/Act/Verify into a single trusted model call — it's the Loop layer with no separate evaluator unless you explicitly add one (its Graph/Swarm patterns are opt-in, not default). CrewAI's Crew is a looser, less-formalized version of the Loop layer (a role-playing agent team); its Flow is the Graph layer, added once teams needed deterministic, checkpointed structure around the Crew.

**The practical payoff — a decision table for "which layer do I actually need," from the same primer:**

| Reach for... | When... |
|---|---|
| A single model call | The task is narrow, low-risk, easily inspected, unlikely to benefit from iteration. |
| An interactive agent | The work is exploratory, requirements are still emerging, frequent human judgment is needed. |
| A Loop | The task admits repeated attempts, the environment gives useful feedback, and success can be verified. |
| A Graph | There are independent branches, heterogeneous specialist roles, large evidence sets, or conditional routing. |
| A human gate, regardless of the above | The objective is ambiguous, the consequences are hard to reverse, or evaluation needs organizational judgment. |

That last row is the one worth remembering: none of LangChain, LangGraph, Strands, CrewAI, or OpenClaw remove the need for a human gate — they only change how cheaply and legibly you can insert one.

---

## 8. Running the examples yourself

Folder: `examples/`

| File | What it proves |
|---|---|
| `.env.example` | Copy to `.env`, set **one** of `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GROQ_API_KEY` |
| `model_picker.py` | Picks whichever provider is configured (Anthropic → OpenAI → Groq), returns a LangChain chat model — every example below is provider-agnostic |
| `01_lcel_chain_live.py` | Real `prompt \| llm \| parser` chain against your model; asserts `RunnableSequence` |
| `02_langgraph_agent_live.py` | The Section 2 worked example, for real: `create_agent` with a `get_weather` tool; prints the compiled graph's nodes/edges, then runs a live turn that calls the tool |

```bash
cd examples
pip install -r requirements.txt
cp .env.example .env      # then paste in ONE key
python3 01_lcel_chain_live.py
python3 02_langgraph_agent_live.py
```

Both scripts have been verified with a placeholder key: they build the chain/graph correctly and fail only at the actual network call, which confirms the LangChain/LangGraph mechanics themselves are correct — a real key from any of the three providers is a drop-in swap, and `model_picker.py` never changes.

---

## 9. Questions worth sitting with

- Section 1 drew a hard line between "an agent" and "RAG." In practice most production RAG systems now have *some* loop (retry on empty results, query rewriting). At what point does a RAG pipeline become "an agent"?
- If you were writing an OpenClaw harness that wraps a LangGraph agent, what would `runAttempt` need to translate between OpenClaw's `params` (tools, images, streaming callbacks) and the graph's `invoke()` input/config?
- LangGraph's `interrupt_before` pauses *between* super-steps. Where would you want an OpenClaw harness to expose that pause to a human — mid-channel-conversation, or only at session boundaries?
- Both `Runnable` and `AgentHarness` use "small required interface + optional capability mixins." What's the tradeoff versus one big required interface?
- Skills are markdown instructions, not code — the model *reads* them rather than the harness *executing* them. What kinds of agent behavior belong in a skill vs. hardcoded into a tool's implementation?
- MeshClaw puts the same agent loop behind a radio instead of the internet. What would break, or need to change, in Section 2's step-by-step turn (memory lookups, tool calls, streaming) if every round-trip is over a slow, lossy LoRa link instead of HTTP?
- Section 7's decision table puts "keep a human gate" as a check that applies regardless of which layer you picked. Where in TripSage-style systems does that gate actually belong — inside the Graph (an `interrupt_before` node), inside the Harness (an OpenClaw approval flow), or outside both?
- Section 4 lists five `AgentExecutor` gaps and Section 5 names LangGraph's fix for each one. If you were stuck on LangChain's agent family with no graph engine available, which of the five would you patch first, and which would you just accept as a limitation?

---

**[◀ Index](README.md)** · **Chapter 1 of 4** · **[Chapter 2 — Multi-Agent Architectures ▶](ch2-multi-agent-architectures.md)**
