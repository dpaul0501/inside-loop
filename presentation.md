# Anatomy of an Agent: Concept → LangChain → LangGraph → OpenClaw

**Meeting title:** Anatomy of an Agent: Concept → LangChain → LangGraph → OpenClaw

**Description:** A 30-40 min, code-first walkthrough. First half: what an agent actually *is* — memory, tools, the loop — and how that's different from a plain LLM call or RAG. Second half: that same idea traced through three real codebases: LangChain's `Runnable` (one call), LangGraph's `Pregel` graph (a stateful loop of calls), and OpenClaw's agent harness (a whole long-running, multi-channel process). Every code snippet is pulled from actual source, with line-linked GitHub references, plus runnable examples using your own Claude/OpenAI/Groq key.

---

## Agenda (39 min core + buffer — trim Section 6.3 first if running long)

| Time | Segment |
|---|---|
| 0:00 – 0:04 | What is an agent? (the big picture) |
| 0:04 – 0:11 | How an agent works: memory, knowledge base, tools — vs. a raw LLM call or RAG |
| 0:11 – 0:17 | The loop: ReAct and other agentic patterns |
| 0:17 – 0:22 | Step-by-step: one full agent turn, traced end to end |
| 0:22 – 0:27 | Layer 1 — LangChain: the `Runnable` — and where it breaks |
| 0:27 – 0:32 | Layer 2 — LangGraph: `StateGraph` → `Pregel`, the loop formalized |
| 0:32 – 0:36 | Layer 3 — OpenClaw: the agent harness, the loop made long-running |
| 0:36 – 0:39 | Layer 3b — connectors, skills, steering (the plugin surface) |
| 0:39 – ~0:44 | Live examples with your own API key + Q&A |

---

## 0. What is an agent? (4 min)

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

## 1. How an agent works: memory, knowledge base, tools (7 min)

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

## 2. The loop: ReAct and other patterns (6 min)

**ReAct** (*Reason + Act*, Yao et al. 2022) was the original recipe for getting a plain completion-style LLM to behave like an agent, purely through prompting: make the model emit interleaved `Thought → Action → Observation` text, repeated until it emits a `Final Answer`.

Modern tool-calling APIs (OpenAI `tools`, Anthropic `tool_use`) implement the *same shape* structurally instead of via prompted text: the model returns a typed tool call, the harness executes it, appends a tool-result message, and calls the model again. Same loop, cleaner interface, no parsing free-text "Thought:" lines.

Other loop shapes worth knowing, all variations on the same skeleton:

- **Plan-and-Execute** — the model produces a multi-step plan up front, then executes each step (re-planning on failure). Fewer LLM calls per step than pure ReAct; less adaptive mid-course.
- **Reflexion / self-critique** — after an answer or a failed action, the model critiques its own output and retries. A verification loop layered on top of the act loop.
- **Multi-agent / orchestrator-worker** — one agent's "tool" is literally invoking another agent. The loop nests.

The common shape underneath all of them:

```mermaid
flowchart LR
    S["state in\n(messages + memory)"] --> C["model call"]
    C --> D{"tool call,\nor final answer?"}
    D -->|"tool call"| A["act: execute tool"]
    A --> O["observation"]
    O --> S
    D -->|"final answer"| End(["done"])
```

---

## 3. Step-by-step: one full agent turn (5 min)

Worked example — same one the live demo (`examples/02_langgraph_agent_live.py`) actually runs: *"What's the weather in London right now?"*, with one tool, `get_weather(city)`.

1. **Setup** — system prompt + tool schema (`get_weather`) registered with the model ahead of time.
2. **User message arrives** — "What's the weather in London right now?"
3. **Context assembled** — system prompt + tool schema + conversation history (+ any relevant long-term memory, e.g. a saved home city, if the question needed it).
4. **LLM call #1** — the model has no weather data. It doesn't answer; it emits a tool call: `get_weather(city="London")`.
5. **Harness executes the tool** — this is real code, not the model — and gets back an observation: `"64F, light rain"`.
6. **Harness appends the observation** as a new message and calls the model again — **LLM call #2**.
7. **Model reasons over the observation**, decides no more tools are needed, emits the final natural-language answer: *"It's 64°F with light rain in London right now."*
8. **Harness delivers the answer** to the channel (CLI, Slack, WhatsApp...), and optionally writes a new fact to long-term memory.

Map this onto what's coming next:

- **Steps 4 or 6 alone** (one model call in, one completion out) = one LangChain `Runnable.invoke()`.
- **Steps 4 → 5 → 6 → 7**, the whole cycle-back-to-the-model loop = one LangGraph `graph.invoke()`, where "model" and "tools" are two nodes and the conditional edge is "does the last message have a tool call?"
- **All of steps 1–8**, plus "this could also start from a scheduled trigger, needs to land in WhatsApp, and memory has to survive to tomorrow" = what an OpenClaw harness's `runAttempt()` wraps.

---

## 4. Layer 1 — LangChain: the `Runnable`, and where it breaks (5 min)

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

### 4.1 `prompt | llm | parser` is just an operator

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

### 4.2 `invoke()` is a plain for-loop — fixed length, no cycles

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

**Where it breaks:** `self.steps` is a fixed list, known at *compose* time, executed once each, in order. There is no way to conditionally jump back to an earlier step. That's fine for `prompt | llm | parser` — but step 4→7 of the agent turn above (*model → tool → back to model → maybe another tool → back to model...*) is a **cycle of unknown length**, decided at *run* time by the model's own output. A `Runnable` sequence literally cannot express that. Early LangChain agents (`AgentExecutor`) worked around this with a hand-rolled Python `while` loop bolted *outside* the `Runnable` abstraction — no persisted state graph, no checkpointing, no clean way to pause mid-loop for a human approval. That gap is why LangGraph exists.

**Try it:** `01_langchain_lcel.py` (offline) and `examples/01_lcel_chain_live.py` (your key) both assert `isinstance(chain, RunnableSequence)` and print `.steps`.

---

## 5. Layer 2 — LangGraph: the loop, formalized (5 min)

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

(confirmed live in `02_langgraph_stategraph.py`) — it *is* a `Runnable`, so it still has `.invoke()` / `.stream()` / `.batch()`. LangGraph is built **on top of** the LangChain layer, not next to it. The difference is that its nodes are connected by a graph with **edges that can point backward** — exactly the cycle a plain `RunnableSequence` couldn't express. `create_agent` builds precisely the ReAct shape from Section 3: a `model` node, a `tools` node, and a conditional edge routing `tools → model` whenever the last message has a pending tool call.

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

**Where it still isn't enough:** `graph.invoke()` is one call, in one process, for one conversation. It doesn't listen on WhatsApp, doesn't decide which model/runtime to use per incoming message, and doesn't persist memory across days on its own — that's the next layer.

**Try it:** `02_langgraph_stategraph.py` (offline) and `examples/02_langgraph_agent_live.py` (your key — prints the actual node/edge graph `create_agent` builds and runs the London-weather example from Section 3 live: `__start__ → model → tools → model → ... → __end__`).

---

## 6. Layer 3 — OpenClaw: the agent harness, made long-running (7 min)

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

`runAttempt(params)` is a black box to OpenClaw — a harness author can implement it *as* a compiled LangGraph graph (`params` → build initial state → `graph.invoke()` → shape the result into `AgentHarnessAttemptResult`). OpenClaw doesn't know or care that a Pregel BSP loop ran inside; it only cares that `runAttempt` returns the right shape. This is the layer that turns "a loop that answers one question" into "an agent that lives in your life": always-on, listening across channels, picking a runtime per message, and persisting memory across sessions — everything Section 1–2 described as "long-term memory" and "triggers" is what `context-engine/` and `gateway/` actually are.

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

**Concrete connector example — MeshClaw:** an OpenClaw channel plugin from Seeed Studio that bridges an agent to a [Meshtastic](https://meshtastic.org/) LoRa radio mesh network — USB, WiFi, or MQTT into the mesh node, no internet required. Messages come in off-grid over radio, get routed to a harness (cloud model or a fully local one via Ollama/llama.cpp), and the reply goes back out over the mesh — or gets bridged to a completely different channel (Telegram, Discord). It's a good concrete answer to "what is a connector, actually": one plugin, `registerChannel`, and suddenly the same agent loop from Section 3 is reachable from a radio with no internet at all. ([repo](https://github.com/Seeed-Solution/MeshClaw))

---

## 7. Live examples with your own key (5 min + take-home)

Folder: `examples/`

| File | What it proves |
|---|---|
| `.env.example` | Copy to `.env`, set **one** of `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GROQ_API_KEY` |
| `model_picker.py` | Picks whichever provider is configured (Anthropic → OpenAI → Groq), returns a LangChain chat model — every example below is provider-agnostic |
| `01_lcel_chain_live.py` | Real `prompt \| llm \| parser` chain against your model; asserts `RunnableSequence` |
| `02_langgraph_agent_live.py` | The Section 3 worked example, for real: `create_agent` with a `get_weather` tool; prints the compiled graph's nodes/edges, then runs a live turn that calls the tool |

```bash
cd examples
pip install -r requirements.txt
cp .env.example .env      # then paste in ONE key
python3 01_lcel_chain_live.py
python3 02_langgraph_agent_live.py
```

Both scripts were dry-run tested during prep: with a placeholder key they build the chain/graph correctly and fail only at the actual network call (proving the LangChain/LangGraph mechanics are correct — a real key from any of the three providers is a drop-in swap, `model_picker.py` never changes).

---

## 8. Wrap-up discussion prompts

- Section 1 drew a hard line between "an agent" and "RAG." In practice most production RAG systems now have *some* loop (retry on empty results, query rewriting). At what point does a RAG pipeline become "an agent"?
- If you were writing an OpenClaw harness that wraps a LangGraph agent, what would `runAttempt` need to translate between OpenClaw's `params` (tools, images, streaming callbacks) and the graph's `invoke()` input/config?
- LangGraph's `interrupt_before` pauses *between* super-steps. Where would you want an OpenClaw harness to expose that pause to a human — mid-channel-conversation, or only at session boundaries?
- Both `Runnable` and `AgentHarness` use "small required interface + optional capability mixins." What's the tradeoff versus one big required interface?
- Skills are markdown instructions, not code — the model *reads* them rather than the harness *executing* them. What kinds of agent behavior belong in a skill vs. hardcoded into a tool's implementation?
- MeshClaw puts the same agent loop behind a radio instead of the internet. What would break, or need to change, in Section 3's step-by-step turn (memory lookups, tool calls, streaming) if every round-trip is over a slow, lossy LoRa link instead of HTTP?
