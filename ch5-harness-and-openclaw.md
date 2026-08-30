**[◀ Index](README.md)** · **[◀ Chapter 4](ch4-graph-engineering.md)** · **Chapter 5 of 8** · **[Chapter 6 — Multi-Agent Architectures ▶](ch6-multi-agent-architectures.md)**

# Chapter 5 · Harness & OpenClaw: the Loop Made Long-Running

Chapter 3's `graph.invoke()` is one call, in one process, for one conversation. It doesn't listen on WhatsApp, doesn't decide which model or runtime to use for a given incoming message, and doesn't persist memory across days on its own. This chapter is about the layer that turns "a loop (or graph) that answers one question" into "an agent that lives in your life" — using OpenClaw, a newer (2026) open-source personal-agent runtime, as the concrete instance.

---

## Repo

[github.com/openclaw/openclaw](https://github.com/openclaw/openclaw) (branch `main`) — memory, tools, triggers, and channel delivery (WhatsApp, Discord, Slack, iMessage, CLI) wrapped around a model so it can act between turns, not just answer one prompt.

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

## 1. The harness contract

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

Only `id`, `label`, `supports()`, and `runAttempt()` are required — same shape as `Runnable` from Chapter 1: a small required interface, optional richer capabilities layered on.

## 2. Where LangGraph plugs in

```mermaid
flowchart TD
    Msg(["Incoming message on a channel"]) --> Core["OpenClaw core resolves:\nprovider, model, auth, transcript,\nworkspace/sandbox/tool policy"]
    Core --> P3{"which harness?\n(.supports(ctx))"}
    P3 --> Run["harness.runAttempt(params)\n= ONE prepared turn"]
    Run --> Transcript["Mirror output into OpenClaw\ntranscript + channel delivery + memory"]
```

`runAttempt(params)` is a black box to OpenClaw — a harness author can implement it *as* a compiled LangGraph graph (`params` → build initial state → `graph.invoke()` → shape the result into `AgentHarnessAttemptResult`). OpenClaw doesn't know or care that a Pregel BSP loop ran inside; it only cares that `runAttempt` returns the right shape. This is the layer that turns "a loop that answers one question" into "an agent that lives in your life": always-on, listening across channels, picking a runtime per message, and persisting memory across sessions — everything Chapter 0 called "long-term memory" is what `context-engine/` actually is, and triggers (introduced here) are what let `gateway/` start a turn without a human typing anything.

**Try it:** `03_openclaw_harness.ts` (real registration shape — requires a full OpenClaw install to run standalone).

## 3. The plugin surface: connectors, skills, steering

`AgentHarness` (Section 1) is only **one** of the things a plugin can register. The [Plugin SDK](https://docs.openclaw.ai/plugins/sdk-overview) is a general contract: every plugin exports a `register(api)` callback, and calls typed methods on the `OpenClawPluginApi` object to add a capability — a harness, a channel, a provider, a tool, a hook:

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

**Skills** close the loop back to Chapter 0's tools. A tool is the *capability* (a function the model can call); a **skill** is a markdown instruction file — `SKILL.md`, YAML frontmatter (`name`, `description`, `user-invocable`, `disable-model-invocation`, `command-dispatch`) plus a body — that teaches the model *when and how* to reach for a tool. Skills are discovered from six locations in precedence order (workspace → project → personal → managed → bundled → extra dirs), and can be gated on requirements (`requires.bins`, `requires.env`, `requires.config`) so a skill only becomes eligible if its dependencies are actually present. In other words: tools give the agent hands, skills are the instructions taped to the wall telling it which hand to use for which job. ([docs](https://docs.openclaw.ai/tools/skills))

**Steering** is `/steer <message>` — a way to inject guidance into a run that's *already in progress*, instead of queuing a new message behind it. It targets the active run for the current session and delivers at "the next supported runtime boundary" — if that's ringing a bell, it's the same seam as `interrupt_before` in Chapter 3: LangGraph's super-step boundary is *a* runtime boundary a harness can expose steering through. If the runtime can't accept mid-run injection, `/steer` degrades gracefully to a normal queued prompt. ([docs](https://docs.openclaw.ai/tools/steer))

**Concrete connector example — MeshClaw:** an OpenClaw channel plugin from Seeed Studio that bridges an agent to a [Meshtastic](https://meshtastic.org/) LoRa radio mesh network — USB, WiFi, or MQTT into the mesh node, no internet required. Messages come in off-grid over radio, get routed to a harness (cloud model or a fully local one via Ollama/llama.cpp), and the reply goes back out over the mesh — or gets bridged to a completely different channel (Telegram, Discord). It's a good concrete answer to "what is a connector, actually": one plugin, `registerChannel`, and suddenly the same agent loop from Chapter 0 is reachable from a radio with no internet at all. ([repo](https://github.com/Seeed-Solution/MeshClaw))

## 4. Naming the whole stack: Model → Loop → Graph → Harness

Worth naming explicitly, because it's the same four layers [aman.ai's "Loop and Graph Engineering" primer](https://aman.ai/primers/ai/loop-and-graph-engineering/) uses, independently, to describe this whole field:

- **Model** — the atomic call. Chapter 1's `Runnable`: `prompt | llm | parser`, one input, one output, no state.
- **Loop** — "one feedback-controlled unit." Chapter 2's ReAct cycle: Observe → Plan → Act → Verify → Update, repeated until a termination condition fires. A Loop is a Graph's degenerate case — one or two nodes, one cycle.
- **Graph** — "multiple units connected by explicit dependencies." Chapter 3's LangGraph: many Loops (or plain functions, routers, barriers) wired together, only where a real dependency requires it.
- **Harness** — "the operational environment surrounding a model invocation." This chapter's OpenClaw: decides *when* a Loop or Graph runs at all (a channel message, a scheduled trigger), persists memory *between* runs, delivers the result. It doesn't implement the Loop — `runAttempt()` is a black box that could contain any of the above.

**Where the frameworks not covered as their own chapter sit on this same stack**, for context: Strands defaults to collapsing Plan/Act/Verify into a single trusted model call — it's the Loop layer with no separate evaluator unless you explicitly add one (its Graph/Swarm patterns are opt-in, not default). CrewAI's Crew is a looser, less-formalized version of the Loop layer (a role-playing agent team); its Flow is the Graph layer, added once teams needed deterministic, checkpointed structure around the Crew.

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

## Running the examples yourself

Folder: `examples/`

| File | What it proves |
|---|---|
| `.env.example` | Copy to `.env`, set **one** of `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GROQ_API_KEY` |
| `model_picker.py` | Picks whichever provider is configured (Anthropic → OpenAI → Groq), returns a LangChain chat model — every example below is provider-agnostic |
| `01_lcel_chain_live.py` | Real `prompt \| llm \| parser` chain against your model; asserts `RunnableSequence` |
| `02_langgraph_agent_live.py` | Chapter 0's worked example, for real: `create_agent` with a `get_weather` tool; prints the compiled graph's nodes/edges, then runs a live turn that calls the tool |

```bash
cd examples
pip install -r requirements.txt
cp .env.example .env      # then paste in ONE key
python3 01_lcel_chain_live.py
python3 02_langgraph_agent_live.py
```

Both scripts have been verified with a placeholder key: they build the chain/graph correctly and fail only at the actual network call, which confirms the LangChain/LangGraph mechanics themselves are correct — a real key from any of the three providers is a drop-in swap, and `model_picker.py` never changes.

---

## Questions worth sitting with

- Chapter 0 drew a hard line between "an agent" and "RAG." In practice most production RAG systems now have *some* loop (retry on empty results, query rewriting). At what point does a RAG pipeline become "an agent"?
- If you were writing an OpenClaw harness that wraps a LangGraph agent, what would `runAttempt` need to translate between OpenClaw's `params` (tools, images, streaming callbacks) and the graph's `invoke()` input/config?
- LangGraph's `interrupt_before` pauses *between* super-steps. Where would you want an OpenClaw harness to expose that pause to a human — mid-channel-conversation, or only at session boundaries?
- Both `Runnable` and `AgentHarness` use "small required interface + optional capability mixins." What's the tradeoff versus one big required interface?
- Skills are markdown instructions, not code — the model *reads* them rather than the harness *executing* them. What kinds of agent behavior belong in a skill vs. hardcoded into a tool's implementation?
- MeshClaw puts the same agent loop behind a radio instead of the internet. What would break, or need to change, in Chapter 0's step-by-step turn (memory lookups, tool calls, streaming) if every round-trip is over a slow, lossy LoRa link instead of HTTP?
- Section 4's decision table puts "keep a human gate" as a check that applies regardless of which layer you picked. Where in TripSage-style systems does that gate actually belong — inside the Graph (an `interrupt_before` node), inside the Harness (an OpenClaw approval flow), or outside both?
- Chapter 2 lists five `AgentExecutor` gaps and Chapter 3 names LangGraph's fix for each one. If you were stuck on LangChain's agent family with no graph engine available, which of the five would you patch first, and which would you just accept as a limitation?

---

**[◀ Index](README.md)** · **[◀ Chapter 4](ch4-graph-engineering.md)** · **Chapter 5 of 8** · **[Chapter 6 — Multi-Agent Architectures ▶](ch6-multi-agent-architectures.md)**
