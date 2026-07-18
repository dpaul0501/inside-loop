# Going Deeper: LangChain, LangGraph & OpenClaw Internals

**Meeting title:** Under the Hood: LangChain, LangGraph & OpenClaw

**Description:** A 30-45 min code-first walkthrough of what actually happens beneath `prompt | llm`, `StateGraph.compile()`, and an OpenClaw agent harness — reading real source, not just docs.

---

## Agenda (35 min core + 10 min buffer)

| Time | Segment |
|---|---|
| 0:00 – 0:05 | Framing: three layers of the modern agent stack (chain → graph → harness) |
| 0:05 – 0:15 | LangChain deep dive: LCEL / `Runnable` internals (code) |
| 0:15 – 0:28 | LangGraph deep dive: `StateGraph` → `Pregel` super-steps (code) |
| 0:28 – 0:38 | OpenClaw deep dive: the agent harness contract (code) |
| 0:38 – 0:45 | How the three connect + Q&A |

Companion files (same folder): `01_langchain_lcel.py`, `02_langgraph_stategraph.py`, `03_openclaw_harness.ts`. Run the two `.py` files live — both execute with no API key.

---

## 1. Framing (5 min)

Three layers, increasing scope:

- **LangChain** — the unit of composition is a single call (`Runnable`). `prompt | llm | parser`.
- **LangGraph** — the unit of composition is a stateful graph of steps that can loop, branch, and pause. Built on `Runnable`, but adds a scheduler.
- **OpenClaw** — the unit of composition is a whole running agent (memory, channels, tools, triggers) with a pluggable **harness** deciding which runtime actually executes a turn — could be an embedded LangGraph-style loop, or a native runtime like Codex.

---

## 2. LangChain: what `|` really does (10 min)

Source: `langchain_core/runnables/base.py` in [langchain-ai/langchain](https://github.com/langchain-ai/langchain).

Every `Runnable` implements `__or__`. This is the entire mechanism behind LCEL syntax:

```python
# langchain_core/runnables/base.py, class Runnable
def __or__(self, other) -> RunnableSerializable[Input, Any]:
    """Compose this Runnable with another object to create a RunnableSequence."""
    return RunnableSequence(self, coerce_to_runnable(other))
```

So `prompt | llm | parser` is just nested calls to `__or__`, producing one `RunnableSequence` holding `[prompt, llm, parser]` in `.steps`.

`invoke()` on that sequence is a plain loop — no magic, just sequential calls with callback bookkeeping for tracing:

```python
# langchain_core/runnables/base.py, class RunnableSequence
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

**Run live:** `01_langchain_lcel.py` builds a chain from two `RunnableLambda`s, asserts the result is a `RunnableSequence`, and manually replays the same loop to prove `invoke()` isn't doing anything hidden.

**Takeaway for the room:** LCEL isn't a DSL — it's operator overloading over a class hierarchy every `Runnable` shares (also why `.batch`, `.stream`, `.ainvoke` come "for free": they're defined once on the base class).

---

## 3. LangGraph: `StateGraph` is a `Pregel` program (13 min)

Source: `langgraph/graph/state.py` and `langgraph/pregel/_loop.py` in [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph).

`StateGraph.compile()` doesn't return a custom graph-runner class — it returns a `CompiledStateGraph`, and that class's actual MRO is:

```
CompiledStateGraph → Pregel → PregelProtocol → Runnable → ABC → Generic → object
```

(confirmed live by `02_langgraph_stategraph.py`, which prints `type(graph).__mro__`). That's why a compiled graph itself has `.invoke()`, `.stream()`, `.batch()` — it *is* a `Runnable`.

The execution model is Google's **Pregel**: bulk-synchronous "super-steps." Each tick runs every node whose inputs are ready, in parallel, then checkpoints, then figures out what's ready next:

```python
# langgraph/pregel/_loop.py, class PregelLoop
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

Each `tick()` = one super-step: figure out which nodes are runnable this round (based on which channels got new writes), checkpoint, optionally interrupt (this is what powers human-in-the-loop), then hand `self.tasks` off to the executor.

**Run live:** `02_langgraph_stategraph.py` builds a graph where `START → A` and `START → B` fan out (no dependency between them → same super-step, run in parallel), and both feed into `C` (waits for both → next super-step). The `graph.stream()` output shows this directly: `A` and `B` emit in one batch of updates, `C` only after.

**Takeaway for the room:** "graph" here means BSP scheduler, not just a DAG library — the super-step boundary is exactly where interrupts, checkpointing, and human-in-the-loop resumption attach.

---

## 4. OpenClaw: the agent harness contract (10 min)

Source: [OpenClaw plugin SDK docs — Agent harness plugins](https://docs.openclaw.ai/plugins/sdk-agent-harness) ([github.com/openclaw/openclaw](https://github.com/openclaw/openclaw)).

OpenClaw is a newer (2026) open-source personal-agent runtime — it wraps a model with memory, tools, triggers, and channels (WhatsApp, Discord, Slack, etc.) so it can act autonomously between turns, not just answer one prompt.

Key idea to land: by the time a **harness** is invoked, OpenClaw's core has *already* resolved provider/model, auth, context budget, the session transcript, workspace/sandbox/tool policy, and channel callbacks. A harness is only the low-level executor for **one prepared turn** — it doesn't pick providers or replace channels.

```typescript
// openclaw/plugin-sdk/agent-harness — real registration shape
const myHarness: AgentHarness = {
  id: "my-harness",
  label: "My native agent harness",

  supports(ctx) {
    return ctx.provider === "my-provider"
      ? { supported: true, priority: 100 }
      : { supported: false };
  },

  async runAttempt(params) {
    // params.prompt, params.tools, params.images,
    // params.onPartialReply, params.onAgentEvent, params.runtimePlan
    return await runMyNativeTurn(params);
  },
};

export default definePluginEntry({
  id: "my-native-agent",
  name: "My Native Agent",
  description: "Runs selected models through a native agent daemon.",
  register(api) {
    api.registerAgentHarness(myHarness);
  },
});
```

Selection policy (core's actual order, not the plugin's choice):

1. Model-scoped runtime policy wins.
2. Provider-scoped runtime policy next.
3. `auto` mode asks every registered harness's `supports(ctx)`.
4. No match → falls back to OpenClaw's embedded runtime.

Once a harness claims a turn, OpenClaw never replays it through a different runtime mid-turn — that's what keeps auth and side effects (tool calls, sent messages) from duplicating. This is the exact mechanism the bundled `codex` harness uses to let Codex own its native thread/resume/compaction while OpenClaw still owns the visible chat transcript, approvals, and tool policy.

**Takeaway for the room:** a "harness" in this world is an adapter contract, structurally similar to how `Runnable` is an adapter contract in LangChain — different runtimes (embedded loop, Codex, a Claude CLI) all get called the same way by core.

---

## 5. How the three connect (5-7 min)

- A **`Runnable`** is the atomic composable unit (LangChain).
- A **compiled graph is itself a `Runnable`**, plus a BSP scheduler on top for state, parallelism, interrupts (LangGraph).
- A **harness** is the thing that actually executes one agent turn inside a longer-lived, multi-channel process — LangGraph's loop could *be* a harness's internal implementation; OpenClaw doesn't care what's inside as long as it honors the contract (LangChain/LangGraph work happens *inside* `runAttempt`).

Discussion prompt for Q&A: "If you were writing an OpenClaw harness that wraps a LangGraph agent, what would `runAttempt` need to translate between OpenClaw's `params` and the graph's `invoke()` config?"
