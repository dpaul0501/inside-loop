**[◀ Index](README.md)** · **[◀ Chapter 1](ch1-chain.md)** · **Chapter 2 of 8** · **[Chapter 3 — Graph & LangGraph ▶](ch3-graph-and-langgraph.md)**

# Chapter 2 · Loop Engineering: ReAct and the Agent-Framework Menagerie

Chapter 1 ended on a gap: a `Runnable` sequence can't cycle, so a model that needs to call a tool, look at the result, and maybe call another tool has nowhere to put that "maybe" inside the abstraction. The fix that existed *before* graphs did wasn't a new data structure — it was a loop wrapped around the chain from the outside, plus a specific recipe for what the model inside that loop should say at each turn. This chapter covers that recipe, the family of concrete implementations it spawned inside LangChain specifically, and then widens out to how four different frameworks — LangChain, Strands, Pydantic AI, and CrewAI — each made a genuinely different design bet about what a "loop" should even look like, before any of them reach for a graph.

---

## Contents

1. ReAct, and where it comes from
2. The agent family: one recipe, many dialects
3. The actual prompt, and the actual parser
4. `AgentExecutor`, and exactly where it runs out of road
5. Design principles across the loop-engineering landscape: LangChain vs. Strands vs. Pydantic AI vs. CrewAI

---

## 1. ReAct, and where it comes from

**ReAct** (*Reason + Act*, Yao et al. 2022) is the original recipe for getting a plain completion-style LLM to behave like an agent, purely through prompting — and it didn't appear from nowhere. It fuses two separate ideas that predate it: Chapter 0's **Chain-of-Thought** (make the model's intermediate reasoning explicit, as text, before it commits to an answer) and **MRKL** ("Modular Reasoning, Knowledge and Language," Karpas et al., AI21 Labs, 2022), which established a few months earlier: route a query to whichever external module — a calculator, a search index, a database — can actually answer it, rather than making the LLM guess at arithmetic or facts it was never going to know reliably.

MRKL's routing was a separate, discrete decision made by a router sitting outside the model. ReAct's contribution was folding that decision *into* the model's own generated text, interleaved with the Chain-of-Thought reasoning that justifies it: the model emits `Thought → Action → Action Input`, the harness runs the action and appends `Observation`, and the model keeps going until it emits a `Final Answer`. The reasoning step isn't decorative — it's what lets the model justify *why* this tool, *now*, in its own words, which turned out to make the tool choice itself more reliable than a bare router picking blind.

```mermaid
flowchart LR
    S["state in\n(messages + memory)"] --> C["model call"]
    C --> D{"tool call,\nor final answer?"}
    D -->|"tool call"| A["act: execute tool"]
    A --> O["observation"]
    O --> S
    D -->|"final answer"| End(["done"])
```

## 2. The agent family: one recipe, many dialects

That recipe shipped as real, runnable code — not as one agent type but as a small family, because "make the model reason about actions" needed different scaffolding for different jobs:

- **Zero-shot ReAct** (`ZERO_SHOT_REACT_DESCRIPTION`) — the "pure" version: no memory, one question in, tool descriptions in the prompt, reason-then-act until done. Every call starts cold.
- **Conversational ReAct** (`CONVERSATIONAL_REACT_DESCRIPTION`) — the same loop with a memory buffer threaded through the prompt, so "it" in a follow-up question resolves against the last few turns instead of failing.
- **Self-ask-with-search** (Press et al. — a ReAct sibling, not ReAct itself) — decomposes one compound question into an explicit chain of sub-questions, answering each with a search tool before composing the final answer. Narrower than ReAct — one tool, one decomposition strategy — but the same "make the reasoning explicit, then act on it" bet.
- **OpenAI Functions / Tools agents** — the pivot point. Everything above gets the model's action out of *free text*: `Action: search_flights`, `Action Input: {"city": "London"}`, parsed line by line, and a stray extra space or a missing colon throws a parsing exception that kills the whole run. Once OpenAI fine-tuned models to emit a structured, typed function call directly instead, that entire parsing layer became unnecessary — ReAct's shape, kept, with the fragile text-parsing step deleted.
- **Plan-and-Execute** — commits to a multi-step plan *up front* rather than deciding one step at a time, re-planning only on failure. Fewer round-trips than ReAct; less able to react to a surprise mid-plan.
- **Reflexion / self-critique** — a loop wrapped around the loop: after an attempt, the model critiques its own output and retries, adding a verification pass plain ReAct doesn't have.
- **Multi-agent / orchestrator-worker** — one agent's "tool" is literally invoking another agent. The loop nests.

Every variant above is a different dialect of Section 1's one diagram — different rules for memory, planning, or verification, wrapped around the same reason → act → observe skeleton.

## 3. The actual prompt, and the actual parser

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

That regex is the entire contract between "the model said something" and "the harness knows what to do next." If the model writes `Action:search_flights` with no space, or numbers its steps as `Action 1:` in a way the regex doesn't expect, or produces both an `Action` and a `Final Answer` in the same completion, `parse` raises `OutputParserException` and the run stops — not because the model's *reasoning* was wrong, but because its formatting didn't match a hand-written pattern. This is the concrete, verifiable version of the claim above: tool-calling APIs replaced this exact file with a typed field on the API response, and the failure mode it enabled simply stopped being possible.

## 4. `AgentExecutor`, and exactly where it runs out of road

In LangChain specifically, this whole family ran on one execution mechanism: **`AgentExecutor`**, a hand-rolled Python `while` loop sitting *outside* the `Runnable` abstraction from Chapter 1, calling a chain repeatedly until it produced a final answer. It worked — and it's exactly where the next set of problems came from, each one a direct consequence of "the loop is a bare `while` statement, not a data structure":

- **No persisted, inspectable state.** The loop's progress lives in local Python variables inside one function call. There's no checkpoint boundary — Chapter 3's superstep snapshot doesn't exist here — so a crash mid-loop loses everything, with no equivalent of "reload and continue from step 4."
- **No native parallelism.** If the model decides it needs weather *and* traffic in the same turn, `AgentExecutor` has no concept of "these two don't depend on each other, run them together" — tool calls go one at a time, unlike the same-superstep fan-out from Chapter 3.
- **No structured pause point.** Stopping mid-loop for a human to approve a booking means hand-rolling a sentinel value or an exception and catching it in the calling code — there's no equivalent of `interrupt_before`.
- **Multi-agent composition stays opaque.** Nesting one `AgentExecutor` inside another as a "tool" works, but the inner loop's intermediate steps are invisible to anything trying to coordinate several agents against shared state — no schema a supervisor could reason about, just a black box that eventually returns text.
- **Observability is a transcript, not data.** `AgentExecutor` gives a verbose `Thought/Action/Observation` log — readable, but not a structure you can query, diff, or assert against, the way Chapter 4's routing-function tests can.

None of this is a knock on ReAct the *idea* — the idea is exactly right, and it's still what every LangGraph agent's model-and-tools loop actually does, turn to turn. What changed is the engineering underneath it: Chapter 3 takes this same loop and gives it a data structure instead of a `while` statement, which is what turns each bullet above into a named, solved primitive. In order: **checkpointing**, **`Send`**, **`interrupt()`**, **subgraphs**, and **structured state** — all five with full TripSage code in [Chapter 4](ch4-graph-engineering.md).

---

## 5. Design principles across the loop-engineering landscape

`AgentExecutor` is one answer to "how do you engineer the loop layer." It's not the only one, and the other answers disagree with it on purpose, not by accident. Four frameworks, four different bets about what belongs inside the loop versus what belongs one layer up:

| Framework | Loop mechanism | The design bet | Where it runs out of road |
|---|---|---|---|
| **LangChain** (`AgentExecutor`, legacy) | Hand-rolled `while`, external to the model — text-parsed originally (Section 3), typed tool calls in later versions | Composability: the loop is just glue holding `Runnable`s together, so anything that works as a `Runnable` slots in | The five gaps in Section 4 — no checkpoint, no parallelism, no pause point, opaque nesting, transcript-not-data |
| **Strands** | Loop lives *inside* the SDK, opaque to the caller — `Agent(model, system_prompt, tools)` and the loop mechanics are never exposed as code you write | Trust the model: minimize orchestration code on the assumption the model's own judgment about what to do next is usually right; add explicit structure (Graph, Swarm, Workflow) only when you specifically don't trust it | The same opacity that makes a single agent trivial to stand up makes a *multi*-agent system's intermediate steps invisible to anything trying to audit or checkpoint it — same shape as `AgentExecutor`'s "opaque nesting" gap, hit for a different reason |
| **Pydantic AI** | Loop lives inside the SDK too, similar shape to Strands — but every tool call's arguments and the agent's final output are Pydantic models, validated on the way in and out | Type safety at the boundary, not control-flow structure: a validation failure gets fed back to the model as a retry *within the same loop*, and the final output type is known to your IDE and type checker before the code ever runs | No native branching either — reaching for real structure means a second, separate library (`pydantic-graph`), whose own docs recommend LangGraph once you need serious branching or checkpointing |
| **CrewAI** (`Crew`) | Each `Agent` runs its own ReAct-shaped loop internally; a `Process` (`Sequential` or `Hierarchical`) decides *which* agent's loop runs next, with a manager agent doing the delegating in the hierarchical case | Team metaphor: the loop is scoped per-role, and coordination between roles is a manager's decision, not a declared graph edge — mirrors how a human team divides work | No persisted, checkpointed state until you wrap the Crew in a `Flow` — functionally the same list of `AgentExecutor` gaps, which is exactly why CrewAI built Flow at all (Chapter 6 covers this in TripSage terms) |

The pattern across all four, restated as one sentence: **every framework's loop layer eventually hits the same five problems** — durability, parallelism, pausability, composability, observability — **and every framework's answer is some version of "add a graph."** LangChain's answer is LangGraph. Strands' answer is its own opt-in Graph/Swarm/Workflow patterns. Pydantic AI's answer is a separate library it explicitly hands off to. CrewAI's answer is Flow. Chapter 3 covers the first of these in full depth, because it's the one this whole book traces most closely — but the reason to know the other three exist is that they're independent confirmation the gap is real, not an artifact of one team's specific implementation choices.

---

**[◀ Index](README.md)** · **[◀ Chapter 1](ch1-chain.md)** · **Chapter 2 of 8** · **[Chapter 3 — Graph & LangGraph ▶](ch3-graph-and-langgraph.md)**
