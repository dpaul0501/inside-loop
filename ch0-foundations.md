**[◀ Index](README.md)** · **Chapter 0 of 8** · **[Chapter 1 — The Chain ▶](ch1-chain.md)**

# Chapter 0 · Foundations: LLMs, RAG, Chain-of-Thought, Memory, and Tools

The vocabulary every later chapter assumes: what an agent is, how it differs from a raw model call or a RAG pipeline, what Chain-of-Thought actually adds, and one framework-agnostic trace of a full turn — before any framework's name gets attached to any of it.

---

## Contents

0. What is an agent?
1. Chain-of-Thought: reasoning as an intermediate step
2. How an agent works: memory, knowledge base, tools
3. Step-by-step: one full agent turn, traced end to end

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

## 1. Chain-of-Thought: reasoning as an intermediate step

Before any of the later chapters can make sense of ReAct, one earlier technique needs naming: **Chain-of-Thought (CoT)** prompting (Wei et al., 2022) — the discovery that asking a model to write out intermediate reasoning steps *before* its final answer measurably improves accuracy on multi-step problems, compared to asking for the answer directly. A model prompted "let's think step by step" (or shown a few worked examples that reason before answering) reliably outperforms the same model asked to jump straight to a conclusion, especially on arithmetic, logic, and multi-hop questions.

CoT on its own has no tools and no loop — it's a single completion, just a longer and more structured one, with visible reasoning text preceding the answer. That matters because it's the direct ancestor of **ReAct** (Chapter 2), which is best understood as CoT's "think before answering" habit interleaved with actual tool calls: instead of reasoning all the way to a final answer in one shot, the model reasons *one step*, acts on that reasoning, observes a real result, and only then reasons about the next step. CoT supplied the "make the reasoning explicit" half of that recipe; MRKL (also covered in Chapter 2) supplied the "route to an external tool" half. ReAct is what happens when those two ideas get fused into one loop.

---

## 2. How an agent works: memory, knowledge base, tools

### 2.1 Tools

A tool call is the model emitting *structured* output (a name + JSON args) instead of prose. The harness — not the model — executes the real code (an API call, a DB query, a shell command) and feeds the result back in as a new message ("observation"). This is the mechanism that lets a language model affect and perceive the outside world at all; without it, the model only ever produces text.

### 2.2 Memory

Two axes worth separating:

- **Short-term / working memory** — the conversation transcript sitting in the current context window. Free, automatic, but capped by context length and gone once the session ends unless something persists it.
- **Long-term memory** — a store *outside* the context window (vector DB, key-value store, structured facts) that's read from and written to across sessions, so the agent "remembers" a user's name, preferences, or a decision from last week without it being re-typed every time.

Within long-term memory it's also common to distinguish **episodic** memory (a log of past events/turns — "what happened") from **semantic** memory (distilled facts/summaries — "what's true").

### 2.3 Knowledge base / RAG

A knowledge base lookup — embed the query, similarity-search a document store, inject the top-k chunks into context — is, from the agent's point of view, **just another tool**: `search_docs(query) → observation`. Nothing structurally different from `get_weather(city)`.

### 2.4 How this differs from a raw LLM call, or from RAG

| | Raw LLM call | RAG (typical) | Agent |
|---|---|---|---|
| Memory | none beyond this context window | none beyond this context window | short-term + persisted long-term |
| Tools | none | one fixed retrieval step | any number, chosen adaptively |
| Iteration | single pass | single pass (retrieve once, generate once) | loops until the model decides it's done |
| Decides its own next step? | no | no | yes |

RAG is usually a fixed pipeline: retrieve once, stuff into the prompt, generate once — there's no decision about *whether* to retrieve, no ability to retrieve again if the first pass came back thin, no other tools in play. An agent can use RAG as one tool among several, decide adaptively whether/how many times to call it, and combine it with other actions based on what it finds. The loop is what makes it an agent rather than a pipeline.

---

## 3. Step-by-step: one full agent turn

Worked example — same one the live demo (`examples/02_langgraph_agent_live.py`) actually runs: *"What's the weather in London right now?"*, with one tool, `get_weather(city)`. Framework-agnostic on purpose — every later chapter names a different way to actually build this.

1. **Setup** — system prompt + tool schema (`get_weather`) registered with the model ahead of time.
2. **User message arrives** — "What's the weather in London right now?"
3. **Context assembled** — system prompt + tool schema + conversation history (+ any relevant long-term memory, e.g. a saved home city, if the question needed it).
4. **LLM call #1** — the model has no weather data. It doesn't answer; it emits a tool call: `get_weather(city="London")`.
5. **Harness executes the tool** — this is real code, not the model — and gets back an observation: `"64F, light rain"`.
6. **Harness appends the observation** as a new message and calls the model again — **LLM call #2**.
7. **Model reasons over the observation**, decides no more tools are needed, emits the final natural-language answer: *"It's 64°F with light rain in London right now."*
8. **Harness delivers the answer** to the channel (CLI, Slack, WhatsApp...), and optionally writes a new fact to long-term memory.

Map this onto what's coming next:

- **Steps 4 or 6 alone** (one model call in, one completion out) = one LangChain `Runnable.invoke()` — Chapter 1, next.
- **Steps 4 → 5 → 6 → 7**, the whole cycle-back-to-the-model loop = the shape Chapter 2's ReAct family runs, and later, one LangGraph `graph.invoke()` (Chapter 3) where "model" and "tools" are two nodes and the conditional edge is "does the last message have a tool call?"
- **All of steps 1–8**, plus "this could also start from a scheduled trigger, needs to land in WhatsApp, and memory has to survive to tomorrow" = what an OpenClaw harness's `runAttempt()` wraps (Chapter 5).

---

**[◀ Index](README.md)** · **Chapter 0 of 8** · **[Chapter 1 — The Chain ▶](ch1-chain.md)**
