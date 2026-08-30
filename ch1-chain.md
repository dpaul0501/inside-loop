**[◀ Index](README.md)** · **[◀ Chapter 0](ch0-foundations.md)** · **Chapter 1 of 8** · **[Chapter 2 — Loop Engineering ▶](ch2-loop-engineering.md)**

# Chapter 1 · The Chain: LangChain's `Runnable`

Everything after Chapter 0's step-by-step trace needs a name for "one call, composed." LangChain's `Runnable` is that unit — and this chapter is as much about its one hard limit as about what it does well, because that limit is what the rest of the book exists to solve.

---

## Repo

[github.com/langchain-ai/langchain](https://github.com/langchain-ai/langchain) (branch `master`)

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

## 1. `prompt | llm | parser` is just an operator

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

## 2. `invoke()` is a plain for-loop — fixed length, no cycles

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

**Where it breaks:** `self.steps` is a fixed list, known at *compose* time, executed once each, in order. There is no way to conditionally jump back to an earlier step. That's fine for `prompt | llm | parser` — but step 4→7 of Chapter 0's agent turn (*model → tool → back to model → maybe another tool → back to model...*) is a **cycle of unknown length**, decided at *run* time by the model's own output. A `Runnable` sequence literally cannot express that. This is a real, unavoidable gap, not a missing feature someone forgot — and it's not a graph that filled it first. Chapter 2 covers what did.

**Try it:** `01_langchain_lcel.py` (offline) and `examples/01_lcel_chain_live.py` (your key) both assert `isinstance(chain, RunnableSequence)` and print `.steps`.

---

**[◀ Index](README.md)** · **[◀ Chapter 0](ch0-foundations.md)** · **Chapter 1 of 8** · **[Chapter 2 — Loop Engineering ▶](ch2-loop-engineering.md)**
