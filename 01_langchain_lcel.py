"""
LangChain internals demo — no API key needed.

Shows what `prompt | llm | parser` *actually* does under the hood:
every Runnable implements __or__, which just builds a RunnableSequence.
We use RunnableLambda stand-ins instead of a real LLM so this runs offline.
"""

from langchain_core.runnables import RunnableLambda, RunnableSequence


def add_greeting(name: str) -> str:
    return f"Hello, {name}!"


def shout(text: str) -> str:
    return text.upper()


step1 = RunnableLambda(add_greeting)
step2 = RunnableLambda(shout)

# The "|" operator (LCEL) -----------------------------------------
# step1.__or__(step2) runs under the hood and returns a RunnableSequence.
chain = step1 | step2

print("type(chain) ->", type(chain))
assert isinstance(chain, RunnableSequence)
print("chain.steps ->", chain.steps)

# invoke() walks chain.steps in order, feeding each output into the next
# (see RunnableSequence.invoke in langchain_core/runnables/base.py)
result = chain.invoke("Deb")
print("result ->", result)

# Manually doing what invoke() does, to make the mechanism explicit:
manual = step1.invoke("Deb")
manual = step2.invoke(manual)
assert manual == result
print("manual replay matches chain.invoke:", manual == result)
