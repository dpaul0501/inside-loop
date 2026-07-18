"""
Live LCEL example -- needs a real key in .env (Anthropic, OpenAI, or Groq).

Same mechanism as the offline demo (01_langchain_lcel.py): prompt | llm |
parser is just Runnable.__or__ nesting three Runnables into one
RunnableSequence. Here the middle step is a real chat model instead of a
RunnableLambda stand-in.
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence

from model_picker import get_chat_model

provider, llm = get_chat_model()

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a terse teaching assistant. One sentence answers."),
        ("human", "{question}"),
    ]
)
parser = StrOutputParser()

chain = prompt | llm | parser  # Runnable.__or__ x2 -> one RunnableSequence

print(f"Using provider: {provider}")
print("type(chain) ->", type(chain))
assert isinstance(chain, RunnableSequence)
print("chain.steps ->", [type(s).__name__ for s in chain.steps])

answer = chain.invoke({"question": "What problem does LangGraph solve that LangChain alone doesn't?"})
print("\nAnswer:\n", answer)
