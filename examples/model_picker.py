"""
Shared model picker for the LangChain/LangGraph examples.

Loads .env, then picks whichever provider has a key set -- checked in
order Anthropic (Claude) -> OpenAI -> Groq -- and returns a ready-to-use
LangChain chat model. All three providers implement the same
BaseChatModel / Runnable interface, so every other example file doesn't
care which one it got.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def get_chat_model():
    """Return (provider_name, chat_model) for the first configured provider."""

    if os.getenv("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic

        model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5")
        return "anthropic", ChatAnthropic(model=model, temperature=0)

    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        return "openai", ChatOpenAI(model=model, temperature=0)

    if os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq

        model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        return "groq", ChatGroq(model=model, temperature=0)

    raise RuntimeError(
        "No API key found. Copy examples/.env.example to examples/.env "
        "and set ANTHROPIC_API_KEY, OPENAI_API_KEY, or GROQ_API_KEY."
    )


if __name__ == "__main__":
    provider, llm = get_chat_model()
    print(f"Picked provider: {provider}")
    print(f"Model class: {type(llm).__name__}")
