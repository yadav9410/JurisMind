"""Check your Groq key and that the model IDs in config.py really exist.

    python -m scripts.check_groq

Uses 2 tiny LLM calls (a few hundred tokens). Model names change over time; if a name is
missing, set GROQ_MODEL / GROQ_FAST_MODEL in .env to one from the list printed below.
"""
from jurismind import config
from jurismind.llm import LLMClient


def main() -> None:
    from groq import Groq  # installed together with langchain-groq

    client = Groq(api_key=config.GROQ_API_KEY)
    ids = sorted(m.id for m in client.models.list().data)
    print("Models on your account that look relevant:")
    for model_id in ids:
        if "gpt-oss" in model_id:
            print(f"  - {model_id}")
    print(f"GROQ_MODEL (writer, critic): {config.GROQ_MODEL} -> {'OK' if config.GROQ_MODEL in ids else 'NOT FOUND - fix it in .env'}")
    if config.GROQ_FAST_MODEL:
        print(f"GROQ_FAST_MODEL (planner, queries): {config.GROQ_FAST_MODEL} -> "
              f"{'OK' if config.GROQ_FAST_MODEL in ids else 'NOT FOUND - fix it in .env'}")
    else:
        print("GROQ_FAST_MODEL not set: the planner and query writer use GROQ_MODEL too.")

    llm = LLMClient()
    for fast in (True, False):
        answer = llm.ask("You are a connectivity test.", "Reply with the single word OK.",
                         max_tokens=400, fast=fast, label="check")
        print(f"{'fast' if fast else 'main'} model replied: {answer!r}")
    print(f"tokens used: {llm.tokens_used}")


if __name__ == "__main__":
    main()
