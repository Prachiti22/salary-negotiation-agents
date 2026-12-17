"""Check everything is ready before a long run.

Usage: python -m scripts.check_setup
"""
import json
import time
from pathlib import Path

from langchain_core.messages import HumanMessage

from src import config


def ok(msg):
    print(f"  OK   {msg}")


def fail(msg, fix):
    print(f"  FAIL {msg}\n       Fix: {fix}")
    raise SystemExit(1)


def main():
    print("Checking setup...")
    try:
        import ollama
        names = [m.model for m in ollama.list().models]
    except Exception as e:
        fail(f"cannot reach Ollama ({e})", "open the Ollama app, or run `ollama serve` in another terminal")
    ok("Ollama is running")
    for need in (config.CHAT_MODEL, config.EMBED_MODEL):
        if not any(n.split(":")[0] == need.split(":")[0] and (":" not in need or n == need) for n in names):
            fail(f"model {need} not downloaded", f"ollama pull {need}")
        ok(f"model {need} is downloaded")

    t = time.time()
    reply = config.make_llm().invoke([HumanMessage(
        'Reply with JSON only: {"action": "offer", "salary": 120000, "message": "hello"}')]).content
    try:
        json.loads(reply)
    except json.JSONDecodeError:
        fail(f"model did not return valid JSON: {reply[:120]}", "try another CHAT_MODEL in src/config.py")
    ok(f"chat model returns JSON ({time.time() - t:.1f}s per reply)")

    if not Path("data/jobs.json").exists():
        fail("salary database not built", "python -m scripts.build_salary_db data/<your BLS file>.xlsx")
    from src.rag_tool import load_store
    hits = load_store().as_retriever(search_kwargs={"k": 1}).invoke("software developer salary New York")
    if not hits:
        fail("salary database is empty", "rebuild it with scripts.build_salary_db")
    ok(f"salary database works, e.g.: {hits[0].page_content[:90]}...")
    print("All good. Next: python -m scripts.run_negotiation --cand-rag --rec-rag")


if __name__ == "__main__":
    main()
