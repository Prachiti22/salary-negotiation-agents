"""Experiment settings. Change these instead of editing the code."""

CHAT_MODEL = "llama3.1:8b"          # any Ollama chat model
EMBED_MODEL = "nomic-embed-text"    # Ollama embedding model for the RAG store
TEMPERATURE = 0.7

CHROMA_DIR = "data/chroma"
RAG_TOP_K = 3
MAX_RAG_CALLS_PER_TURN = 2
MAX_INVALID_RETRIES = 2           # re-asks after a move that breaks the agent's own limit

MAX_ROUNDS = 8                      # offers in total before the talks end with no deal
FIRST_MOVER = "recruiter"           # who makes the first offer
DELTA_CANDIDATE = 0.95              # per-round discount factor (cost of delay)
DELTA_RECRUITER = 0.95

# Private values are drawn independently and uniformly around the market median m of the
# sampled job: c, b ~ U(VALUE_LOW*m, VALUE_HIGH*m). Using the same interval for both makes the
# Chatterjee-Samuelson (1983) equilibrium an exact benchmark, and about half the scenarios have
# no zone of agreement (c > b), which the efficiency metrics need.
VALUE_LOW, VALUE_HIGH = 0.85, 1.15

NUM_PREDICT = 300                   # max tokens per agent reply (keeps runs fast)
REQUEST_TIMEOUT = 120               # seconds before an Ollama call is abandoned


def make_llm():
    """The chat model both agents use. Change CHAT_MODEL above to try another one."""
    from langchain_ollama import ChatOllama
    return ChatOllama(model=CHAT_MODEL, temperature=TEMPERATURE, format="json",
                      num_predict=NUM_PREDICT, client_kwargs={"timeout": REQUEST_TIMEOUT})
