import os
from dataclasses import dataclass, fields


@dataclass
class Settings:
    """Every field can be set from the environment as RAG_<NAME>, e.g. RAG_LLM_MODEL."""

    index_path: str = "papers.sqlite"

    # Models that run on this machine. An embedding model written as "openai:<name>"
    # is called through the OpenAI API instead. An empty reranker turns reranking off.
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    reranker_model: str = "Qwen/Qwen3-Reranker-0.6B"
    dtype: str = "auto"  # auto: float32 on a CPU, the model's own type on a GPU

    # Any server that speaks the OpenAI chat API: OpenAI, Ollama, vLLM, llama.cpp.
    llm_model: str = "gpt-6-luna"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_temperature: str = ""  # empty: the server's default

    chunk_words: int = 180
    candidates: int = 50  # taken from each of the two searches
    rerank_top: int = 20  # fused candidates read by the reranker
    context_chars: int = 6000  # passage text handed to the language model
    followups: int = 0  # extra searches the language model may ask for

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        values = {}
        for field in fields(cls):
            raw = os.environ.get(f"RAG_{field.name.upper()}")
            if raw is not None:
                values[field.name] = type(field.default)(raw)
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)
