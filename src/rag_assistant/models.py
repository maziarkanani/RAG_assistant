"""Embedding and reranking models."""

from typing import Protocol

import numpy as np

TASK = "Given a question or claim about research, retrieve passages from papers that address it"


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


def _normalise(vectors) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def _device_and_dtype(dtype: str):
    import torch

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    if dtype == "auto":
        return device, (torch.float32 if device == "cpu" else "auto")
    return device, getattr(torch, dtype)


class LocalEmbedder:
    def __init__(self, model: str, dtype: str = "auto", batch_size: int = 8):
        from sentence_transformers import SentenceTransformer

        device, torch_dtype = _device_and_dtype(dtype)
        self.name = model
        self.batch_size = batch_size
        self.model = SentenceTransformer(model, device=device, model_kwargs={"dtype": torch_dtype})
        self.model.max_seq_length = min(self.model.max_seq_length or 2048, 2048)
        # Models that come with a query prompt expect an instruction in front of queries.
        instructed = "Instruct:" in (self.model.prompts or {}).get("query", "")
        self.query_prefix = f"Instruct: {TASK}\nQuery:" if instructed else ""

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return _normalise(
            self.model.encode(texts, batch_size=self.batch_size, show_progress_bar=len(texts) > 200)
        )

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self.model.encode([self.query_prefix + text])[0])


class OpenAIEmbedder:
    def __init__(self, model: str):
        from openai import OpenAI

        self.name = f"openai:{model}"
        self.model = model
        self.client = OpenAI()

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), 128):
            reply = self.client.embeddings.create(
                model=self.model, input=texts[start : start + 128]
            )
            vectors += [item.embedding for item in reply.data]
        return _normalise(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_passages([text])[0]


class QwenReranker:
    """Qwen3-Reranker: a language model asked whether a passage fits the query.

    The score is the probability of "yes" against "no" as the next token.
    """

    PREFIX = (
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
        'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
        "<|im_end|>\n<|im_start|>user\n"
    )
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, model: str, dtype: str = "auto", batch_size: int = 8, max_tokens=1024):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device, torch_dtype = _device_and_dtype(dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch_dtype)
        self.model.to(self.device).eval()
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.yes = self.tokenizer.convert_tokens_to_ids("yes")
        self.no = self.tokenizer.convert_tokens_to_ids("no")

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def score(self, query: str, passages: list[str]) -> list[float]:
        import torch

        head = self._encode(f"{self.PREFIX}<Instruct>: {TASK}\n<Query>: {query}\n<Document>: ")
        tail = self._encode(self.SUFFIX)
        inputs = [head + self._encode(p)[: self.max_tokens] + tail for p in passages]
        scores = [0.0] * len(inputs)
        by_length = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))
        for start in range(0, len(by_length), self.batch_size):
            ids = by_length[start : start + self.batch_size]
            batch = self.tokenizer.pad(
                {"input_ids": [inputs[i] for i in ids]}, return_tensors="pt"
            ).to(self.device)
            with torch.inference_mode():
                logits = self.model(**batch, logits_to_keep=1).logits[:, -1].float()
            probabilities = torch.softmax(logits[:, [self.no, self.yes]], dim=-1)[:, 1]
            for i, probability in zip(ids, probabilities.tolist(), strict=True):
                scores[i] = probability
        return scores


class CrossEncoderReranker:
    """Any other sentence-transformers cross-encoder, e.g. BAAI/bge-reranker-v2-m3."""

    def __init__(self, model: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, p) for p in passages])]


def make_embedder(name: str, dtype: str = "auto") -> Embedder:
    if name.startswith("openai:"):
        return OpenAIEmbedder(name.removeprefix("openai:"))
    return LocalEmbedder(name, dtype)


def make_reranker(name: str, dtype: str = "auto") -> Reranker | None:
    if not name:
        return None
    if "qwen3" in name.lower():
        return QwenReranker(name, dtype)
    return CrossEncoderReranker(name)
