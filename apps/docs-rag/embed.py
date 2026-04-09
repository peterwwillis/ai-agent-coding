"""Embedding backends for docs-rag."""

import concurrent.futures
import json
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple


class EmbeddingBackend(ABC):
    """Abstract base class for embedding backends."""

    @abstractmethod
    def embed(self, text: str) -> List[float]:
        """Return an embedding vector for a single text."""
        pass

    @abstractmethod
    def embed_batch(self, texts: List[str], workers: int = 4) -> List[Optional[List[float]]]:
        """Return embedding vectors for multiple texts in parallel."""
        pass


def _http_post(url: str, payload: dict, timeout: int = 120) -> dict:
    """POST JSON payload to an API endpoint and return the parsed response."""
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.URLError as exc:
        raise RuntimeError(f"HTTP request to {url} failed: {exc}") from exc


class APIEmbeddingBackend(EmbeddingBackend):
    """Use OpenAI-compatible API for embeddings (e.g., Ollama, LM Studio)."""

    def __init__(self, url: str, model: str):
        self.url = url.rstrip("/")
        self.model = model

    def embed(self, text: str) -> List[float]:
        url = f"{self.url}/embeddings"
        resp = _http_post(url, {"model": self.model, "input": text})
        data = resp.get("data", [])
        if not data:
            raise RuntimeError(f"API returned no embedding for model '{self.model}'")
        return data[0].get("embedding", [])

    def embed_batch(self, texts: List[str], workers: int = 4) -> List[Optional[List[float]]]:
        results: List[Optional[List[float]]] = [None] * len(texts)

        def embed_one(idx: int, text: str) -> Tuple[int, Optional[List[float]]]:
            try:
                return (idx, self.embed(text))
            except Exception:
                return (idx, None)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(embed_one, i, t): i for i, t in enumerate(texts)}
            for future in concurrent.futures.as_completed(futures):
                idx, emb = future.result()
                results[idx] = emb
        return results


class LocalEmbeddingBackend(EmbeddingBackend):
    """Use sentence-transformers for CPU-only local embeddings."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise RuntimeError(
                    "sentence-transformers not installed. "
                    "Install with: pip install sentence-transformers"
                )
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, text: str) -> List[float]:
        return self.model.encode(text, normalize_embeddings=True).tolist()

    def embed_batch(self, texts: List[str], workers: int = 4) -> List[Optional[List[float]]]:
        embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return embeddings.tolist()


class FastEmbedBackend(EmbeddingBackend):
    """Use FastEmbed for fast lightweight embeddings (CPU-first, GPU optional)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError:
                raise RuntimeError(
                    "fastembed not installed. "
                    "Install with: pip install fastembed (or fastembed-gpu for GPU)"
                )
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed(self, text: str) -> List[float]:
        return list(self.model.embed([text]))[0].tolist()

    def embed_batch(self, texts: List[str], workers: int = 4) -> List[Optional[List[float]]]:
        return [x.tolist() for x in self.model.embed(texts)]


class TFIDFEmbeddingBackend(EmbeddingBackend):
    """Use TF-IDF for lightweight keyword-based embeddings (no ML dependencies)."""

    def __init__(self, model_name: str = "tfidf"):
        self.model_name = model_name
        self._vectorizer = None
        self._documents: List[str] = []

    @property
    def vectorizer(self):
        if self._vectorizer is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                max_features=384,
                norm="l2",
            )
        return self._vectorizer

    def fit(self, texts: List[str]) -> None:
        """Fit the vectorizer on a corpus of texts."""
        self._documents = texts
        self.vectorizer.fit(texts)

    def embed(self, text: str) -> List[float]:
        if self._vectorizer is None:
            raise RuntimeError("TF-IDF backend not fitted. Call fit() first.")
        vec = self._vectorizer.transform([text])
        return vec.toarray()[0].tolist()

    def embed_batch(self, texts: List[str], workers: int = 4) -> List[Optional[List[float]]]:
        if self._vectorizer is None:
            raise RuntimeError("TF-IDF backend not fitted. Call fit() first.")
        vecs = self._vectorizer.transform(texts)
        return vecs.toarray().tolist()


def get_embedding_backend(
    backend: str,
    model: str,
    llm_url: str,
) -> EmbeddingBackend:
    """Factory function to create the appropriate embedding backend."""
    if backend == "local":
        return LocalEmbeddingBackend(model)
    elif backend == "fastembed":
        return FastEmbedBackend(model)
    elif backend == "tfidf":
        return TFIDFEmbeddingBackend(model)
    else:
        return APIEmbeddingBackend(llm_url, model)