"""Tests for embedding backends."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from embed import (
    APIEmbeddingBackend,
    LocalEmbeddingBackend,
    TFIDFEmbeddingBackend,
    get_embedding_backend,
    _http_post,
)


class TestAPIEmbeddingBackend:
    def test_embed_returns_vector(self):
        mock_response = {"data": [{"embedding": [0.1, 0.2, 0.3]}]}
        
        with patch("embed._http_post", return_value=mock_response):
            backend = APIEmbeddingBackend("http://localhost:11434", "nomic-embed-text")
            result = backend.embed("hello world")
            
        assert result == [0.1, 0.2, 0.3]

    def test_embed_batch(self):
        call_count = [0]
        def mock_post(url, payload):
            call_count[0] += 1
            return {"data": [{"embedding": [float(call_count[0] * 0.1), float(call_count[0] * 0.2)]}]}
        
        with patch("embed._http_post", side_effect=mock_post):
            backend = APIEmbeddingBackend("http://localhost:11434", "model")
            result = backend.embed_batch(["a", "b"], workers=2)
            
        assert result[0] == [0.1, 0.2]
        assert result[1] == [0.2, 0.4]


class TestLocalEmbeddingBackend:
    def test_init(self):
        backend = LocalEmbeddingBackend("all-MiniLM-L6-v2")
        assert backend.model_name == "all-MiniLM-L6-v2"
        assert backend._model is None


class TestTFIDFEmbeddingBackend:
    def test_init(self):
        backend = TFIDFEmbeddingBackend("tfidf")
        assert backend.model_name == "tfidf"
        assert backend._vectorizer is None

    def test_fit_then_embed(self):
        backend = TFIDFEmbeddingBackend()
        texts = ["hello world", "foo bar", "test document"]
        backend.fit(texts)
        
        result = backend.embed("hello")
        assert isinstance(result, list)
        assert len(result) > 0
        assert all(isinstance(x, float) for x in result)

    def test_embed_batch(self):
        backend = TFIDFEmbeddingBackend()
        texts = ["hello world", "foo bar", "test document"]
        backend.fit(texts)
        
        result = backend.embed_batch(["hello", "foo"])
        assert isinstance(result, list)
        assert len(result) == 2

    def test_embed_without_fit_raises(self):
        backend = TFIDFEmbeddingBackend()
        with pytest.raises(RuntimeError, match="not fitted"):
            backend.embed("test")


class TestGetEmbeddingBackend:
    def test_returns_api_for_api_backend(self):
        backend = get_embedding_backend("api", "model", "http://localhost:11434")
        assert isinstance(backend, APIEmbeddingBackend)

    def test_returns_local_for_local_backend(self):
        backend = get_embedding_backend("local", "all-MiniLM-L6-v2", "http://localhost:11434")
        assert isinstance(backend, LocalEmbeddingBackend)

    def test_returns_tfidf_for_tfidf_backend(self):
        backend = get_embedding_backend("tfidf", "tfidf", "http://localhost:11434")
        assert isinstance(backend, TFIDFEmbeddingBackend)

    def test_defaults_to_api(self):
        backend = get_embedding_backend("unknown", "model", "http://localhost:11434")
        assert isinstance(backend, APIEmbeddingBackend)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
