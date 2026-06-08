"""Dobles de prueba: un cliente Ollama falso para RAG y juez, sin red."""

from __future__ import annotations

import json

import pytest


class ScriptedJudge:
    """Juez falso: devuelve respuestas JSON predefinidas en orden de llamada.

    Cada llamada a `chat` consume la siguiente respuesta de la cola. Permite
    controlar exactamente qué veredicto da el juez en cada métrica, sin red.
    """

    def __init__(self, responses: list) -> None:
        # Cada respuesta puede ser un dict/list (se serializa a JSON) o un str crudo.
        self._queue = [r if isinstance(r, str) else json.dumps(r) for r in responses]
        self.calls: list[list[dict]] = []

    def chat(self, messages, temperature: float = 0.0) -> str:
        self.calls.append(messages)
        if not self._queue:
            return "{}"
        return self._queue.pop(0)


class KeywordEmbedder:
    """Embedder determinista por palabras clave, para el RAG sin red."""

    KEYWORDS = ("agua", "python", "corazón", "luz", "francesa")

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for t in texts:
            low = t.lower()
            vec = [1.0 if kw in low else 0.0 for kw in self.KEYWORDS]
            if not any(vec):
                vec = [0.01] * len(self.KEYWORDS)
            vectors.append(vec)
        return vectors


class FakeRagClient(KeywordEmbedder):
    """Cliente que embebe por keywords y responde un chat fijo (para el RAG)."""

    def chat(self, messages, temperature: float = 0.0) -> str:
        return "Respuesta generada del RAG."


@pytest.fixture
def keyword_embedder() -> KeywordEmbedder:
    return KeywordEmbedder()


@pytest.fixture
def fake_rag_client() -> FakeRagClient:
    return FakeRagClient()
