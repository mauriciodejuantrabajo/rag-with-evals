"""
Capa de acceso a Ollama: chat (generación) y embeddings.

Es el único punto que toca la red. El RAG la usa para recuperar (embeddings) y
generar (chat); las métricas la usan como **juez** (el LLM evalúa al LLM). Todo
lo demás es Python puro y se testea con mocks. Mismo backend que el resto del
portfolio (chat-with-pdfs, hybrid-retriever): `ollama serve`.
"""

from __future__ import annotations

import os
from typing import Any, Protocol

import requests


class LLMError(RuntimeError):
    """Error al comunicarse con Ollama."""


class ChatModel(Protocol):
    """Cualquier objeto capaz de generar texto a partir de mensajes."""

    def chat(self, messages: list[dict[str, Any]], temperature: float = ...) -> str:
        ...


class Embedder(Protocol):
    """Cualquier objeto capaz de convertir textos en vectores."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class OllamaClient:
    """Cliente Ollama para chat y embeddings (local o cloud)."""

    def __init__(
        self,
        host: str | None = None,
        model: str | None = None,
        embed_model: str | None = None,
        timeout: int = 180,
    ) -> None:
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL", "minimax-m3:cloud")
        self.embed_model = embed_model or os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        self.timeout = timeout

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.host}{path}"
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
        except requests.exceptions.ConnectionError as exc:
            raise LLMError(
                f"No se pudo conectar a Ollama en {self.host}. "
                "¿Está corriendo `ollama serve`?"
            ) from exc
        except requests.exceptions.HTTPError as exc:
            raise LLMError(f"Ollama respondió con error: {exc}") from exc
        return resp.json()

    def chat(self, messages: list[dict[str, Any]], temperature: float = 0.0) -> str:
        """Envía la conversación y devuelve el texto de la respuesta del asistente.

        Por defecto `temperature=0` porque tanto la generación evaluada como el
        juez deben ser lo más deterministas posible para que las métricas sean
        comparables entre corridas.
        """
        data = self._post(
            "/api/chat",
            {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature},
            },
        )
        try:
            return data["message"]["content"].strip()
        except (KeyError, TypeError) as exc:
            raise LLMError(f"Respuesta inesperada de Ollama: {data}") from exc

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Devuelve un vector de embedding por cada texto de entrada."""
        if not texts:
            return []
        data = self._post("/api/embed", {"model": self.embed_model, "input": texts})
        try:
            embeddings = data["embeddings"]
        except (KeyError, TypeError) as exc:
            raise LLMError(f"Respuesta de embeddings inesperada de Ollama: {data}") from exc
        if len(embeddings) != len(texts):
            raise LLMError(
                f"Ollama devolvió {len(embeddings)} embeddings para {len(texts)} textos."
            )
        return embeddings


def get_client() -> OllamaClient:
    """Devuelve el cliente Ollama configurado por variables de entorno."""
    return OllamaClient()
