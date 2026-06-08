"""
Un RAG mínimo pero completo: recupera por embeddings y genera con contexto.

No es el foco del proyecto (ese es la *evaluación*), pero necesitamos un RAG real
que producir y medir. Es deliberadamente simple y autocontenido: un corpus en
memoria, recuperación por similitud coseno y generación con el contexto
recuperado. Lo que devuelve —`answer` + `contexts`— es exactamente lo que comen
las métricas.

El cliente LLM se inyecta, así los tests corren sin red.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .llm import ChatModel, Embedder


SYSTEM_PROMPT = (
    "Respondé la pregunta usando ÚNICAMENTE el contexto dado. "
    "Si el contexto no alcanza, decí que no hay información suficiente; no inventes. "
    "Sé conciso y respondé en el mismo idioma de la pregunta."
)


@dataclass
class RagResult:
    """Lo que el RAG produce para una pregunta, y lo que evalúan las métricas."""

    question: str
    answer: str
    contexts: list[str] = field(default_factory=list)


class MiniRag:
    """RAG mínimo: índice de embeddings + generación con contexto recuperado."""

    def __init__(self, client, top_k: int = 3) -> None:
        # `client` cumple ChatModel y Embedder (p. ej. OllamaClient).
        self.client: ChatModel | Embedder = client
        self.top_k = top_k
        self.passages: list[str] = []
        self._matrix: np.ndarray | None = None

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def index(self, passages: list[str]) -> None:
        """Indexa los pasajes del corpus por sus embeddings."""
        self.passages = list(passages)
        if not self.passages:
            self._matrix = None
            return
        embeddings = self.client.embed(self.passages)
        self._matrix = self._normalize(np.asarray(embeddings, dtype=np.float32))

    def retrieve(self, question: str) -> list[str]:
        """Devuelve los `top_k` pasajes más similares a la pregunta."""
        if self._matrix is None or not self.passages:
            return []
        q = self.client.embed([question])[0]
        q_vec = self._normalize(np.asarray([q], dtype=np.float32))[0]
        scores = self._matrix @ q_vec
        k = min(self.top_k, len(self.passages))
        top_idx = np.argsort(-scores)[:k]
        return [self.passages[i] for i in top_idx]

    def answer(self, question: str) -> RagResult:
        """Recupera contexto y genera la respuesta apoyada en él."""
        contexts = self.retrieve(question)
        if not contexts:
            return RagResult(question=question, answer="No hay información disponible.", contexts=[])

        context_block = "\n\n".join(f"- {c}" for c in contexts)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Contexto:\n{context_block}\n\nPregunta: {question}"},
        ]
        text = self.client.chat(messages)
        return RagResult(question=question, answer=text, contexts=contexts)
