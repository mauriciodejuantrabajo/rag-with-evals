"""Tests del RAG mini con cliente falso (sin red)."""

from __future__ import annotations

from src.rag import MiniRag


PASSAGES = [
    "El agua hierve a 100 grados Celsius a nivel del mar.",
    "Python fue creado por Guido van Rossum en 1991.",
    "El corazón humano tiene cuatro cavidades.",
]


def test_retrieve_trae_el_pasaje_relevante(fake_rag_client):
    rag = MiniRag(fake_rag_client, top_k=1)
    rag.index(PASSAGES)
    contexts = rag.retrieve("¿a qué temperatura hierve el agua?")
    assert "agua" in contexts[0].lower()


def test_answer_devuelve_respuesta_y_contextos(fake_rag_client):
    rag = MiniRag(fake_rag_client, top_k=2)
    rag.index(PASSAGES)
    result = rag.answer("¿qué pasa con el agua?")
    assert result.answer == "Respuesta generada del RAG."
    assert len(result.contexts) == 2
    assert result.question == "¿qué pasa con el agua?"


def test_answer_sin_indexar_avisa(fake_rag_client):
    rag = MiniRag(fake_rag_client)
    result = rag.answer("cualquier cosa")
    assert result.contexts == []
    assert "disponible" in result.answer.lower()


def test_respeta_top_k(fake_rag_client):
    rag = MiniRag(fake_rag_client, top_k=2)
    rag.index(PASSAGES)
    assert len(rag.retrieve("agua python corazón")) == 2
