"""
Carga del corpus (pasajes a recuperar) y del dataset de evaluación (Q&A).

El dataset es el corazón de cualquier evaluación: una lista de preguntas con su
**ground truth** (la respuesta de referencia). Sin ground truth no se puede medir
si el RAG acierta. El corpus, en cambio, es lo que el RAG indexa para recuperar.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class DatasetError(RuntimeError):
    """Error al cargar o validar un corpus o dataset."""


@dataclass(frozen=True)
class EvalSample:
    """Una muestra de evaluación: pregunta + respuesta de referencia."""

    question: str
    ground_truth: str


def _read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"No existe el archivo: {path}")
    rows: list[dict] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise DatasetError(f"JSON inválido en la línea {line_no}: {exc}") from exc
    if not rows:
        raise DatasetError(f"El archivo {path} no tiene filas.")
    return rows


def load_corpus(path: str | Path) -> list[str]:
    """Carga los pasajes del corpus (campo `text` de cada fila JSONL)."""
    passages: list[str] = []
    for i, row in enumerate(_read_jsonl(path), start=1):
        text = str(row.get("text", "")).strip()
        if not text:
            raise DatasetError(f"La fila {i} del corpus no tiene 'text'.")
        passages.append(text)
    return passages


def load_dataset(path: str | Path) -> list[EvalSample]:
    """Carga el dataset de evaluación (campos `question` y `ground_truth`)."""
    samples: list[EvalSample] = []
    for i, row in enumerate(_read_jsonl(path), start=1):
        question = str(row.get("question", "")).strip()
        ground_truth = str(row.get("ground_truth", "")).strip()
        if not question or not ground_truth:
            raise DatasetError(f"La fila {i} necesita 'question' y 'ground_truth'.")
        samples.append(EvalSample(question=question, ground_truth=ground_truth))
    return samples
