"""
Métricas RAGAS-style para evaluar un RAG, implementadas desde cero.

Las cuatro métricas clásicas, cada una mira una parte distinta del pipeline:

  ┌─────────────────┬──────────────────────────────────────────────────────────┐
  │ faithfulness    │ ¿la RESPUESTA se apoya en el CONTEXTO? (anti-alucinación) │
  │ answer_relevancy│ ¿la RESPUESTA realmente contesta la PREGUNTA?            │
  │ context_precision│ ¿el CONTEXTO recuperado es relevante (poco ruido)?      │
  │ context_recall  │ ¿el CONTEXTO cubre lo que dice el GROUND TRUTH?          │
  └─────────────────┴──────────────────────────────────────────────────────────┘

Las dos primeras evalúan la *generación*; las dos últimas, el *retrieval*. Si la
respuesta es mala, mirar cuál métrica cayó te dice **dónde** está el problema —
eso es lo que diferencia evaluar un RAG de solo "probarlo a ojo".

Cada métrica usa el LLM como juez descomponiendo el juicio en preguntas binarias
y promediando: un score continuo en [0, 1]. Todo se testea con un juez falso.
"""

from __future__ import annotations

from dataclasses import dataclass

from .judge import ask_json, to_verdicts
from .llm import ChatModel
from .rag import RagResult


@dataclass(frozen=True)
class MetricResult:
    """Resultado de una métrica: score en [0,1] + un detalle legible."""

    name: str
    score: float
    detail: str


def _mean(values: list[bool]) -> float:
    return sum(1 for v in values if v) / len(values) if values else 0.0


# --- faithfulness: ¿la respuesta se deduce del contexto? ----------------------

_FAITHFULNESS_SYS = (
    "Sos un evaluador de fidelidad. Te doy un CONTEXTO y una RESPUESTA. "
    "Descomponé la respuesta en afirmaciones simples y, para cada una, decidí si "
    "se puede deducir SOLO del contexto (true) o si añade algo que el contexto no "
    "dice (false). Cada afirmación es un veredicto.\n"
    'Devolvé SOLO JSON, sin comentarios: {"verdicts": [true, false]}'
)


def faithfulness(client: ChatModel, result: RagResult) -> MetricResult:
    """Fracción de afirmaciones de la respuesta sustentadas por el contexto."""
    if not result.answer.strip() or not result.contexts:
        return MetricResult("faithfulness", 0.0, "sin respuesta o sin contexto")
    context = "\n".join(result.contexts)
    data = ask_json(
        client,
        _FAITHFULNESS_SYS,
        f"CONTEXTO:\n{context}\n\nRESPUESTA:\n{result.answer}",
    )
    verdicts = to_verdicts(data.get("verdicts", []) if isinstance(data, dict) else data)
    score = _mean(verdicts)
    return MetricResult("faithfulness", score, f"{sum(verdicts)}/{len(verdicts)} afirmaciones sustentadas")


# --- answer_relevancy: ¿la respuesta contesta la pregunta? --------------------

_RELEVANCY_SYS = (
    "Sos un evaluador de pertinencia. Te doy una PREGUNTA y una RESPUESTA. "
    "Tu tarea es calificar SOLO si la respuesta aborda lo que pide la pregunta "
    "(no si es verdadera ni si está completa). Usá esta escala:\n"
    "- 1.0 = contesta directa y completamente lo que se pregunta.\n"
    "- 0.5 = se relaciona pero es parcial, vaga o se va por las ramas.\n"
    "- 0.0 = no tiene relación, o dice que no hay información.\n"
    'Ejemplo: pregunta "¿a qué temperatura hierve el agua?", respuesta "El agua '
    'hierve a 100°C" → score 1.0.\n'
    'Devolvé SOLO JSON, sin comentarios: {"score": 1.0}'
)


def answer_relevancy(client: ChatModel, result: RagResult) -> MetricResult:
    """Qué tan pertinente es la respuesta para la pregunta (juez directo 0..1)."""
    if not result.answer.strip():
        return MetricResult("answer_relevancy", 0.0, "respuesta vacía")
    data = ask_json(
        client,
        _RELEVANCY_SYS,
        f"PREGUNTA:\n{result.question}\n\nRESPUESTA:\n{result.answer}",
    )
    score = float(data.get("score", 0.0)) if isinstance(data, dict) else 0.0
    score = max(0.0, min(1.0, score))
    return MetricResult("answer_relevancy", score, f"pertinencia juzgada {score:.2f}")


# --- context_precision: ¿cada pasaje recuperado es relevante? -----------------

_PRECISION_SYS = (
    "Sos un evaluador de recuperación. Te doy una PREGUNTA y una lista numerada de "
    "PASAJES. Para CADA pasaje decidí si aporta información útil para responder la "
    "pregunta (true) o si es ruido no relacionado (false). Un pasaje cuenta como "
    "útil aunque solo contenga parte de la respuesta.\n"
    'Ejemplo: pregunta "¿a qué temperatura hierve el agua?", pasaje "El agua hierve '
    'a 100°C a nivel del mar" → true.\n'
    'Devolvé SOLO JSON, sin comentarios, un veredicto por pasaje en orden: '
    '{"verdicts": [true, false]}'
)


def context_precision(client: ChatModel, result: RagResult) -> MetricResult:
    """Fracción de pasajes recuperados que son relevantes (poco ruido)."""
    if not result.contexts:
        return MetricResult("context_precision", 0.0, "sin contexto recuperado")
    passages = "\n".join(f"[{i}] {c}" for i, c in enumerate(result.contexts, start=1))
    data = ask_json(
        client,
        _PRECISION_SYS,
        f"PREGUNTA:\n{result.question}\n\nPASAJES:\n{passages}",
    )
    verdicts = to_verdicts(data.get("verdicts", []) if isinstance(data, dict) else data)
    score = _mean(verdicts)
    return MetricResult("context_precision", score, f"{sum(verdicts)}/{len(verdicts)} pasajes relevantes")


# --- context_recall: ¿el contexto cubre el ground truth? ----------------------

_RECALL_SYS = (
    "Sos un evaluador de cobertura. Te doy un CONTEXTO y una RESPUESTA DE "
    "REFERENCIA (la respuesta correcta). Descomponé la referencia en afirmaciones "
    "simples y, para cada una, decidí si el contexto contiene la información para "
    "respaldarla (true) o no (false).\n"
    'Devolvé SOLO JSON, sin comentarios: {"verdicts": [true, false]}'
)


def context_recall(client: ChatModel, result: RagResult, ground_truth: str) -> MetricResult:
    """Fracción del ground truth que el contexto recuperado cubre."""
    if not result.contexts:
        return MetricResult("context_recall", 0.0, "sin contexto recuperado")
    context = "\n".join(result.contexts)
    data = ask_json(
        client,
        _RECALL_SYS,
        f"CONTEXTO:\n{context}\n\nRESPUESTA DE REFERENCIA:\n{ground_truth}",
    )
    verdicts = to_verdicts(data.get("verdicts", []) if isinstance(data, dict) else data)
    score = _mean(verdicts)
    return MetricResult("context_recall", score, f"{sum(verdicts)}/{len(verdicts)} afirmaciones cubiertas")


# Registro de métricas en el orden en que se muestran en el reporte.
ALL_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def evaluate_sample(client: ChatModel, result: RagResult, ground_truth: str) -> list[MetricResult]:
    """Corre las cuatro métricas sobre un resultado del RAG."""
    return [
        faithfulness(client, result),
        answer_relevancy(client, result),
        context_precision(client, result),
        context_recall(client, result, ground_truth),
    ]
