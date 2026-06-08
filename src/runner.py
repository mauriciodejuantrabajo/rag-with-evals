"""
Runner de evaluación: corre el RAG sobre el dataset y agrega las métricas.

Es el pegamento entre las piezas: para cada pregunta del dataset le pide al RAG
una respuesta con contexto, la pasa por las cuatro métricas y junta todo en un
reporte con el promedio por métrica. Ese promedio es el número que mirás para
saber si un cambio en el RAG (otro retriever, otro prompt, otro top-k) lo
mejoró o lo empeoró — evaluación, no impresión.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .dataset import EvalSample
from .llm import ChatModel
from .metrics import ALL_METRICS, MetricResult, evaluate_sample
from .rag import MiniRag, RagResult


@dataclass
class SampleReport:
    """Resultado de una muestra: lo que produjo el RAG + sus métricas."""

    question: str
    ground_truth: str
    answer: str
    contexts: list[str]
    metrics: list[MetricResult]

    def score(self, name: str) -> float:
        for m in self.metrics:
            if m.name == name:
                return m.score
        return 0.0


@dataclass
class EvalReport:
    """Reporte completo: una entrada por muestra + promedios por métrica."""

    samples: list[SampleReport] = field(default_factory=list)

    @property
    def averages(self) -> dict[str, float]:
        """Promedio de cada métrica sobre todas las muestras."""
        if not self.samples:
            return {name: 0.0 for name in ALL_METRICS}
        return {
            name: sum(s.score(name) for s in self.samples) / len(self.samples)
            for name in ALL_METRICS
        }

    @property
    def overall(self) -> float:
        """Promedio de los promedios: un único número resumen del RAG."""
        avgs = self.averages
        return sum(avgs.values()) / len(avgs) if avgs else 0.0


def evaluate_rag(
    rag: MiniRag,
    samples: list[EvalSample],
    judge: ChatModel,
    on_progress=None,
) -> EvalReport:
    """Evalúa el RAG sobre todas las muestras del dataset.

    `judge` es el LLM que actúa de evaluador (puede ser el mismo cliente del RAG).
    `on_progress(i, total, question)` es un callback opcional para la barra de
    progreso del CLI.
    """
    report = EvalReport()
    total = len(samples)
    for i, sample in enumerate(samples, start=1):
        if on_progress is not None:
            on_progress(i, total, sample.question)
        result: RagResult = rag.answer(sample.question)
        metrics = evaluate_sample(judge, result, sample.ground_truth)
        report.samples.append(
            SampleReport(
                question=sample.question,
                ground_truth=sample.ground_truth,
                answer=result.answer,
                contexts=result.contexts,
                metrics=metrics,
            )
        )
    return report
