"""Tests del runner y la agregación de métricas, todo con dobles (sin red)."""

from __future__ import annotations

from src.dataset import EvalSample
from src.report import render_html
from src.rag import MiniRag
from src.runner import evaluate_rag
from tests.conftest import ScriptedJudge


PASSAGES = [
    "El agua hierve a 100 grados Celsius a nivel del mar.",
    "Python fue creado por Guido van Rossum en 1991.",
]


def _perfect_judge(n_samples: int) -> ScriptedJudge:
    # Cuatro métricas por muestra, todas perfectas.
    responses = []
    for _ in range(n_samples):
        responses += [
            {"verdicts": [True]},   # faithfulness
            {"score": 1.0},         # answer_relevancy
            {"verdicts": [True]},   # context_precision
            {"verdicts": [True]},   # context_recall
        ]
    return ScriptedJudge(responses)


def test_evaluate_rag_agrega_promedios(fake_rag_client):
    rag = MiniRag(fake_rag_client, top_k=1)
    rag.index(PASSAGES)
    samples = [EvalSample("¿agua?", "hierve a 100°C")]
    report = evaluate_rag(rag, samples, judge=_perfect_judge(1))

    assert len(report.samples) == 1
    avgs = report.averages
    assert avgs["faithfulness"] == 1.0
    assert report.overall == 1.0


def test_progress_callback_se_invoca(fake_rag_client):
    rag = MiniRag(fake_rag_client, top_k=1)
    rag.index(PASSAGES)
    samples = [EvalSample("¿agua?", "ref"), EvalSample("¿python?", "ref")]
    seen = []
    evaluate_rag(rag, samples, judge=_perfect_judge(2), on_progress=lambda i, t, q: seen.append((i, t)))
    assert seen == [(1, 2), (2, 2)]


def test_report_html_incluye_promedio_y_preguntas(fake_rag_client):
    rag = MiniRag(fake_rag_client, top_k=1)
    rag.index(PASSAGES)
    samples = [EvalSample("¿a qué temperatura hierve el agua?", "100°C")]
    report = evaluate_rag(rag, samples, judge=_perfect_judge(1))

    htmldoc = render_html(report)
    assert "PROMEDIO" in htmldoc
    assert "hierve el agua" in htmldoc
    assert "faithfulness" in htmldoc


def test_reporte_vacio_no_rompe():
    from src.runner import EvalReport

    report = EvalReport()
    assert report.overall == 0.0
    assert all(v == 0.0 for v in report.averages.values())
