"""Tests de las cuatro métricas RAGAS-style con un juez predefinido (sin red)."""

from __future__ import annotations

from src.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    evaluate_sample,
    faithfulness,
)
from src.rag import RagResult
from tests.conftest import ScriptedJudge


def _result(answer="Una respuesta.", contexts=None) -> RagResult:
    return RagResult(question="¿pregunta?", answer=answer, contexts=contexts or ["ctx 1", "ctx 2"])


def test_faithfulness_promedia_veredictos():
    # 3 afirmaciones, 2 sustentadas → 2/3.
    judge = ScriptedJudge([{"verdicts": [True, True, False]}])
    m = faithfulness(judge, _result())
    assert abs(m.score - 2 / 3) < 1e-9
    assert m.name == "faithfulness"


def test_faithfulness_sin_contexto_es_cero_y_no_llama_al_juez():
    judge = ScriptedJudge([])
    m = faithfulness(judge, RagResult(question="q", answer="algo", contexts=[]))
    assert m.score == 0.0
    assert judge.calls == []  # cortocircuito: no se molesta al juez


def test_answer_relevancy_clampea_score():
    judge = ScriptedJudge([{"score": 1.4}])  # el juez se pasa de 1
    m = answer_relevancy(judge, _result())
    assert m.score == 1.0


def test_answer_relevancy_respuesta_vacia_es_cero():
    judge = ScriptedJudge([])
    m = answer_relevancy(judge, _result(answer="   "))
    assert m.score == 0.0
    assert judge.calls == []


def test_context_precision_fraccion_relevante():
    # 2 pasajes, 1 relevante → 0.5.
    judge = ScriptedJudge([{"verdicts": [True, False]}])
    m = context_precision(judge, _result())
    assert m.score == 0.5


def test_context_recall_cobertura_del_ground_truth():
    judge = ScriptedJudge([{"verdicts": [True, True]}])
    m = context_recall(judge, _result(), ground_truth="referencia")
    assert m.score == 1.0


def test_evaluate_sample_corre_las_cuatro_en_orden():
    judge = ScriptedJudge([
        {"verdicts": [True]},        # faithfulness
        {"score": 0.9},              # answer_relevancy
        {"verdicts": [True, True]},  # context_precision
        {"verdicts": [False]},       # context_recall
    ])
    metrics = evaluate_sample(judge, _result(), ground_truth="ref")
    assert [m.name for m in metrics] == [
        "faithfulness", "answer_relevancy", "context_precision", "context_recall",
    ]
    assert metrics[3].score == 0.0  # context_recall: 0/1
