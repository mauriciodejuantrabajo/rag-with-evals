"""Tests del parsing robusto de veredictos del juez."""

from __future__ import annotations

import pytest

from src.judge import _extract_json, to_verdicts


def test_extrae_json_puro():
    assert _extract_json('{"score": 0.8}') == {"score": 0.8}


def test_extrae_json_en_bloque_de_codigo():
    raw = "Acá está mi evaluación:\n```json\n{\"verdicts\": [true, false]}\n```\nListo."
    assert _extract_json(raw) == {"verdicts": [True, False]}


def test_extrae_json_rodeado_de_texto():
    raw = 'El resultado es {"score": 1} según mi análisis.'
    assert _extract_json(raw) == {"score": 1}


def test_extrae_arreglo():
    assert _extract_json("vamos: [true, false, true]") == [True, False, True]


def test_tolera_comentarios_de_linea_y_coma_final():
    # Caso real: llama3.2 anota el JSON con comentarios // y deja coma colgando.
    raw = 'JSON:\n{"verdicts": [\n  false, // no menciona la altitud\n  true,  // repite el contexto\n]}'
    assert _extract_json(raw) == {"verdicts": [False, True]}


def test_json_irrecuperable_lanza():
    with pytest.raises(ValueError):
        _extract_json("no hay ningún json acá")


def test_to_verdicts_normaliza_formatos_mixtos():
    # Booleanos, números y strings en varios idiomas → lista de bool.
    assert to_verdicts([True, 0, "sí", "no", "yes", "1", "false"]) == [
        True, False, True, False, True, True, False,
    ]
