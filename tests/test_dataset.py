"""Tests de carga/validación de corpus y dataset."""

from __future__ import annotations

import pytest

from src.dataset import DatasetError, load_corpus, load_dataset


def test_load_corpus_ok(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"id":"1","text":"hola"}\n\n{"id":"2","text":"chau"}\n', encoding="utf-8")
    assert load_corpus(p) == ["hola", "chau"]


def test_load_dataset_ok(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text('{"question":"¿q?","ground_truth":"r"}\n', encoding="utf-8")
    samples = load_dataset(p)
    assert samples[0].question == "¿q?"
    assert samples[0].ground_truth == "r"


def test_dataset_sin_ground_truth_falla(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text('{"question":"¿q?"}\n', encoding="utf-8")
    with pytest.raises(DatasetError):
        load_dataset(p)


def test_corpus_inexistente_falla(tmp_path):
    with pytest.raises(DatasetError, match="No existe"):
        load_corpus(tmp_path / "nope.jsonl")


def test_jsonl_invalido_falla(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text("{esto no es json}\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="JSON inválido"):
        load_corpus(p)
