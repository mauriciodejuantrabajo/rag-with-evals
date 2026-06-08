"""
Utilidades para usar el LLM como **juez** y parsear sus veredictos.

Las métricas RAGAS-style descomponen una pregunta vaga ("¿es fiel la respuesta?")
en juicios binarios concretos que un LLM puede responder de forma confiable
("¿esta afirmación se deduce del contexto? sí/no"). Acá viven los helpers para
pedir esos juicios y leerlos de forma robusta, porque los LLMs no siempre
devuelven JSON perfecto.
"""

from __future__ import annotations

import json
import re

from .llm import ChatModel

# El juez trabaja en frío: queremos veredictos deterministas, no creatividad.
_JUDGE_TEMPERATURE = 0.0


def ask_json(client: ChatModel, system: str, user: str) -> dict | list:
    """Pide al juez una respuesta JSON y la parsea tolerando texto alrededor.

    Los modelos suelen envolver el JSON en explicaciones o bloques ```; extraemos
    el primer objeto o arreglo balanceado en vez de exigir una respuesta limpia.
    """
    raw = client.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=_JUDGE_TEMPERATURE,
    )
    return _extract_json(raw)


def _loads(candidate: str) -> dict | list:
    """json.loads tolerante a manías de LLMs: comentarios // y comas finales.

    Los modelos pequeños suelen anotar el JSON con comentarios estilo JS o dejar
    una coma colgando antes de `]`/`}`. Limpiamos eso antes de parsear en vez de
    fallar, porque en producción no controlás la salida exacta del juez.
    """
    cleaned = re.sub(r"//[^\n\r]*", "", candidate)          # quita comentarios // ...
    cleaned = re.sub(r",(\s*[}\]])", r"\1", cleaned)         # quita comas finales
    return json.loads(cleaned)


def _extract_json(text: str) -> dict | list:
    """Extrae el primer objeto/arreglo JSON de un texto, tolerante a ruido."""
    # Atajo: si ya es JSON (o casi) puro, listo.
    stripped = text.strip()
    try:
        return _loads(stripped)
    except json.JSONDecodeError:
        pass

    # Quita cercas de código ```json ... ``` si las hay.
    fenced = re.search(r"```(?:json)?\s*(.*?)```", stripped, re.DOTALL)
    if fenced:
        try:
            return _loads(fenced.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Último recurso: el primer bloque {...} o [...] balanceado.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = stripped.find(opener)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(stripped)):
            if stripped[i] == opener:
                depth += 1
            elif stripped[i] == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return _loads(stripped[start : i + 1])
                    except json.JSONDecodeError:
                        break
    raise ValueError(f"No se pudo extraer JSON del veredicto del juez: {text!r}")


def to_verdicts(value) -> list[bool]:
    """Normaliza una lista de veredictos heterogénea a una lista de booleanos.

    Acepta True/False, 1/0, "sí"/"no", "yes"/"no", "1"/"0" — porque distintos
    modelos y prompts devuelven el "sí" de formas distintas.
    """
    truthy = {"1", "true", "yes", "si", "sí", "y", "verdadero"}
    verdicts: list[bool] = []
    for item in value:
        if isinstance(item, bool):
            verdicts.append(item)
        elif isinstance(item, (int, float)):
            verdicts.append(item != 0)
        else:
            verdicts.append(str(item).strip().lower() in truthy)
    return verdicts
