"""
Export del reporte de evaluación a un HTML autocontenido.

Un número en la terminal se pierde; un HTML con la tabla de métricas por pregunta
es lo que pegás en un PR o le mostrás a alguien. Sin dependencias de plantillas:
generamos el HTML a mano con estilos embebidos. El color de cada celda va de rojo
(0) a verde (1) para leer la salud del RAG de un vistazo.
"""

from __future__ import annotations

import html
from pathlib import Path

from .metrics import ALL_METRICS
from .runner import EvalReport


def _color(score: float) -> str:
    """Interpola rojo→amarillo→verde según el score en [0,1]."""
    score = max(0.0, min(1.0, score))
    if score < 0.5:
        r, g = 220, int(120 + 200 * (score / 0.5))
    else:
        r, g = int(220 - 180 * ((score - 0.5) / 0.5)), 200
    return f"background:rgb({r},{g},90);color:#10210f;font-weight:600;"


def _cell(score: float) -> str:
    return f'<td style="{_color(score)}">{score:.2f}</td>'


def render_html(report: EvalReport, title: str = "RAG Evaluation Report") -> str:
    """Genera el HTML completo del reporte."""
    avgs = report.averages
    head_cols = "".join(f"<th>{m}</th>" for m in ALL_METRICS)

    summary_cells = "".join(_cell(avgs[m]) for m in ALL_METRICS)
    summary = (
        f'<tr><td><b>PROMEDIO ({len(report.samples)} preguntas)</b></td>'
        f"{summary_cells}</tr>"
    )

    rows = []
    for s in report.samples:
        metric_cells = "".join(_cell(s.score(m)) for m in ALL_METRICS)
        rows.append(
            f"<tr><td class='q'>{html.escape(s.question)}"
            f"<div class='ans'>{html.escape(s.answer)}</div></td>{metric_cells}</tr>"
        )
    body = "\n".join(rows)

    return f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: system-ui, sans-serif; background:#0d1117; color:#e6e8ef;
          margin:0; padding:32px; }}
  h1 {{ font-size:1.6rem; margin:0 0 6px; }}
  .overall {{ color:#9aa3d4; margin-bottom:20px; }}
  .overall b {{ color:#c7d2fe; font-size:1.2rem; }}
  table {{ border-collapse:collapse; width:100%; font-size:.92rem; }}
  th, td {{ border:1px solid #2a2f45; padding:8px 12px; text-align:center; }}
  th {{ background:#161a2e; color:#c7d2fe; }}
  td.q {{ text-align:left; max-width:480px; }}
  td.q .ans {{ color:#8b93b8; font-size:.82rem; margin-top:4px; }}
  tr:first-child td {{ background:#1a1f36 !important; }}
</style></head>
<body>
  <h1>🔬 {html.escape(title)}</h1>
  <div class="overall">Score global: <b>{report.overall:.2f}</b> · métricas RAGAS-style con LLM-judge</div>
  <table>
    <tr><th>Pregunta / respuesta del RAG</th>{head_cols}</tr>
    {summary}
    {body}
  </table>
</body></html>"""


def save_html(report: EvalReport, path: str | Path, title: str = "RAG Evaluation Report") -> Path:
    """Escribe el reporte HTML a disco y devuelve la ruta."""
    path = Path(path)
    path.write_text(render_html(report, title=title), encoding="utf-8")
    return path
