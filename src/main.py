"""
CLI de rag-with-evals: indexa un corpus, corre un RAG sobre un dataset de
preguntas y reporta las métricas RAGAS-style.

Uso:
    python -m src.main                          # usa el corpus y dataset de ejemplo
    python -m src.main --corpus c.jsonl --dataset d.jsonl --top-k 3
    python -m src.main --html report.html       # además exporta el reporte a HTML

Necesita Ollama corriendo (`ollama serve`): el RAG genera y el LLM evalúa.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from .dataset import DatasetError, load_corpus, load_dataset
from .llm import LLMError, get_client
from .metrics import ALL_METRICS
from .rag import MiniRag
from .report import save_html
from .runner import EvalReport, evaluate_rag

# En Windows la salida estándar puede venir en cp1252 y romper al imprimir.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

console = Console()
EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _score_style(score: float) -> str:
    if score >= 0.75:
        return "green"
    if score >= 0.5:
        return "yellow"
    return "red"


def _print_report(report: EvalReport) -> None:
    table = Table(title="Métricas RAGAS-style por pregunta", title_style="bold cyan", expand=True)
    table.add_column("Pregunta", overflow="fold")
    for m in ALL_METRICS:
        table.add_column(m, justify="right")

    for s in report.samples:
        row = [s.question]
        for m in ALL_METRICS:
            score = s.score(m)
            row.append(f"[{_score_style(score)}]{score:.2f}[/]")
        table.add_row(*row)

    # Fila de promedios destacada.
    avgs = report.averages
    avg_row = ["[bold]PROMEDIO[/bold]"]
    for m in ALL_METRICS:
        avg_row.append(f"[bold {_score_style(avgs[m])}]{avgs[m]:.2f}[/]")
    table.add_section()
    table.add_row(*avg_row)

    console.print(table)
    console.print(
        f"\nScore global: [bold {_score_style(report.overall)}]{report.overall:.2f}[/]  "
        "[dim](promedio de las cuatro métricas)[/dim]"
    )


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evalúa un RAG con métricas RAGAS-style.")
    parser.add_argument("--corpus", default=str(EXAMPLES / "corpus.jsonl"), help="Corpus JSONL (campo text).")
    parser.add_argument("--dataset", default=str(EXAMPLES / "dataset.jsonl"), help="Dataset JSONL (question, ground_truth).")
    parser.add_argument("--top-k", type=int, default=3, help="Pasajes a recuperar por pregunta.")
    parser.add_argument("--html", help="Ruta para exportar el reporte HTML (opcional).")
    args = parser.parse_args(argv)

    try:
        passages = load_corpus(args.corpus)
        samples = load_dataset(args.dataset)
    except DatasetError as exc:
        console.print(f"[red]Error de datos:[/red] {exc}")
        return 1

    client = get_client()  # mismo cliente para RAG y para juez
    rag = MiniRag(client, top_k=args.top_k)

    try:
        with console.status(f"Indexando {len(passages)} pasajes…"):
            rag.index(passages)
    except LLMError as exc:
        console.print(f"[red]Error de Ollama:[/red] {exc}")
        return 1

    console.print(
        f"[green]✓[/green] Corpus: {len(passages)} pasajes · Dataset: {len(samples)} preguntas · "
        f"top_k={args.top_k}\n"
    )

    def on_progress(i: int, total: int, question: str) -> None:
        console.print(f"[dim]({i}/{total})[/dim] evaluando: {question}")

    try:
        report = evaluate_rag(rag, samples, judge=client, on_progress=on_progress)
    except LLMError as exc:
        console.print(f"[red]Error de Ollama:[/red] {exc}")
        return 1

    console.print()
    _print_report(report)

    if args.html:
        path = save_html(report, args.html)
        console.print(f"\n[green]✓[/green] Reporte HTML guardado en [bold]{path}[/bold]")

    return 0


if __name__ == "__main__":
    sys.exit(main())
