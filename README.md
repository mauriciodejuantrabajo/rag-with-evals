> **Idioma / Language:** **English** · [Español](README.es.md)

# 🔬 rag-with-evals

**A RAG that measures itself: RAGAS-style metrics (faithfulness, answer relevancy, context precision/recall) with LLM-as-judge.** Implemented from scratch to understand *what* each one measures and *where* the RAG fails — not just to import a library.

---

## The problem

Almost everyone can build a RAG. **Very few can tell whether it works.** "I tried it and it seems fine" isn't an answer when the system goes to production: does it hallucinate? does it retrieve garbage? does it answer what was asked? Without **numbers** you can't compare two versions of the RAG or catch a regression.

The obstacle is that RAG quality is fuzzy. The RAGAS approach —and this project's— is to **break it into four measurable metrics**, each pointing at a different part of the pipeline:

| Metric | Question it answers | What it evaluates |
|---|---|---|
| **faithfulness** | does the answer follow from the context? | generation (anti-hallucination) |
| **answer_relevancy** | does the answer address the question? | generation |
| **context_precision** | is the retrieved context relevant? | retrieval (noise) |
| **context_recall** | does the context cover the ground truth? | retrieval (coverage) |

If an answer is bad, **looking at which metric dropped tells you where the problem is**: faithfulness low → the model is making things up; context_recall low → the retriever didn't bring what was needed. That's evaluating, not impressing.

## The solution

The four metrics use the **LLM as a judge**, but they don't ask it something vague like "is this good?". They break the judgment into **concrete binary questions** that a model answers reliably, then average:

> faithfulness = (answer claims the context supports) / (total claims)

Each metric returns a continuous score in `[0, 1]`. The runner runs them over a **dataset of questions with ground truth**, aggregates the averages and produces a **report** (terminal + HTML).

## Demo

```bash
python -m src.main                                  # example corpus and dataset
python -m src.main --html report.html               # also exports HTML
python -m src.main --dataset my_dataset.jsonl --top-k 5
```

Terminal output (per-question table + averages, colored by score) and, with `--html`, a self-contained report with red→green cells.

> The example dataset deliberately includes a question **with no answer in the corpus** (the Mona Lisa): you'll see `context_precision` and `answer_relevancy` collapse for that row — the metrics **detect** that the RAG didn't have the information. That contrast is the point.

Needs Ollama running (`ollama serve`): the RAG generates and the LLM evaluates.

## Architecture

| Module | Role |
|--------|-----|
| [src/rag.py](src/rag.py) | **MiniRag**: self-contained RAG (embeddings + cosine + generation with context). |
| [src/metrics.py](src/metrics.py) | The **four RAGAS-style metrics** with LLM-judge. The heart of the project. |
| [src/judge.py](src/judge.py) | LLM-as-judge: requests verdicts and **parses JSON tolerating small-model quirks**. |
| [src/runner.py](src/runner.py) | Runs the RAG over the dataset and **aggregates the averages** per metric. |
| [src/report.py](src/report.py) | Exports the report to **HTML** with cells colored by score. |
| [src/dataset.py](src/dataset.py) | Loads the corpus and Q&A dataset (with ground truth) in JSONL. |
| [src/llm.py](src/llm.py) | The single point that touches the network: chat and embeddings via Ollama. |
| [src/main.py](src/main.py) | CLI with a Rich report and HTML export. |

### A detail that matters: actually parsing the judge

Small models (like `llama3.2`) don't return perfect JSON: they wrap it in explanations, put it inside ` ```json ` blocks, add **JavaScript-style `//` comments** or leave **trailing commas**. [src/judge.py](src/judge.py) cleans and extracts the JSON robustly instead of failing — because in production you don't control the evaluator's exact output. This is covered by tests with real cases.

## Installation

```bash
python -m venv .venv && .venv\Scripts\activate   # Windows
pip install -r requirements.txt
cp .env.example .env
```

With [Ollama](https://ollama.com) installed:

```bash
ollama pull minimax-m3:cloud  # chat: generates and evaluates (reliable judge)
ollama pull nomic-embed-text  # embeddings: retrieval
ollama serve
```

The default judge is **`minimax-m3:cloud`**: a large model is a far more reliable evaluator than a small one. To run fully local you can set `OLLAMA_MODEL=llama3.2` in `.env` (scores will be more conservative and noisy, but the architecture doesn't change).

## Tests

```bash
pytest -q
```

27 tests, **all with mocks: no network, deterministic**. A `ScriptedJudge` controls what verdict the judge gives for each metric, so the scoring logic is tested without depending on the LLM. They cover the four metrics (averages, short-circuits, clamping), the judge parsing (code blocks, `//` comments, trailing commas, surrounding text), the mini RAG, the runner (aggregation, progress callback) and data loading.

## The judge's quality matters

LLM-as-judge evaluation is only as good as the judge. With the default model (`minimax-m3:cloud`) the metrics are consistent: questions covered by the corpus give `faithfulness` and `answer_relevancy` near 1, and the question with no answer in the corpus (Mona Lisa) drops to 0 in relevancy and precision — the system **doesn't make things up and the metric detects it**.

A real case from the demo itself: `context_precision` hovers around `0.33` because the RAG retrieves `top_k=3` passages and usually only one is relevant (1/3). It's not a bug: it's the metric **telling you to lower `top_k`**. That's exactly what evaluation is for.

To run fully local with a small model (`llama3.2`), absolute scores are more conservative and noisy, but the relative behavior holds. Only `OLLAMA_MODEL` changes; the architecture is identical.

## Stack

Python · NumPy · LLM-as-judge (Ollama) · RAGAS-style metrics (own) · Rich · HTML export · pytest

---

📄 [MIT License](LICENSE) · Mauricio De Juan
