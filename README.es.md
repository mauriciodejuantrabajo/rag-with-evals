> **Idioma / Language:** [English](README.md) · **Español**

# 🔬 rag-with-evals

**Un RAG que se mide a sí mismo: métricas RAGAS-style (faithfulness, answer relevancy, context precision/recall) con LLM-as-judge.** Implementadas desde cero para entender *qué* mide cada una y *dónde* falla el RAG — no solo para importar una librería.

---

## El problema

Casi todos saben armar un RAG. **Muy pocos saben decir si funciona.** "Lo probé y parece andar bien" no es una respuesta cuando el sistema va a producción: ¿alucina?, ¿recupera basura?, ¿contesta lo que se pregunta? Sin **números** no podés comparar dos versiones del RAG ni detectar una regresión.

El obstáculo es que la calidad de un RAG es difusa. La solución de RAGAS —y de este proyecto— es **descomponerla en cuatro métricas medibles**, cada una apuntando a una parte distinta del pipeline:

| Métrica | Pregunta que responde | Qué evalúa |
|---|---|---|
| **faithfulness** | ¿la respuesta se deduce del contexto? | generación (anti-alucinación) |
| **answer_relevancy** | ¿la respuesta contesta la pregunta? | generación |
| **context_precision** | ¿el contexto recuperado es relevante? | retrieval (ruido) |
| **context_recall** | ¿el contexto cubre el ground truth? | retrieval (cobertura) |

Si una respuesta es mala, **mirar cuál métrica cayó te dice dónde está el problema**: faithfulness baja → el modelo inventa; context_recall baja → el retriever no trajo lo necesario. Eso es evaluar, no impresionar.

## La solución

Las cuatro métricas usan el **LLM como juez**, pero no le preguntan algo vago como "¿esto está bien?". Descomponen el juicio en **preguntas binarias concretas** que un modelo responde de forma confiable y luego promedian:

> faithfulness = (afirmaciones de la respuesta que el contexto sustenta) / (total de afirmaciones)

Cada métrica devuelve un score continuo en `[0, 1]`. El runner las corre sobre un **dataset de preguntas con ground truth**, agrega los promedios y produce un **reporte** (terminal + HTML).

## Demo

```bash
python -m src.main                                  # corpus y dataset de ejemplo
python -m src.main --html report.html               # además exporta HTML
python -m src.main --dataset mi_dataset.jsonl --top-k 5
```

Salida en terminal (tabla por pregunta + promedios, coloreada por score) y, con `--html`, un reporte autocontenido con celdas rojo→verde.

> El dataset de ejemplo incluye a propósito una pregunta **sin respuesta en el corpus** (la Mona Lisa): vas a ver cómo `context_precision` y `answer_relevancy` se desploman para esa fila — las métricas **detectan** que el RAG no tenía la información. Ese contraste es el punto.

Necesita Ollama corriendo (`ollama serve`): el RAG genera y el LLM evalúa.

## Arquitectura

| Módulo | Rol |
|--------|-----|
| [src/rag.py](src/rag.py) | **MiniRag**: RAG autocontenido (embeddings + coseno + generación con contexto). |
| [src/metrics.py](src/metrics.py) | Las **cuatro métricas RAGAS-style** con LLM-judge. El corazón del proyecto. |
| [src/judge.py](src/judge.py) | LLM-as-judge: pide veredictos y **parsea JSON tolerando manías de modelos chicos**. |
| [src/runner.py](src/runner.py) | Corre el RAG sobre el dataset y **agrega los promedios** por métrica. |
| [src/report.py](src/report.py) | Export del reporte a **HTML** con celdas coloreadas por score. |
| [src/dataset.py](src/dataset.py) | Carga de corpus y dataset Q&A (con ground truth) en JSONL. |
| [src/llm.py](src/llm.py) | Único punto que toca la red: chat y embeddings vía Ollama. |
| [src/main.py](src/main.py) | CLI con reporte Rich y export HTML. |

### Un detalle que importa: parsear al juez de verdad

Los modelos chicos (como `llama3.2`) no devuelven JSON perfecto: lo envuelven en explicaciones, lo meten en bloques ` ```json `, le agregan **comentarios `//`** estilo JavaScript o dejan **comas colgando**. [src/judge.py](src/judge.py) limpia y extrae el JSON de forma robusta en vez de fallar — porque en producción no controlás la salida exacta del evaluador. Esto está cubierto por tests con casos reales.

## Instalación

```bash
python -m venv .venv && .venv\Scripts\activate   # Windows
pip install -r requirements.txt
cp .env.example .env
```

Con [Ollama](https://ollama.com) instalado:

```bash
ollama pull minimax-m3:cloud  # chat: genera y evalúa (juez confiable)
ollama pull nomic-embed-text  # embeddings: recuperación
ollama serve
```

El juez por defecto es **`minimax-m3:cloud`**: un modelo grande es un evaluador mucho más fiable que uno chico. Para correr 100% local podés cambiar `OLLAMA_MODEL=llama3.2` en `.env` (los scores serán más conservadores y ruidosos, pero la arquitectura no cambia).

## Tests

```bash
pytest -q
```

27 tests, **todos con mocks: sin red, deterministas**. Un `ScriptedJudge` controla qué veredicto da el juez en cada métrica, así se prueba la lógica de scoring sin depender del LLM. Cubren las cuatro métricas (promedios, cortocircuitos, clamping), el parsing del juez (bloques de código, comentarios `//`, comas finales, texto alrededor), el RAG mini, el runner (agregación, callback de progreso) y la carga de datos.

## La calidad del juez importa

La evaluación con LLM-as-judge es tan buena como el juez. Con el modelo por defecto (`minimax-m3:cloud`) las métricas son consistentes: las preguntas cubiertas por el corpus dan `faithfulness` y `answer_relevancy` cercanos a 1, y la pregunta sin respuesta en el corpus (Mona Lisa) cae a 0 en relevancy y precision — el sistema **no inventa y la métrica lo detecta**.

Un caso real del propio demo: `context_precision` ronda `0.33` porque el RAG recupera `top_k=3` pasajes y solo uno suele ser relevante (1/3). No es un bug: es la métrica **avisando que conviene bajar el `top_k`**. Eso es exactamente para lo que sirve evaluar.

Para correr 100% local con un modelo chico (`llama3.2`), los scores absolutos son más conservadores y ruidosos, pero el comportamiento relativo se mantiene. Solo cambia `OLLAMA_MODEL`; la arquitectura es idéntica.

## Stack

Python · NumPy · LLM-as-judge (Ollama) · métricas RAGAS-style (propias) · Rich · export HTML · pytest

---

📄 [MIT License](LICENSE) · Mauricio De Juan
