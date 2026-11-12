# CXRAG — Multi-Agent Multimodal RAG for Chest X-ray Reporting

CXRAG takes a **chest X-ray image** and/or **radiology findings text** and returns a **structured impression** (JSON), grounded in similar past cases and a radiology ontology. Four specialised agents handle visual retrieval, text retrieval, medical-knowledge grounding and summarisation.

> ⚠️ **Research / academic project — not for clinical use.** Outputs have not been validated by radiologists.

**Team:** B.Tech final-year project (team of four). I led the project, designed the architecture and built most of the pipeline.

---

## Architecture

```mermaid
flowchart LR
    IN[/"Chest X-ray image<br/>and/or findings text"/] --> V{Input validation<br/>chest X-ray + medical-text checks}
    V --> A1["Agent 1 · Visual<br/>BiomedCLIP + FAISS"]
    V --> A2["Agent 2 · Text<br/>CXR-BERT + FAISS<br/>+ cross-encoder rerank"]
    V --> A3["Agent 3 · Knowledge<br/>scispaCy NER → RadLex"]
    A1 --> A4["Agent 4 · Summarise<br/>LangChain + Groq Llama 3.1 8B"]
    A2 --> A4
    A3 --> A4
    A4 --> F{"Label detection +<br/>NLI faithfulness check"}
    F --> OUT[/"Structured impression (JSON)"/]
```

The visual and text agents (1 and 2) run **in parallel** (`asyncio.gather`); runs are tracked in **MLflow**.

| Agent | Role | Models / tools |
|---|---|---|
| 1 · Visual | Retrieves the most similar past X-rays | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`, FAISS (top-10) |
| 2 · Text | Retrieves and reranks similar reports | `microsoft/BiomedVLP-CXR-BERT-specialized`, FAISS (top-20 → reranked to top-5 with `cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| 3 · Knowledge | Extracts medical entities and maps them to RadLex terms | scispaCy `en_core_sci_sm`, MiniLM embeddings, FAISS (top-3) |
| 4 · Summarise | Writes the structured impression from retrieved evidence | LangChain + Groq `llama-3.1-8b-instant` (fallback `llama-3.3-70b-versatile`), Pydantic schema, temperature 0 + fixed seed for reproducibility |

**Guardrails**
- Rejects non-chest images and non-medical text (with a re-entry prompt in the CLI).
- Negation-aware CheXpert-style label detection with confidence thresholds.
- NLI faithfulness check (`cross-encoder/nli-MiniLM2-L6-H768`) on generated output; non-medical output is suppressed.

---

## Results

Evaluated on a **held-out test split** of the Indiana University chest X-ray dataset (80/20 split, zero overlap with the retrieval index). Source: [`evaluation/results/summary.json`](evaluation/results/summary.json).

| Metric | Score |
|---|---|
| BERTScore F1 | **0.775** (P 0.753 / R 0.800) |
| ClinicalBERT similarity | **0.894** |
| Faithfulness (NLI) | **0.806** |
| ROUGE-1 / ROUGE-L | 0.122 / 0.098 |
| Mean time per case | 22.0 s |
| Cases | 200 attempted · **165 evaluated** · 35 not completed (errors or rejected by validators) |

Low ROUGE with high semantic scores is expected: the model paraphrases rather than copying report wording.

---

## Setup

```bash
git clone https://github.com/Deepakk200/radiology_rag.git
cd radiology_rag
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Install the scispaCy model `en_core_sci_sm` (see the [scispaCy install docs](https://allenai.github.io/scispacy/)), then create a `.env` file:

```
GROQ_API_KEY=your_key_here
```

**Data** — download the Indiana University chest X-ray dataset (Kaggle) and place `indiana_reports.csv`, `indiana_projections.csv` and the images in `data/`.

```bash
python scripts/prepare_indiana_data.py     # 80/20 index / test split
python scripts/prepare_radlex.py           # RadLex terms
python agent1_visual/build_index.py        # image index
python agent2_text/build_index.py          # report index
python agent3_knowledge/build_radlex_index.py
python scripts/verify_setup.py             # check everything is in place
```

## Usage

**Command line**
```bash
python main.py --image data/images/1000_IM-0003-1001.png
python main.py --report "Bilateral infiltrates in lower lobes."
python main.py --image data/images/scan.png --report "Cardiomegaly noted."
```

**Web app / REST API** (Flask, port 5000)
```bash
python app.py
```
- `POST /analyze` — form fields: `image` (file) and/or `report` (text) → structured impression
- `POST /chat` — follow-up questions about chest radiology terms

**Evaluation**
```bash
python evaluation/evaluate.py --samples 200
```

---

## Project structure

```
agent1_visual/      BiomedCLIP image retrieval
agent2_text/        CXR-BERT retrieval + reranking
agent3_knowledge/   scispaCy + RadLex grounding
agent4_summarize/   LLM summarisation, label detection, faithfulness
orchestrator/       parallel pipeline + MLflow tracking
shared/             input/output validators, text utilities
evaluation/         metrics and saved results
graphs/             figures for the project report
scripts/            data preparation and setup checks
app.py              Flask web app / API
main.py             CLI entry point
config.py           all models, paths and thresholds
```

## Limitations
- Research prototype; not clinically validated.
- 35 of 200 test cases did not complete.
- Mean latency is ~22 s per case, too slow for interactive use without optimisation.
- Single public dataset (Indiana University); performance on other sources is untested.
