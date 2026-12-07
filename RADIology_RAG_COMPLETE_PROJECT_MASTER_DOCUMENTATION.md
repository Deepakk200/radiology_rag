# Radiology RAG — Complete Project Master Documentation

> **What this document is:** a study guide for the chest X-ray Retrieval-Augmented Generation (RAG) project in this repository. I wrote it after reading every source file, tracing the execution flow, and checking the saved evaluation outputs (`evaluation/results/`, `mlflow_runs/`) and the data files (`data/`).
>
> **How claims are labelled:**
> - **[VERIFIED]** — confirmed in source code or saved experiment output.
> - **[DESIGN RATIONALE]** — a reason the design makes sense. It was not measured.
> - **[NOT IMPLEMENTED]** — not present in the current codebase.
> - **[UNABLE TO VERIFY]** — the repository has no evidence either way.
> - **[NEEDS YOUR CONFIRMATION]** — only you know the answer (for example, who wrote which part).
>
> **Most important honesty notes (read these first):**
> 1. **No model was trained or fine-tuned.** Every model is pretrained and used as-is. The project's work is *system design, integration, retrieval engineering, prompt design, guards, and evaluation*.
> 2. **The "four agents" are four specialised Python classes run by an orchestrator.** They are not autonomous, LLM-driven agents. Only Agent 4 calls an LLM.
> 3. **The "17.5% abstention rate" is really the share of evaluation cases that raised an exception (35 out of 200).** The code does not record *why* each case failed. Some failures may be safety-guard rejections and others may be API errors, but this cannot be proven from the logs.
> 4. **The faithfulness score has a bug** that makes "contradiction" judgements count as support. As a result, "100% faithful" is an artefact of the bug, not a finding (details in Part 7).
> 5. **The CheXpert label detector almost never reaches "CONFIRMED".** For example, "Large right pneumothorax." is labelled `CONFIRMED: No Finding` (verified by running the code; see Part 5H and Part 9).
> 6. **38 patient studies appear in both the retrieval index and the test set**, because the split was done per image instead of per study (verified; see Part 3).
>
> Knowing these points makes you *stronger* in an interview. Interviewers trust candidates who know the weak points of their own system.

---

## Table of Contents

1. [Part 1 — Business Problem and Project Objective](#part-1-business-problem-and-project-objective)
2. [Part 2 — Complete System Architecture](#part-2-complete-system-architecture)
3. [Part 3 — Data Understanding and Data Pipeline](#part-3-data-understanding-and-data-pipeline)
4. [Part 4 — Tools, Technologies and Why They Were Used](#part-4-tools-technologies-and-why-they-were-used)
5. [Part 5 — Complete Implementation Explanation](#part-5-complete-implementation-explanation)
6. [Part 6 — Key Insights](#part-6-key-insights-from-the-project)
7. [Part 7 — Evaluation and Quantifiable Evidence](#part-7-evaluation-and-quantifiable-evidence)
8. [Part 8 — Business Impact and Practical Value](#part-8-business-impact-and-practical-value)
9. [Part 9 — Limitations and Future Improvements](#part-9-limitations-and-future-improvements)
10. [Part 10 — End-to-End Execution Walkthrough](#part-10-end-to-end-execution-walkthrough)
11. [Part 11 — My Personal Contribution](#part-11-my-personal-contribution)
12. [Part 12 — Micron Data Science Interview Connection](#part-12-micron-data-science-interview-connection)
13. [Part 13 — Interview Questions and Answers (60)](#part-13-interview-questions-and-answers)
14. [Part 14 — Project Explanation for Interviews (30s / 2 min / 5 min)](#part-14-complete-project-explanation-for-interviews)
15. [Appendix — File Map and Verified Numbers](#appendix-file-map-and-verified-numbers)

---

# PART 1: BUSINESS PROBLEM AND PROJECT OBJECTIVE

## 1.1 What is a chest X-ray?

**What is it?** A chest X-ray (CXR) is a picture of the inside of the chest made with a small dose of X-ray radiation. Dense tissue such as bone blocks X-rays and looks white. Air lets X-rays pass and looks black. Soft tissue such as the heart looks grey.

**Why it matters:** It is one of the most common imaging tests in the world. It is cheap and fast, and it can show pneumonia, fluid around the lungs (pleural effusion), collapsed lung (pneumothorax), an enlarged heart (cardiomegaly), nodules, fractures, and the position of tubes and lines.

**Views:** A *frontal* view (PA = posterior-anterior, or AP = anterior-posterior) looks at the chest from the front. A *lateral* view looks from the side. **This project uses only frontal views** (`scripts/prepare_indiana_data.py` filters `projection == "FRONTAL"`).

## 1.2 What is a radiology report?

A radiologist (a doctor who specialises in reading images) writes a report. In the dataset used here, each report has two key parts:

| Section | Meaning | Example from the dataset |
|---|---|---|
| **Findings** | Detailed observations, sentence by sentence | "The heart size is normal. The lungs are clear. No pneumothorax or pleural effusion." |
| **Impression** | The short conclusion, meaning "what this means" | "No acute cardiopulmonary abnormality." |

**In this project:** the *findings* of past cases form the searchable knowledge (the retrieval corpus). The *impression* of each test case is the "correct answer" used to grade the system's output.

## 1.3 What problem exists in chest X-ray reporting?

- **Volume:** radiologists read very large numbers of studies, so reporting is repetitive and time-pressured.
- **Variability:** two radiologists may describe the same image in different words.
- **Communication gap:** reports are written in technical language that patients often don't understand.

**[DESIGN RATIONALE]** The project does not measure any of these problems. They are the motivation, not results.

## 1.4 Why is generating a report with AI challenging?

1. **Images are not text.** A model has to connect visual patterns to medical vocabulary.
2. **Most X-rays are normal.** A model can score well by saying "normal" every time and still miss the rare, important abnormal case.
3. **Negation matters.** "No pneumothorax" and "pneumothorax" share a word but mean opposite things.
4. **Errors are costly.** A fluent but wrong sentence in a medical report can mislead someone.
5. **Evaluation is hard.** Word-overlap metrics don't capture clinical correctness.

## 1.5 What are hallucinations in medical AI?

**What is it?** A *hallucination* is when a language model writes something that sounds confident but is not supported by its input. Example: the evidence says nothing about the heart, but the model writes "mild cardiomegaly".

**Why it happens:** Large Language Models (LLMs) are trained to produce *likely-sounding* text, not *verified* text. If many chest reports mention the heart, the model may "complete the pattern".

**Example 1:** The evidence says "Lungs clear." The model writes "Lungs clear. Small left pleural effusion." The second sentence is a hallucination.
**Example 2:** The evidence mentions a "right lower lobe opacity". The model writes "left lower lobe pneumonia". The side and the diagnosis were both invented.

## 1.6 Why can retrieving medical evidence help?

**Simple idea:** Instead of asking the LLM to write from memory, first *look up* similar past cases and give them to the LLM as reference material. It's like an open-book exam compared with a closed-book exam.

**[DESIGN RATIONALE]** Grounding the model in retrieved text tends to make outputs more consistent with real report language, and it makes them checkable: you can compare the output against the evidence. This project did **not** run a no-retrieval baseline, so it has no measurement of how much retrieval helped (see Part 9).

## 1.7 Why combine image understanding and text retrieval?

- The **image** is the actual patient data. Image search finds *visually similar past X-rays*, and their reports become evidence.
- **Text** (when findings text is available) gives a precise semantic query. Text search finds reports that *say similar things*.
- Together they give two independent routes to relevant evidence. If one route is weak, the other can still help.

## 1.8 What specific problem does this project address?

> **Given a chest X-ray image and/or the radiologist's findings text, produce a short, structured impression (clinical language plus plain English) that is built from retrieved evidence from similar past cases, enriched with standard radiology terms (RadLex), checked for medical relevance, and scored for faithfulness to the evidence.**

## 1.9 Intended outcome

- A structured JSON output with `impression`, `plain_english`, `key_findings`, `confidence`, and `evidence_source` (`agent4_summarize/summarize_agent.py → RadiologyImpression`).
- A faithfulness score for each run.
- Refusal paths for non-chest images and non-medical text.
- A command-line tool (`main.py`), a web interface (`app.py`, Flask), and an evaluation script (`evaluation/evaluate.py`) with MLflow logging.

## 1.10 Out of scope

- Clinical diagnosis, regulatory approval, or patient-facing deployment.
- Training or fine-tuning any model.
- Lateral views, CT, MRI, and other modalities.
- Pixel-level localisation (the system doesn't draw where the finding is).
- Prospective or real-world clinical validation.

## 1.11 Four approaches compared

| Approach | How it works | Weakness | Example |
|---|---|---|---|
| **Traditional reporting** | Radiologist looks at the image and dictates | Slow, variable | Human types the report |
| **Image-based AI generation** | An image encoder feeds a text decoder that writes the report directly | Can hallucinate; hard to check | "Image-to-text" captioning model |
| **RAG (text)** | Search a text database, then the LLM writes using the results | Needs a text query | Ask a question and the LLM answers from retrieved documents |
| **Multimodal RAG (this project)** | Search with the **image** *and* the **text**, then the LLM writes from the combined evidence | Quality depends on retrieval; generated text is still not verified against the image itself | This repository |

**Practical example:** A frontal X-ray shows an enlarged heart. The system (1) finds the 10 most visually similar X-rays in its index and pulls their reports, (2) if findings text is given, finds the 20 most semantically similar reports and reranks them to the best 5, (3) extracts medical terms and maps them to RadLex, and (4) asks Llama 3.1 8B to write an impression "based ONLY on evidence provided".

> **Important:** The LLM never sees the image. It only sees text that was retrieved *because* of the image. So the output describes "what similar cases said", which may differ from what is in *this* image.

---

# PART 2: COMPLETE SYSTEM ARCHITECTURE

## 2.1 The architecture in plain language

Think of the system as a small team of specialists managed by a coordinator:

1. **Coordinator** (`orchestrator/pipeline.py → Pipeline`) receives the input, checks it, gives work to each specialist, collects the results, and logs everything to MLflow.
2. **Visual specialist** (Agent 1, `VisualAgent`) converts the X-ray into numbers (an *embedding*) with **BiomedCLIP** and finds the 10 most similar past X-rays. It also rejects images that don't look like chest X-rays.
3. **Text specialist** (Agent 2, `TextAgent`) converts the findings text into an embedding with **CXR-BERT**, finds 20 similar reports, then uses a **cross-encoder** to rerank them and keep the best 5.
4. **Terminology specialist** (Agent 3, `KnowledgeAgent`) pulls medical phrases out of the retrieved findings with **scispaCy** and maps each one to the closest **RadLex** term.
5. **Writer** (Agent 4, `SummarizeAgent`) builds a prompt from all the evidence, asks **Llama 3.1 8B** (through the Groq API) for a JSON report, then scores faithfulness with an **NLI** model plus **ClinicalBERT** similarity.
6. **Guards** (`shared/`) reject non-medical input text, non-chest images, and non-medical outputs.

## 2.2 Overall architecture diagram (matches the code)

```mermaid
flowchart TB
    subgraph INPUT
        IMG["Chest X-ray image<br/>(PNG/JPEG)"]
        TXT["Findings text<br/>(optional)"]
    end

    subgraph GUARDS_IN["Input guards"]
        G1["validate_medical_input<br/>Groq LLM YES/NO<br/>+ keyword fallback"]
    end

    subgraph PARALLEL["Run in parallel (asyncio)"]
        A1["Agent 1 — VisualAgent<br/>BiomedCLIP image embedding (512-d)<br/>FAISS IndexFlatIP top-10<br/>+ chest-X-ray check (avg top-3 >= 0.60)"]
        A2["Agent 2 — TextAgent<br/>CXR-BERT [CLS] embedding (768-d)<br/>FAISS top-20 -> cross-encoder -> top-5"]
    end

    A3["Agent 3 — KnowledgeAgent<br/>scispaCy NER -> MiniLM embedding (384-d)<br/>FAISS over 39,753 RadLex terms (top-3)"]
    LBL["label_detector<br/>rule-based CheXpert labels"]
    A4["Agent 4 — SummarizeAgent<br/>Prompt -> Llama-3.1-8B (Groq, temp 0)<br/>fallback Llama-3.3-70B<br/>JsonOutputParser (schema = RadiologyImpression)"]
    FC["FaithfulnessChecker<br/>NLI (MiniLM cross-encoder)<br/>+ ClinicalBERT cosine"]
    G2["validate_medical_output<br/>keyword check"]
    OUT["PipelineResult<br/>JSON saved to evaluation/results/run_ID.json"]
    ML[("MLflow<br/>mlflow_runs/")]

    TXT --> G1 --> A2
    IMG --> A1
    A1 -- "image-only mode:<br/>top-2 reports become text query" --> A2
    A1 -- findings sentences --> A3
    A2 -- key-findings sentences --> A3
    A1 -- top-2 reports --> A4
    A2 -- top-3 reranked reports --> A4
    A3 -- entities + RadLex concepts --> A4
    A4 --> LBL --> A4
    A4 --> FC --> G2 --> OUT
    OUT --> ML
```

**Reading the diagram top to bottom:** The image goes straight to Agent 1. Text first passes the input guard, then goes to Agent 2. Agents 1 and 2 run at the same time. If there is no text, Agent 2 waits for Agent 1 and uses Agent 1's top-2 retrieved reports as its query (image-only mode). Sentences from both agents go to Agent 3, which finds medical terms. Agent 4 combines everything into a prompt, runs the label detector, calls the LLM, and checks faithfulness. The output guard checks the text is medical. The result is saved as JSON and logged in MLflow.

## 2.3 Component-by-component explanation

| # | Component | What it is | Why it exists | Input | What happens inside | Output | File | Talks to next by |
|---|---|---|---|---|---|---|---|---|
| 1 | Input guard | Medical-text filter | Stop off-topic input such as "write me a poem" | Findings text | Groq Llama-3.1-8B answers YES/NO (max 5 tokens, temp 0). If the API fails, a keyword-ratio check runs instead | Nothing, or raises `NonMedicalInputError` | `shared/medical_validator.py → validate_medical_input()` | Exception or silent pass |
| 2 | Agent 1 | Image retriever | Find visually similar past cases | Image path | Load image → RGB → BiomedCLIP preprocess → 512-d embedding → L2-normalise → FAISS inner-product search (k=10) → chest check → look up those images' findings | `VisualOutput` (reports, ids, sentences, scores) | `agent1_visual/visual_agent.py → VisualAgent.run()` | Returns a dataclass to the orchestrator |
| 3 | Chest check | Out-of-distribution gate | Reject brain MRIs, photos, and so on | Top-k similarity scores | If the mean of the top-3 scores is < 0.60, raise an error | Error or pass | `shared/image_validator.py → validate_chest_xray()` | Raises `NonChestImageError` |
| 4 | Agent 2 | Text retriever + reranker | Find reports that say similar things | Findings text (or fallback reports) | CXR-BERT [CLS] → 768-d → normalise → FAISS k=20 → cross-encoder scores each (query, report) pair → keep top 5 | `TextOutput` | `agent2_text/text_agent.py → TextAgent.run()` | Dataclass |
| 5 | Cleaning | Anonymisation-token remover | The dataset hides private details as `XXXX` | Sentence list | Regex removes `xxxx` patterns | Clean sentences | `shared/text_cleaner.py → clean_findings_list()`, `clean_entity_list()` | Function return |
| 6 | Agent 3 | Terminology grounding | Add standard vocabulary to the prompt | Cleaned sentences | scispaCy finds entities → each embedded with MiniLM → nearest RadLex term (k=3) | `KnowledgeOutput` | `agent3_knowledge/knowledge_agent.py → KnowledgeAgent.run()` | Dataclass |
| 7 | Label detector | Rule-based condition tagger | Tell the LLM which of 14 CheXpert conditions appear | Evidence + entity text | Keyword search with negation and hedge windows → score → CONFIRMED / POSSIBLE / NOT DETECTED | Prompt text block | `agent4_summarize/label_detector.py → detect_labels()`, `format_labels_for_prompt()` | String put into the prompt |
| 8 | Agent 4 | LLM report writer | Turn evidence into an impression | V, T, K outputs | Build evidence → prompt → `ChatGroq` → `JsonOutputParser`; retry with the 70B model on failure | `dict` + `FaithfulnessResult` | `agent4_summarize/summarize_agent.py → SummarizeAgent.run()` | Tuple return |
| 9 | Faithfulness | Self-check | Score how well the output matches the evidence | Impression, evidence text | NLI label and confidence for the whole text and for each sentence; ClinicalBERT cosine; combined = 0.6·NLI + 0.4·cosine | `FaithfulnessResult` | `agent4_summarize/faithfulness.py → FaithfulnessChecker.check()` | Dataclass |
| 10 | Output guard | Medical-output filter | Hide nonsense output | Impression | Keyword-ratio check | Error or pass | `shared/medical_validator.py → validate_medical_output()` | Raises `NonMedicalOutputError` |
| 11 | Result + logging | Persistence | Reproducibility, analysis | All the above | Build `PipelineResult`, save JSON, log params, metrics, and artifact | JSON file + MLflow run | `orchestrator/pipeline.py → Pipeline.run()` | File system |
| 12 | Evaluation | Offline benchmark | Measure quality | `data/test_set.csv` (first 200 rows) | Run the pipeline on each row; compute ROUGE, ClinicalBERT similarity, BERTScore, faithfulness | `scores.json`, `summary.json`, MLflow | `evaluation/evaluate.py → run_evaluation()` | File system |

## 2.4 Key concepts explained from zero

### Embedding

**What is it?** An *embedding* is a list of numbers (a *vector*) that represents the meaning of a piece of data. A model turns an image or a sentence into, say, 512 numbers. Things with similar meaning end up with similar numbers.

**Why do we need it?** Computers can't compare "meaning" directly, but they can compare numbers very fast.

**How does it work?** A neural network learned, during its own pretraining, to place related items close together in this number space. For example, BiomedCLIP was trained on biomedical image–caption pairs.

**How did we use it?** BiomedCLIP gives 512 numbers per X-ray (verified: the FAISS image index has dimension `d = 512`). CXR-BERT gives 768 numbers per report (text index `d = 768`). MiniLM gives 384 numbers per RadLex term (`d = 384`).

**Example 1:** "Cardiomegaly" and "enlarged heart" produce nearby vectors even though they share no words.
**Example 2:** Two frontal X-rays of healthy adults produce nearby vectors. A brain MRI produces a vector far away from both. This is exactly what the chest-X-ray check relies on.

**Interview explanation:** "An embedding is a numeric fingerprint of meaning. I used three pretrained models to create fingerprints of images, reports, and medical terms, so I could search by similarity instead of exact words."

### Cosine similarity and why we normalise

**Cosine similarity** measures the *angle* between two vectors: 1 means the same direction (very similar), 0 means unrelated. The formula is:

`cos(a, b) = (a · b) / (‖a‖ × ‖b‖)`

- `a · b` (dot product) = multiply matching numbers and add them up.
- `‖a‖` = the length of vector a.

If you first scale every vector to length 1 (**L2 normalisation**, `faiss.normalize_L2`), the denominator becomes 1, so **cosine similarity = dot product**. That's why every index in this project is `faiss.IndexFlatIP` ("IP" = inner product) built on normalised vectors. It is effectively a cosine-similarity search. **[VERIFIED in all three `build_*.py` files.]**

### The paired concepts you must not confuse

| Pair | Difference | In this project |
|---|---|---|
| **Embedding model vs language model** | An embedding model turns input into vectors (no text output). A *generative* language model produces new text | BiomedCLIP, CXR-BERT, and MiniLM embed. Llama 3.1 8B generates |
| **Image encoder vs text encoder** | Each turns its own kind of input into vectors | BiomedCLIP's image tower (`encode_image`) vs CXR-BERT for text. Note: the image and text vectors here come from *different* models, so they are **not comparable with each other**. The image and text searches are separate |
| **Vector database vs relational database** | A relational database (SQL) finds rows by exact matches ("id = 5"). A vector index finds the *nearest* vectors | FAISS indexes + `.npy` files that map position to path or text. No SQL is used |
| **Retrieval vs reranking** | Retrieval is fast and approximate (compares precomputed vectors). Reranking is slow and accurate (reads the query and document *together*) | FAISS top-20, then cross-encoder → top-5 |
| **Agent vs ordinary function** | An "agent" usually means something that decides *what to do next* by itself (often with an LLM). A function just does a fixed job | Here, "agents" are classes with a fixed job, called in a fixed order. They are **specialised modules**, not autonomous agents |
| **Retrieval vs generation** | Retrieval *finds* existing text. Generation *writes* new text | Agents 1–3 retrieve. Agent 4 generates |
| **Structured vs ordinary text output** | Structured output follows a fixed format with named fields (JSON). Free text does not | The LLM is asked for JSON with 5 named fields |

## 2.5 How the architecture discourages unsupported content — and where it doesn't

**Mechanisms that exist [VERIFIED]:**
1. The prompt says "Base ONLY on evidence provided" and "Only use CONFIRMED findings as definite findings… POSSIBLE findings must always be qualified".
2. Temperature 0 means the LLM always picks the most likely next word (no creative sampling).
3. Faithfulness scoring compares the output against the evidence.
4. Input and output guards refuse off-topic content.
5. The chest-X-ray gate refuses out-of-distribution images.

**Gaps you should know about:**
- The faithfulness result is **reported, not enforced**. An "unfaithful" output is still returned (`pipeline.py` never blocks on `is_faithful`).
- Because of a label-casing bug, contradictions are never flagged (Part 7).
- The LLM never sees the image, so it can't detect when retrieved cases disagree with the actual image.
- The label detector often tells the LLM "No Finding" even when the evidence contains a finding (Part 5H).

---

# PART 3: DATA UNDERSTANDING AND DATA PIPELINE

## 3.1 Dataset source

**Indiana University Chest X-ray Collection (IU X-Ray / OpenI)**, in its Kaggle CSV + PNG form. **[VERIFIED]** from `config.py` ("Indiana University chest X-ray dataset (Kaggle)"), the file names `indiana_reports.csv` and `indiana_projections.csv`, and the `XXXX` anonymisation tokens that are characteristic of this dataset. `scripts/download_openi.sh` also exists.

## 3.2 What the raw data contains [VERIFIED by loading the files]

| File | Rows | Columns | Meaning |
|---|---|---|---|
| `data/indiana_reports.csv` | 3,851 | uid, MeSH, Problems, image, indication, comparison, findings, impression | One row per study (report) |
| `data/indiana_projections.csv` | 7,466 | uid, filename, projection | One row per image, with Frontal or Lateral |
| `data/images/*.png` | 7,470 files | — | Grayscale PNGs converted from DICOM (for example `1000_IM-0003-1001.dcm.png`) |
| `data/radlex_terms.csv` | 39,753 | radlex_id, term, is_radiology | RadLex vocabulary. 1,104 terms flagged radiology-relevant |

**Image format:** grayscale (`mode = "L"`), about 2048 × 2496 pixels (sampled: 2048×2496, 2160×2048, 2048×2181).

## 3.3 Data preparation (`scripts/prepare_indiana_data.py → main()`)

```mermaid
flowchart TB
    R["indiana_reports.csv<br/>3,851 studies"] --> M
    P["indiana_projections.csv<br/>7,466 images"] --> F["Keep FRONTAL only"] --> M["Inner join on uid"]
    M --> E["Keep rows whose PNG exists"]
    E --> N["Fill NaN with ''<br/>drop rows where findings AND impression empty"]
    N --> S["train_test_split 80/20<br/>random_state=42, per IMAGE"]
    S --> I["index_set.csv<br/>3,035 rows"]
    S --> T["test_set.csv<br/>759 rows<br/>(findings renamed report_text)"]
    I --> RC["reports.csv (copy)"]
    T --> TC["test_cases.csv (copy)"]
```

**Top to bottom:** reports and frontal-image metadata are joined by study id (`uid`), rows whose image file is missing are dropped, empty rows are dropped, and the remaining 3,794 image rows are split 80/20 at random.

**Correction to a code comment:** the comment says "stratified split", but `train_test_split` is called **without** `stratify=`. It is a plain random split.

## 3.4 The four data roles — the most important distinction

| Role | What it is in this project | File |
|---|---|---|
| **Training data** | **None.** No model is trained or fine-tuned | — |
| **Retrieval corpus** | 3,035 index images (all go into the image index) and their findings. 2,642 non-empty findings go into the text index (393 are empty). 39,753 RadLex terms go into the knowledge index | `index_set.csv`, `radlex_terms.csv` |
| **Evaluation data** | First **200** rows of the 759-row test set. Input = image + `report_text` (that case's own findings). Reference = that case's `impression` | `test_set.csv` |
| **Inference input** | Any image path and/or findings text given to `main.py` or the web app | — |

## 3.5 Before and after preprocessing (examples)

**Text, raw (from the dataset):**
`"The XXXX examination consists of frontal and lateral radiographs of the chest. The cardiomediastinal contours are within normal limits. No focal consolidation, pleural effusion, or pneumothorax identified."`

**Sentence splitting (Agents 1 and 2):** split on ".", keep pieces longer than 20 characters:
`["The XXXX examination consists of frontal and lateral radiographs of the chest", "The cardiomediastinal contours are within normal limits", "No focal consolidation, pleural effusion, or pneumothorax identified"]`

**After `clean_findings_list` (before Agent 3):** `XXXX` is removed:
`"The examination consists of frontal and lateral radiographs of the chest"`

**Image:** a 2048×2496 grayscale PNG → `.convert("RGB")` (three identical channels) → BiomedCLIP preprocessing transform (resize/crop to the model's 224×224 input and normalise, as implied by the model name `vit_base_patch16_224`; the exact transform comes from `open_clip`) → tensor of shape `[1, 3, 224, 224]` → a 512-number embedding.

## 3.6 Missing and invalid data handling [VERIFIED]

| Situation | Handling | Where |
|---|---|---|
| Image file missing during index build | Skipped and counted | `agent1_visual/build_index.py` |
| Findings NaN for an index image | That image stays in the image index, but its report is `""` | `VisualAgent._get_report_for_image()` (NaN check `val != val`) |
| Empty findings in text index | Removed before embedding | `agent2_text/build_index.py` |
| Test row without findings | Runs in image-only mode | `evaluate.py` sets `report_txt = None` |
| RadLex term shorter than 3 characters | Removed | `build_radlex_index.py`, `prepare_radlex.py` |

**Side effect:** because empty reports stay in the image index, some of the "top-2 visual reports" sent to the LLM can be **empty strings** (seen in saved run files).

## 3.7 Data leakage — what was checked and what was missed

**What the code checks:** no `image_id` appears in both the index and test sets (`assert len(overlap) == 0`). **[VERIFIED]**

**What it misses [VERIFIED by my analysis]:** the split is **per image**, but one study (`uid`) can have more than one frontal image. **38 studies have one frontal image in the index set and another in the test set.** For those cases, the index contains the *same report text* as the test case, so retrieval can find the answer's own source report.

Also, **184 of the 665 non-empty test findings appear word-for-word in the index findings.** Many of these are simply common "normal" templates (this hospital reused standard phrasing), so they are not all leakage. But they show that the test set is not fully independent of the corpus.

**Fix:** split by `uid` with `GroupShuffleSplit` (scikit-learn), and report results on the leak-free split.

## 3.8 Evaluation sample details

- `evaluate.py` uses `df.head(200)`, the **first** 200 rows of the shuffled test set (the order comes from the random split, so it is effectively random).
- Of these 200 rows, 26 have no findings text (image-only mode).
- In the final run, 165 succeeded and 35 raised exceptions (Part 7).

---

# PART 4: TOOLS, TECHNOLOGIES AND WHY THEY WERE USED

| Technology | Purpose | Why it was used | Where it is used |
|---|---|---|---|
| **Python** | Main language | ML ecosystem | Everywhere |
| **PyTorch** | Runs neural networks | All Hugging Face and open_clip models run on it. `torch.no_grad()` turns off gradient tracking for faster inference | Agents 1 and 2 (`torch.no_grad`, `.to(device)`, CUDA if available) |
| **open_clip** | Loads BiomedCLIP | BiomedCLIP is published in open_clip format (`hf-hub:` prefix) | `visual_agent.py`, `agent1_visual/build_index.py`. **Not listed in requirements.txt** |
| **BiomedCLIP** (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`) | Image embeddings (512-d) | Pretrained on biomedical image–caption pairs, so it understands medical images better than general CLIP | Agent 1 |
| **CXR-BERT** (`microsoft/BiomedVLP-CXR-BERT-specialized`) | Report embeddings (768-d, [CLS] token) | BERT model specialised for chest X-ray report language | Agent 2 |
| **Cross-encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) | Reranks the 20 candidates to 5 | Reads query and document *together*, so it is more accurate than vector similarity. **Note:** trained on MS MARCO web search, not medicine | Agent 2 `_rerank()` |
| **FAISS** (`IndexFlatIP`) | Vector search | Fast, optimised similarity search. "Flat" = exact brute-force search, which is fine at this scale (3k–40k vectors) | Agents 1, 2, 3 |
| **scispaCy** (`en_core_sci_sm`) | Biomedical named-entity recognition | Finds medical phrases in text. Also adds an abbreviation detector if available | Agent 3 |
| **sentence-transformers** | Simple encoding API + CrossEncoder | Easy batch encoding | Agents 2, 3, faithfulness, evaluation |
| **all-MiniLM-L6-v2** | Embeds entities and RadLex terms (384-d) | Small and fast. **Note:** the config constant is named `SAPBERT_MODEL`, but the model is general-purpose MiniLM, not SapBERT | Agent 3 |
| **RadLex** | Standard radiology vocabulary (39,753 terms) | Grounds free-text entities in standard terms | Agent 3 index |
| **Llama 3.1 8B Instant** (via **Groq API**) | Generates the impression JSON. Also the input YES/NO guard | Fast hosted inference, free tier. **Runs on Groq's servers, not locally** | Agent 4 primary, `medical_validator.py`, `app.py` chat |
| **Llama 3.3 70B Versatile** (Groq) | Fallback generator | Used if the 8B call or parsing fails | Agent 4 fallback |
| **LangChain** (`langchain_core`, `langchain_groq`) | Chains prompt → LLM → parser | Clean composition (`prompt | llm | parser`) and auto-generated format instructions | Agent 4 |
| **Pydantic** | Defines the `RadiologyImpression` schema | Gives the LLM a precise JSON schema to follow. **Note:** the schema generates the instructions, but the parsed output is *not* strictly validated against it (Part 5G) | `summarize_agent.py` |
| **dataclasses** (standard library) | Message objects between agents | Simple typed containers (`VisualOutput`, etc.) | `shared/data_format.py` |
| **Hugging Face Transformers** | Loads CXR-BERT and the NLI pipeline | Standard model hub | Agent 2, faithfulness |
| **NLI model** (`cross-encoder/nli-MiniLM2-L6-H768`) | Faithfulness: entailment / neutral / contradiction | Checks whether the evidence supports each sentence | `faithfulness.py` |
| **Bio_ClinicalBERT** | Faithfulness similarity + evaluation similarity | Clinical-domain BERT | `faithfulness.py`, `evaluate.py` |
| **bert-score** | BERTScore metric | Meaning-based comparison with the reference | `evaluate.py` (uses `distilbert-base-uncased`) |
| **rouge-score** | ROUGE-1 and ROUGE-L | Standard word-overlap metric | `evaluate.py` |
| **MLflow** | Experiment tracking | Records parameters, metrics, and artifacts for every run | `pipeline.py`, `evaluate.py` (local file store `mlflow_runs/`) |
| **asyncio** | Runs Agents 1 and 2 in parallel | Saves wall-clock time when both inputs are present | `pipeline.py` |
| **pandas / NumPy** | Data handling | — | Everywhere |
| **scikit-learn** | `train_test_split` | — | `prepare_indiana_data.py` |
| **Flask** | Web UI + REST endpoints `/analyze`, `/chat` | Simple demo interface | `app.py`. **Not in requirements.txt** |
| **python-dotenv** | Loads `GROQ_API_KEY` from `.env` | Keeps secrets out of code | Agent 4, validators |

**Listed in requirements.txt but NOT used by the pipeline:** `hi-ml-multimodal` (BioViL-T; the project switched to BiomedCLIP, and leftover "BioViL-T" docstrings remain in `shared/data_format.py`), `datasets`, `nest-asyncio`, `langchain-community`.

### Why FAISS instead of comparing vectors one by one?

For a few thousand vectors, a NumPy loop would work. FAISS gives (1) highly optimised matrix maths in C++ (SIMD), (2) a standard save/load format (`write_index`/`read_index`), and (3) an easy upgrade path to approximate indexes (IVF, HNSW) if the corpus grows to millions. In this project, `IndexFlatIP` is still an *exact* search. FAISS just makes it fast and clean.

### Why a schema for LLM output?

LLMs produce free text. A downstream program needs reliable fields. Without a schema you would have to "parse whatever the model wrote". With a schema, the model is told exactly which keys to output, and the code can read `result["impression"]` directly.

### What does MLflow track here? [VERIFIED in `mlflow_runs/`]

- **Experiment `radiology_rag_research`** (one run per pipeline call): params `run_id`, `has_image`, `has_report`, `agent1_model`, `agent2_model`, `agent4_model`; metrics `nli_score`, `entity_overlap`, `combined_faithfulness`, `total_time_sec`, `num_entities`; artifact = the run JSON.
- **Experiment `radiology_rag_evaluation`**: params `n_samples`, `test_csv`, models; metrics `rouge1`, `rougeL`, `clinical_bert`, `faithfulness`, `faithful_pct`, `avg_time_sec`, `avg_entities`, `failed_cases`, `total_evaluated`, `bertscore_precision/recall/f1`; artifact = `summary.json`.

---

# PART 5: COMPLETE IMPLEMENTATION EXPLANATION

Execution order: **(offline) build indexes → (online) `main.py` / `app.py` → `Pipeline.run()` → guards → Agents 1+2 → cleaning → Agent 3 → Agent 4 → faithfulness → output guard → save/log.**

## 5.0 Offline setup (run once)

```
python scripts/verify_setup.py          # 9 checks: imports, .env key, data files, packages
python scripts/prepare_indiana_data.py  # builds index_set.csv / test_set.csv
python scripts/prepare_radlex.py        # English filter, dedupe, flag radiology terms
python -m agent1_visual.build_index     # BiomedCLIP → image_index.faiss (3,035 × 512)
python -m agent2_text.build_index       # CXR-BERT  → text_index.faiss  (2,642 × 768)
python -m agent3_knowledge.build_radlex_index  # MiniLM → radlex_index.faiss (39,753 × 384)
```

Each build script L2-normalises, builds `IndexFlatIP`, saves the index plus a `.npy` "lookup list" (position → path/text), checks file sizes, and runs a sanity query. The image build checks that an image retrieves itself at rank 1.

## A. Image processing — `agent1_visual/visual_agent.py`

**`VisualAgent.__init__()`** picks the device (`cuda` if available, else `cpu`), loads BiomedCLIP via `open_clip.create_model_from_pretrained(MODEL_HF)`, which returns **(model, preprocess)**, and switches to `.eval()` mode (turns off training behaviours such as dropout). It then loads the FAISS index, the image paths `.npy`, and `index_set.csv`.

**`_embed_image(image_path)`**
1. `Image.open(path).convert("RGB")`: X-rays are 1-channel grayscale, but the model expects 3 channels, so the gray value is copied into R, G, and B.
2. `self.preprocess(img)`: BiomedCLIP's own transform (resize, centre-crop, and normalise to the statistics the model was trained with).
3. `.unsqueeze(0)`: adds a *batch* dimension, from `[3,224,224]` to `[1,3,224,224]`, because models process batches.
4. `with torch.no_grad(): model.encode_image(tensor)`: runs the vision transformer without recording gradients (saves memory and time; we are not training).
5. `.cpu().numpy().astype("float32").squeeze()`: moves the result to the CPU as a float32 NumPy array of shape `(512,)`. FAISS needs float32.

**`run(image_path)`**
1. Embed → `faiss.normalize_L2` → `index.search(q, 10)` returns `scores` (cosine similarities) and `indices` (positions).
2. **Chest check:** `validate_chest_xray(scores, top_k=3)`.
3. Map positions → paths → image ids → findings from `index_set.csv`.
4. Split each report into sentences longer than 20 characters, deduplicate with `set`, and keep 10 → `findings`.
5. Return `VisualOutput(retrieved_reports, retrieved_image_ids, findings, embedding_dim=512, retrieval_scores)`.

```mermaid
flowchart TB
    A["PNG 2048x2496<br/>grayscale L"] --> B["convert RGB<br/>3 identical channels"]
    B --> C["BiomedCLIP preprocess<br/>resize/crop 224, normalise"]
    C --> D["unsqueeze(0)<br/>[1,3,224,224]"]
    D --> E["encode_image<br/>torch.no_grad, eval mode"]
    E --> F["float32 vector (512)"]
    F --> G["normalize_L2"]
    G --> H["IndexFlatIP.search k=10<br/>over 3,035 index images"]
    H --> I["validate_chest_xray<br/>mean top-3 >= 0.60"]
    I --> J["image ids -> findings<br/>from index_set.csv"]
```
**Top to bottom:** the raw image is made 3-channel, resized and normalised, batched, and turned into 512 numbers. Those numbers are scaled to length 1 and compared with all 3,035 stored vectors. If the best matches are similar enough, their reports become evidence.

**Example:** For a normal frontal X-ray, a saved run shows top-10 scores between 0.9536 and 0.9648 (`run_ed33d7d9.json`). All candidates are very similar, which is typical for chest X-rays: they all *look* alike to a general embedding model.

**Failure scenarios:** missing file (`FileNotFoundError`), corrupted image (PIL error), a non-chest image (`NonChestImageError`), a lateral-only image (may pass or fail the 0.60 gate), empty reports for retrieved neighbours.

**Note:** `list(set(...))[:10]` picks 10 sentences from an unordered set. Python randomises string hashing per process, so **which** 10 sentences are kept can change between program runs, even with temperature 0. This is a hidden source of non-determinism.

## B. Text processing — `agent2_text/text_agent.py`

**Tokenisation:** the CXR-BERT tokenizer splits text into *sub-word tokens* (for example "cardiomegaly" → "cardio", "##megaly") and converts them to integer IDs, truncating at 512 tokens (`max_length=512`).

**`_embed_text(text)`**: runs CXR-BERT and takes `out.last_hidden_state[:, 0, :]`, the vector at position 0, the special **[CLS]** token. BERT-style models are often designed so that [CLS] summarises the whole input. The result is a 768-d vector, which is then L2-normalised.

```mermaid
flowchart TB
    subgraph OFFLINE["Offline index build"]
        R["index_set.csv findings<br/>(2,642 non-empty)"] --> TK["CXR-BERT tokenizer<br/>max 512, batch 32"]
        TK --> M["CXR-BERT forward"] --> CLS["[CLS] vector 768"]
        CLS --> N["normalize_L2"] --> IX[("text_index.faiss<br/>+ reports_list.npy")]
    end
    subgraph ONLINE["Online query time"]
        Q["query text"] --> TK2["tokenizer"] --> M2["CXR-BERT"] --> C2["[CLS] 768"] --> N2["normalize_L2"]
    end
    N2 --> S["search IX"]
    IX --> S
```
**Top to bottom:** offline, every report is tokenised, passed through CXR-BERT, reduced to its [CLS] vector, normalised, and stored. Online, the query goes through the exact same steps, so the query and the stored reports are comparable.

**Text cleaning:** the only cleaning before embedding is `strip()` and dropping empty rows. There is no lower-casing or stop-word removal, because BERT tokenizers handle raw text. `XXXX` tokens are **not** removed from the text corpus.

## C. Embedding and vector storage

| Index | Vectors | Dim | Model | Metric | File |
|---|---|---|---|---|---|
| Image | 3,035 | 512 | BiomedCLIP | Cosine (IP on normalised vectors) | `agent1_visual/index/image_index.faiss` + `image_paths.npy` |
| Text | 2,642 | 768 | CXR-BERT [CLS] | Cosine | `agent2_text/index/text_index.faiss` + `reports_list.npy` |
| RadLex | 39,753 | 384 | all-MiniLM-L6-v2 | Cosine | `agent3_knowledge/index/radlex_index.faiss` + `radlex_terms.npy` |

**Cosine vs L2 distance:** L2 distance is the straight-line distance between two points. For *normalised* vectors, `L2² = 2 − 2·cos`, so both rank results in the same order. This project uses inner product on normalised vectors (cosine). Higher score = more similar.

**Top-K:** "give me the K best matches". K = 10 (visual), 20 → 5 (text), 3 (RadLex) — `config.py`.

## D. Retrieval and reranking

**How the query is built:**
- With findings text: query = the findings text itself.
- Image-only: query = `" ".join(top-2 visual reports)` (`TextAgent.run(fallback_reports=...)`, `note = "image_fallback"`).

**Why the first retrieval stage can return irrelevant results:** a bi-encoder (CXR-BERT + FAISS) compresses each report into *one* vector *before* seeing the query. Fine details such as negation ("no effusion" vs "effusion") or laterality (left vs right) can be lost in that compression.

**How the cross-encoder works:** it receives `[query, candidate]` together as one input and outputs a relevance score. Because it reads both texts together, it can compare them word by word. It is too slow to run on 2,642 reports, so it only runs on the top 20 (`_rerank()`), sorts by score, and keeps the top 5 (`TOP_K_TEXT_RERANKED`).

```mermaid
flowchart TB
    Q{"Findings text given?"} -- yes --> QT["query = findings text"]
    Q -- no --> QF["query = join(top-2 visual reports)<br/>note = image_fallback"]
    QT --> E["CXR-BERT embed + normalise"]
    QF --> E
    E --> F["FAISS IndexFlatIP<br/>top-20 candidates (bi-encoder stage)"]
    F --> P["20 pairs [query, report]"]
    P --> CE["cross-encoder ms-marco-MiniLM-L-6-v2<br/>relevance score per pair"]
    CE --> SRT["sort by score"]
    SRT --> T5["top-5 reranked reports"]
    T5 --> KF["key_findings: sentences > 20 chars (max 10)"]
    T5 --> EV["top-3 go into LLM evidence"]
```
**Top to bottom:** the query comes from the findings text, or from Agent 1's reports in image-only mode. It is embedded, FAISS returns 20 candidates fast, the cross-encoder re-reads each (query, report) pair carefully, and the best 5 survive. The top 3 become LLM evidence, and their sentences go to Agent 3.

**Worked example (hypothetical):**
Query: *"Cardiomegaly with small bilateral pleural effusions."*

| FAISS rank | Candidate | Why FAISS liked it | Cross-encoder view |
|---|---|---|---|
| 1 | "Heart size normal. No pleural effusion." | Same vocabulary (heart, pleural, effusion) | Low: it says the *opposite* |
| 2 | "Enlarged cardiac silhouette. Bilateral costophrenic blunting consistent with small effusions." | Similar meaning | **High**: matches both findings |
| 3 | "Cardiomegaly. Lungs clear." | Shares "cardiomegaly" | Medium: matches only half |

After reranking: 2 → 3 → 1. The final evidence starts with the most relevant report.

**Caveat:** the reranker was trained on general web search (MS MARCO), not radiology. It may not understand medical negation well. No reranker ablation was run (Part 9).

## E. Agent architecture — verifying the "four-agent pipeline" claim

**Verdict:** **Four distinct classes exist** (`VisualAgent`, `TextAgent`, `KnowledgeAgent`, `SummarizeAgent`), each in its own package, each loaded and called separately by `Pipeline`. So "four-agent pipeline" is accurate **if you define "agent" as a specialised, independently testable component**. They do **not** plan, choose tools, loop, or message each other. The orchestrator calls them in a fixed order. Say "four specialised agents / modules coordinated by an orchestrator", and be ready to explain the difference.

| Agent | Responsibility | Input | Processing | Output | Why separate |
|---|---|---|---|---|---|
| 1 Visual | Image → similar past cases | image path | BiomedCLIP + FAISS + chest gate | `VisualOutput` | Different modality, model, and index; can fail independently (if it fails, the pipeline continues without it, unless the image is non-chest) |
| 2 Text | Text → reranked similar reports | findings text or fallback reports | CXR-BERT + FAISS + cross-encoder | `TextOutput` | Different model; two-stage retrieval logic |
| 3 Knowledge | Terminology grounding | cleaned sentences from 1 + 2 | scispaCy NER + MiniLM + RadLex FAISS | `KnowledgeOutput` | Needs the outputs of 1 and 2; separate vocabulary |
| 4 Summarize | Generation + self-check | V, T, K | Label detector → prompt → Llama → parse → faithfulness | `dict`, `FaithfulnessResult` | Only component that uses an external API and an LLM |

**How they communicate:** **direct method calls with dataclass return values.** The objects are `VisualOutput`, `TextOutput`, `KnowledgeOutput`, `FaithfulnessResult`, and `PipelineResult` (`shared/data_format.py`). There is no shared mutable state or message bus.

```mermaid
sequenceDiagram
    participant U as main.py / app.py / evaluate.py
    participant P as Pipeline
    participant G as Guards
    participant A1 as Agent1 Visual
    participant A2 as Agent2 Text
    participant A3 as Agent3 Knowledge
    participant A4 as Agent4 Summarize
    participant M as MLflow
    U->>P: run(image_path, report_text)
    P->>G: validate_medical_input(text)  [if text]
    P->>M: start_run + log params
    par asyncio.gather
        P->>A1: run(image) (thread executor)
        P->>A2: run(report_text) (thread executor)
    end
    A1-->>P: VisualOutput or NonChestImageError (re-raised)
    A2-->>P: TextOutput
    opt image-only mode
        P->>A2: run(fallback_reports = A1 reports)
    end
    P->>P: clean_findings_list(set(findings + key_findings))
    P->>A3: run(findings)
    A3-->>P: KnowledgeOutput (entities cleaned)
    P->>A4: run(V, T, K)
    A4-->>P: structured dict, FaithfulnessResult
    P->>G: validate_medical_output(impression)
    P->>M: log metrics + JSON artifact
    P-->>U: PipelineResult
```

**Reading it top to bottom:** the caller asks the Pipeline to run. Input is checked, MLflow starts, Agents 1 and 2 run at the same time in background threads, and the results come back. In image-only mode, Agent 2 runs a second time with Agent 1's reports. Sentences are deduplicated and cleaned, then Agent 3 runs, then Agent 4. The output is checked, logged, and returned.

**Error behaviour [VERIFIED, `pipeline.py`]:**
- Agent load failure → that agent is set to `None` and the pipeline continues without it.
- Agent 1 `NonChestImageError` → re-raised (stops the run).
- Any other Agent 1 error → printed, and the run continues without visual evidence.
- Agent 2 error → `RuntimeError` (stops the run).

## F. LLM report generation — `agent4_summarize/summarize_agent.py`

**`_build_evidence(v, t, k)`** builds a text block:
```
VISUAL: Similar X-ray findings:
<visual report 1>
<visual report 2>
TEXT: Reranked similar reports:
<reranked 1>
<reranked 2>
<reranked 3>
RADLEX CONCEPTS:
<concept, concept, ...>
```
plus `entities` = the first 10 extracted entities, plus `labels` = `format_labels_for_prompt(detect_labels(evidence + entities))`.

**Note:** the user's own findings text is **not** put in the prompt. It is used only as the search query. The LLM writes only from *other patients'* retrieved reports. Raw `XXXX` tokens can also reach the prompt, because `clean_report_text` is imported in `pipeline.py` but never applied to the evidence reports.

**Prompt instructions [VERIFIED, `_PROMPT_TEMPLATE`]:** "You are a radiologist writing a clinical report… Write 2-4 sentences… You MUST use the exact condition names from DETECTED CONDITIONS… Lead with the most critical finding… Base ONLY on evidence provided… plain_english: … avoid ALL medical abbreviations and jargon…" followed by the auto-generated JSON format instructions.

**LLM configuration:** `ChatGroq(model="llama-3.1-8b-instant", temperature=0, max_tokens=1024)`. The chain is `prompt | llm | JsonOutputParser`.
- **Temperature 0** = greedy decoding (always pick the most probable token). This greatly reduces run-to-run variation, but hosted inference is not *guaranteed* to be byte-identical.
- **`GROQ_SEED = 42` is defined in `config.py` but never passed to `ChatGroq`.** [VERIFIED by grep] So the seed is not used.

**Fallback:** if the primary chain throws (API error, invalid JSON, or missing `impression`), wait 1 second and try `llama-3.3-70b-versatile`. If both fail, return `impression = "GENERATION_FAILED"`, `confidence = "LOW"`, `evidence_source = "ERROR"`, and faithfulness = `None`.

**Retrieval model vs generation model:** the retrieval models (BiomedCLIP, CXR-BERT, MiniLM, cross-encoder) only *score and find*. Llama *writes*. If the wrong evidence is retrieved, Llama will write a fluent report about the wrong evidence.

```mermaid
flowchart TB
    V["VisualOutput<br/>top-2 reports"] --> B["_build_evidence"]
    T["TextOutput<br/>top-3 reranked"] --> B
    K["KnowledgeOutput<br/>concepts + 10 entities"] --> B
    B --> L["detect_labels +<br/>format_labels_for_prompt"]
    B --> PR["PromptTemplate"]
    L --> PR
    S["RadiologyImpression schema<br/>-> format instructions"] --> PR
    PR --> LLM1["Llama-3.1-8B<br/>temp 0, 1024 tokens"]
    LLM1 -->|ok| JP["JsonOutputParser -> dict"]
    LLM1 -->|error / bad JSON| LLM2["Llama-3.3-70B"] --> JP
    LLM2 -->|error| GF["GENERATION_FAILED dict"]
    JP --> CHK["has 'impression'?<br/>fill plain_english default"]
    CHK --> FC["FaithfulnessChecker.check"]
```

**Top to bottom:** evidence from the three agents is formatted, labels are computed, and the schema becomes instructions. All of these fill the prompt. The 8B model answers; if that fails, the 70B model answers; if both fail, a safe failure object is returned. A good answer is parsed into a dict, checked for the `impression` key, and scored for faithfulness.

## G. Structured output and validation

**Schema (`RadiologyImpression`, Pydantic `BaseModel`):**

| Field | Type | Description given to the LLM |
|---|---|---|
| `impression` | str | 3–5 sentence clinical impression (the prompt says 2–4: a small inconsistency) |
| `plain_english` | str | Patient-friendly explanation |
| `key_findings` | List[str] | Bullet list of findings |
| `confidence` | str | "HIGH, MEDIUM, or LOW based on evidence quality" |
| `evidence_source` | str | "DIRECT_REPORT, IMAGE_RETRIEVAL, or BOTH" |

**Real output example (from `evaluation/results/run_004a849e.json`):**
```json
{
  "impression": "No focal airspace consolidation, pneumothorax, or pleural effusion is identified. Mild degenerative changes of the thoracic spine are noted. The lungs are clear and free of any focal infiltrates. Surgical clips are seen in the right upper quadrant.",
  "plain_english": "There are no signs of pneumonia or infection in the lungs. ...",
  "key_findings": ["No focal airspace consolidation", "No pneumothorax", "No pleural effusion",
                   "Mild degenerative changes of the thoracic spine", "Surgical clips in the right upper quadrant"],
  "confidence": "HIGH",
  "evidence_source": "BOTH"
}
```

**What is actually validated [VERIFIED]:**
- `JsonOutputParser(pydantic_object=RadiologyImpression)` uses the schema to **write the format instructions** and parses the response as JSON. It returns a plain `dict`. It does **not** enforce types or required fields.
- The code then checks only that `"impression"` exists, and fills `plain_english` with a default if it is missing.
- `confidence` and `evidence_source` are **the LLM's self-report**, not computed values. In the 165 evaluated cases, confidence was HIGH in 160 and MEDIUM in 5. It is not calibrated.

**To make it strict:** use `PydanticOutputParser` or `llm.with_structured_output(RadiologyImpression)`, with `Literal["HIGH","MEDIUM","LOW"]` types.

## H. Evidence-based abstention — what is really implemented

**What is abstention?** The system *chooses not to answer* rather than give a possibly-wrong answer. A "no answer" here is deliberate.

**Why it matters in medicine:** an "I don't know, please ask a human" is safer than a confident mistake.

**Abstention vs failed prediction:** abstention is a *designed, reasoned* refusal (for example, "similarity too low"). A failure is an *accident* (API timeout, crash). The user sees "no answer" in both cases, but they mean different things, and a good system logs which one happened.

**What this codebase actually has:**

| Mechanism | Trigger | Evidence-based? | Effect | File |
|---|---|---|---|---|
| Chest-X-ray gate | Mean of top-3 image similarities < **0.60** | **Yes**: based on retrieval similarity | Run stops, `NonChestImageError`, user told to upload a chest X-ray | `shared/image_validator.py` |
| Input medical guard | Groq LLM says "NO", or the keyword ratio is < 5% (fallback) | No: it is content filtering | `NonMedicalInputError`; CLI lets you retry 3 times | `shared/medical_validator.py` |
| Output guard | Generated impression fails the keyword check | No | `NonMedicalOutputError`, output suppressed | same |
| Generation failure | Both LLMs fail | No: this is an error path | `GENERATION_FAILED` returned | `summarize_agent.py` |
| Hedging labels | Label score between 0.35 and 0.55 | Partly (rule-based on evidence text) | LLM told to say "possible" | `label_detector.py` |
| Faithfulness flag | Combined score ≤ 0.5 or "CONTRADICTION" | Yes, but **not enforced**, and the contradiction check is buggy | Only reported | `faithfulness.py` |

**Not implemented:** a per-case "is the retrieved evidence strong enough to write a report?" check (for example, "if the best text-retrieval or reranker score is below X, abstain"). There is also no instruction in the prompt telling the LLM to refuse when evidence is insufficient.

```mermaid
flowchart TD
    S([Start run]) --> Q1{Report text given?}
    Q1 -- yes --> V1{Input guard:<br/>LLM says medical?}
    V1 -- NO --> X1[["Refuse: NonMedicalInputError<br/>(CLI retry up to 3)"]]
    V1 -- API unavailable --> KW{Keyword ratio >= 5%<br/>and no off-topic phrase?}
    KW -- no --> X1
    KW -- yes --> A
    V1 -- YES --> A
    Q1 -- no --> A[Run agents]
    A --> Q2{Image given?}
    Q2 -- yes --> V2{"Mean top-3 BiomedCLIP<br/>similarity >= 0.60?"}
    V2 -- no --> X2[["Refuse: NonChestImageError"]]
    V2 -- yes --> GEN
    Q2 -- no --> GEN[Agent 3 + Agent 4 generate]
    GEN --> Q3{LLM 8B or 70B<br/>returned valid JSON?}
    Q3 -- no --> X3[["GENERATION_FAILED"]]
    Q3 -- yes --> V3{Output guard:<br/>impression looks medical?}
    V3 -- no --> X4[["Suppress: NonMedicalOutputError"]]
    V3 -- yes --> R([Return report + faithfulness score<br/>NOT blocked if unfaithful])
```

**Top to bottom:** text is checked first (LLM, then keywords as a backup). The image is checked by similarity. Generation can fail safely. The output is checked for medical vocabulary. Faithfulness is attached but never blocks the result.

**Two examples:**
1. **Brain MRI uploaded:** its embedding is far from every chest X-ray (the code comments say ≈0.42 average, but this number was not measured in saved logs: **[UNABLE TO VERIFY]**). Since that is below 0.60, the system refuses with "IMAGE TYPE ERROR".
2. **Text "tell me about Iran":** the input guard LLM answers NO → `NonMedicalInputError` → the CLI asks for new text.

**Never claim** that abstention guarantees safety. It removes some obvious bad inputs and outputs. It does not verify clinical correctness.

### The label detector (important flaw)

`_score_one_label()` gives `1/len(keywords)` per matched keyword, and checks only the *first* occurrence of each keyword. A label needs ≥ 0.35 for POSSIBLE and ≥ 0.55 for CONFIRMED. Most labels have 4–9 keywords, so **one clear mention scores only 0.11–0.25 → NOT DETECTED.** If nothing is detected, "No Finding" is forced to CONFIRMED.

**Verified by running the code:**

| Input | Detector output given to the LLM |
|---|---|
| "Cardiomegaly." | `CONFIRMED: No Finding` |
| "Large right pneumothorax." | `CONFIRMED: No Finding` |
| "Bilateral pleural effusion present. Cardiomegaly noted. Consolidation … pneumonia." | `CONFIRMED: None`, `POSSIBLE: Pleural Effusion` |

The prompt then says "You MUST use the exact condition names from DETECTED CONDITIONS" and "Do NOT mention NOT DETECTED conditions". This **pushes the LLM toward "normal"** and away from real findings. It is one plausible reason why most generated impressions read as normal studies. Fixing it (for example, any non-negated hit = CONFIRMED) and re-evaluating is the highest-value next step.

The 80-character negation window also misfires: in "No pneumothorax. Cardiomegaly is present.", the "no " before "pneumothorax" sits inside the window before "cardiomegaly", which cancels that finding as well.

---

# PART 6: KEY INSIGHTS FROM THE PROJECT

| # | Insight | What was observed | Why it matters | Evidence type |
|---|---|---|---|---|
| 1 | **Retrieval quality limits report quality** | The LLM only sees retrieved text, never the image. Saved runs show it closely copies phrases from retrieved reports | If retrieval brings the wrong cases, the report is wrong but fluent | Design + observed in run JSONs |
| 2 | **Chest X-rays look alike to embeddings** | Top-10 visual similarities sit in a very narrow band (e.g. 0.954–0.965 in `run_ed33d7d9`) | Image similarity separates "chest vs non-chest" well, but separates "normal vs abnormal chest" weakly. This motivates adding text retrieval | Observed |
| 3 | **Irrelevant or empty evidence leaks into prompts** | Empty visual reports, `XXXX` tokens, and odd RadLex matches (e.g. "degenerative brain disorder", "male", German "Osteolyse") appear in saved runs | Noise in the evidence = noise in the output | Observed in run files |
| 4 | **Reranking is a sensible precision step** | Cross-encoder reorders 20 → 5 | Better top-3 evidence for the prompt | **Design rationale only** — no with/without comparison was run |
| 5 | **Structured output makes systems integrable** | 165/165 successful runs had all 5 fields; the web UI reads the fields directly | Downstream code and UI can depend on fields | Observed |
| 6 | **Rule-based helpers can quietly harm the LLM** | The label detector marks real findings as "No Finding" (verified test) | A "safety" layer can bias toward false negatives, which is the most dangerous error type in medicine | **Verified by running the code** |
| 7 | **Self-reported confidence is not a measurement** | Confidence HIGH in 160/165 | LLM confidence ≠ calibrated probability | Observed |
| 8 | **Evaluation metrics can mislead** | ROUGE-1 0.12 (low) vs BERTScore 0.78 (looks fine) vs ClinicalBERT 0.89 (looks great) on the *same* outputs | Raw embedding-similarity metrics are compressed into a high range. They need baselines | Observed |
| 9 | **Bugs hide inside metrics** | 6 cases had overall NLI = "contradiction" and 48 sentences were "contradiction", yet 0 were flagged (case mismatch) | Always sanity-check metrics against raw examples | **Verified** in `run_*.json` |
| 10 | **Data splits need to respect groups** | 38 studies are in both index and test | Leakage can inflate results | **Verified** |
| 11 | **What the system can't establish** | No clinician review, no baseline, no ablation, failure reasons not logged | Results describe text similarity, not diagnostic accuracy | — |

---

# PART 7: EVALUATION AND QUANTIFIABLE EVIDENCE

## 7.1 How evaluation runs (`evaluation/evaluate.py → run_evaluation()`)

```mermaid
flowchart TB
    T["test_set.csv<br/>first 200 rows"] --> L{for each row}
    L --> IN["image = data/images/ID.png<br/>report_text = that case's findings<br/>gold = that case's impression"]
    IN --> P["Pipeline.run()"]
    P -- exception --> F["failed += 1<br/>(reason only printed)"]
    P -- ok --> S["ROUGE-1, ROUGE-L (pred vs gold)<br/>ClinicalBERT cosine (pred vs gold)<br/>faith_score, is_faithful"]
    S --> AGG["After loop: BERTScore P/R/F1<br/>(distilbert-base-uncased)"]
    AGG --> OUT["scores.json, summary.json<br/>MLflow metrics + artifact"]
```

**Top to bottom:** each test row runs through the full pipeline. Successful predictions are compared with the real impression. Failures are counted but their reasons are not stored. At the end, BERTScore is computed for all predictions, and the averages are saved and logged.

## 7.2 Verification of your previously reported figures

| Reported | Verified value | Source | Status |
|---|---|---|---|
| Held-out cases: 165 | `total_evaluated: 165` of 200 attempted (`failed_cases: 35`) | `evaluation/results/summary.json`; MLflow run `valuable-grub-190` | **VERIFIED.** Say "165 successfully evaluated out of 200 attempted held-out cases" |
| BERTScore F1: 0.78 | **0.7752** (P 0.7531, R 0.8001) | same | **VERIFIED** (rounded) |
| Faithfulness: 0.81 | **0.8057** (mean combined score) | same | **VERIFIED value**, but see the metric caveats below |
| Abstention rate: 17.5% | 35 / 200 = **17.5%** of attempted cases raised an exception | same | **The number is verified, but the label is not.** These are *failures with unrecorded reasons*, not confirmed abstentions |

**Run history (MLflow, `radiology_rag_evaluation`):** earlier full 200-case runs had **0 failures** (BERTScore F1 0.773 and 0.7733; faithfulness 0.8148 and 0.7992). Smaller runs (19–20 cases) gave F1 0.768–0.787. The final run (`valuable-grub-190`, March 2026) is the one with 35 failures. So the metric is **stable across runs**, but the failures appeared only in the last run, which suggests something run-specific (API rate limits, the Groq-based input guard, etc.). This is **[UNABLE TO VERIFY]** because reasons were only printed to the console.

**What the 35 failed rows look like [VERIFIED by aligning `scores.json` with `test_set.csv`]:** all 35 had an image on disk; 30 had normal-looking medical findings text; 5 were image-only. For example, row 1: *"The cardiomediastinal silhouette is within normal limits. Lungs are clear…"* This is clearly medical text, so if it was refused by the input guard, that would be a **false refusal**, not good abstention.

## 7.3 BERTScore

**What is it?** BERTScore compares two texts by meaning, using contextual word embeddings.

**How does it work?**
1. Embed every token of the prediction and every token of the reference with a BERT-type model (here `distilbert-base-uncased`).
2. For each token, find its most similar token on the other side (cosine).
3. **Precision (P)** = average best-match score for *prediction* tokens: "is what I wrote found in the reference?"
4. **Recall (R)** = average best-match score for *reference* tokens: "did I cover what the reference says?"
5. **F1** = `2·P·R / (P + R)`, the harmonic mean, which is high only if both are high.

**Our numbers:** P = 0.7531, R = 0.8001, F1 = 0.7752. Recall > precision makes sense here: predictions are long (4 sentences) and references are often short ("No acute cardiopulmonary abnormality."), so the reference content is mostly covered, but much of the prediction has no counterpart in the reference.

**What 0.78 means:** generated impressions are moderately close in meaning to the radiologist's impressions.

**What it does NOT prove:**
- Raw BERTScore (no `rescale_with_baseline`) sits in a compressed high range, so even unrelated English sentences often score well above 0.5. Without a baseline (for example, "always output 'No acute cardiopulmonary abnormality'"), 0.78 cannot be called "good".
- It barely punishes negation: "effusion" vs "no effusion" score very similarly.
- It is not clinical accuracy.

**Interview line:** "BERTScore F1 was 0.775 with DistilBERT. It tells me the outputs are semantically close to the reference impressions, but it isn't clinical accuracy, and I'd add a trivial-baseline comparison to interpret it properly."

## 7.4 Faithfulness

**What it means in this project:** "How well is the generated impression supported by the *retrieved evidence* text?" It is **not** compared with the truth and **not** with the image.

**How it is calculated (`faithfulness.py → check()`):**
1. **NLI** (Natural Language Inference) model: given a premise (evidence, first 400 characters) and a hypothesis (impression, first 200 characters), predict entailment / neutral / contradiction with a confidence.
2. `nli_numeric` = that confidence, **unless** the label equals `"CONTRADICTION"`, in which case it is `1 − confidence`.
3. `entity_score` = cosine similarity of ClinicalBERT embeddings (impression vs evidence). Despite the name, this is not entity overlap.
4. `combined = 0.6 × nli_numeric + 0.4 × entity_score`.
5. `is_faithful = label != "CONTRADICTION" and combined > 0.5`.

**The bug [VERIFIED]:** the NLI model returns **lowercase** labels (`"contradiction"`, `"entailment"`, `"neutral"`; visible in every run JSON). The code compares to uppercase `"CONTRADICTION"`, so the contradiction branch **never fires**. Consequences:
- A confident contradiction (e.g. 0.9) adds +0.54 to the score as if it were support.
- `flagged_sentences` is always empty: 48 sentence-level contradictions in the 165 runs, 0 flagged.
- 6 cases with an overall "contradiction" label were still `is_faithful = True`.
- `faithful_pct = 100%` is **an artefact of the bug**.

Also, "neutral" (neither supported nor contradicted) counts as full support, and the overall check uses only the first 400/200 characters.

**What 0.81 indicates:** a *combination of NLI confidence and embedding similarity* averaged 0.81. It is a weak consistency proxy, not a hallucination rate. **Do not say "81% of statements are faithful"** or "no hallucinations".

**Fix:** compare `label.lower() == "contradiction"`; score `P(entailment)` from the probability vector rather than the top-label confidence; check per sentence against each evidence report; enforce a threshold.

## 7.5 Abstention rate

**Formula:**
`Abstention Rate = (Number of abstained cases ÷ Total evaluated cases) × 100`
- *Number of abstained cases* = cases where the system deliberately gave no answer.
- *Total evaluated cases* = all cases attempted.

**With the recorded numbers:** 35 ÷ 200 × 100 = **17.5%**. These are **actual recorded counts** (`failed_cases = 35`, `total_evaluated = 165`; 165 + 35 = 200).

**Approximate count if someone wrongly uses 165 as the denominator:** 0.175 × 165 ≈ 29 cases. That is wrong for this project; the real count is 35 of 200.

**Why it is not really "abstention":** the evaluation loop catches *every* exception the same way (`except Exception: failed += 1`). Guard refusals, API errors, and code errors are counted together, and no reason is saved.

**Why high or low isn't automatically good:** 0% could mean the system answers even when it shouldn't. 50% could mean it is useless. A good abstention rate is judged together with the accuracy *of the answered cases* (a risk–coverage curve).

**How to say it honestly:** "17.5% of the 200 held-out cases (35) didn't produce an output. The pipeline is designed to stop rather than answer when its guards fail, but in that run I didn't log the failure reason, so I can't separate deliberate refusals from API errors. Logging that is the first thing I'd fix."

## 7.6 ROUGE

**What is it?** ROUGE (Recall-Oriented Understudy for Gisting Evaluation) counts shared words between prediction and reference.
- **ROUGE-1:** overlap of single words.
- **ROUGE-2:** overlap of word pairs. **[NOT IMPLEMENTED]** (only `rouge1` and `rougeL` are computed).
- **ROUGE-L:** longest common subsequence (shared words in the same order, gaps allowed).

**Measured [VERIFIED]:** ROUGE-1 F = **0.1223**, ROUGE-L F = **0.0984** (with stemming).

**Why so low:** references are short and use different wording. For example, the reference "No acute cardiopulmonary abnormality." vs the prediction "No focal airspace consolidation, pleural effusion, or pneumothorax is identified…". These mean nearly the same but share few words. `extractive_boost.py` was written to improve ROUGE, but it is marked "ignoring this due to decreasing the overall score" and is **not used**.

## 7.7 Other recorded numbers

- ClinicalBERT similarity (pred vs gold): **0.8936**. Bio_ClinicalBERT loaded as a SentenceTransformer uses mean pooling and was not trained for sentence similarity, so values are compressed high. Interpret only relatively.
- Avg time per case: **22.0 s** (median 14.6 s, max 1,036.96 s; an outlier, likely API waiting: **[UNABLE TO VERIFY]**).
- Avg entities per case: **14.98** (capped at 15 by code).
- Generated `confidence`: HIGH 160, MEDIUM 5 (self-reported).

## 7.8 Final evaluation table

| Metric | Result | What it measures | Interpretation |
|---|---|---|---|
| Cases attempted | 200 | First 200 test rows | Held-out by image id; 38 studies overlap at uid level across the full split |
| Cases completed | 165 | Successful pipeline runs | 82.5% completion |
| Failed / "abstained" | 35 (17.5%) | Any exception | Reasons not logged; not proven abstentions |
| BERTScore P / R / F1 | 0.753 / 0.800 / **0.775** | Token-embedding semantic overlap with reference | Moderate; needs a baseline |
| ROUGE-1 F | 0.122 | Word overlap | Low; wording differs from short references |
| ROUGE-L F | 0.098 | In-order word overlap | Low |
| ROUGE-2 | Not implemented | — | — |
| ClinicalBERT cosine | 0.894 | Embedding similarity with reference | Compressed high range; relative use only |
| Faithfulness (combined) | **0.806** | 0.6·NLI conf + 0.4·cosine vs *retrieved evidence* | Proxy; contradiction bug inflates it |
| Faithful cases | 100% | `is_faithful` flag | Artefact of the bug, do not quote |
| Avg latency | 22.0 s | Wall time per case | Dominated by API calls (assumption) |

---

# PART 8: BUSINESS IMPACT AND PRACTICAL VALUE

## 8.1 Measured project outcomes (what you can state as fact)

- A working end-to-end multimodal RAG prototype (CLI + Flask web UI) over 3,035 indexed X-rays, 2,642 reports, and 39,753 RadLex terms.
- On 200 held-out test cases: 165 completed, BERTScore F1 0.775, faithfulness proxy 0.806, ROUGE-1 0.122, about 22 s average per case.
- Every run is reproducibly logged in MLflow, with per-case JSON artifacts.
- Guards reject non-chest images and non-medical text (behaviour verified in code; rejection accuracy **not measured**).

## 8.2 Potential operational benefits (not measured; label them as potential)

1. **Draft generation:** a radiologist could start from a drafted impression instead of a blank page.
2. **Reference lookup:** showing similar past cases and their reports can help a reviewer.
3. **Patient communication:** the `plain_english` field could support patient-friendly summaries.
4. **Consistency:** a fixed schema and standard vocabulary (RadLex) could reduce wording variability.
5. **Triage of inputs:** guards keep the system on-topic.

## 8.3 What would be required before any clinical use

- Fix the label detector, the faithfulness bug, and the group-level data split; then re-evaluate.
- Clinical-accuracy metrics (for example, CheXpert-label F1 or RadGraph F1) and **radiologist review**.
- Baselines and ablations (no retrieval, image-only, text-only, no reranker).
- Measured false-refusal and false-acceptance rates for the guards.
- Calibrated confidence and enforced abstention.
- Bias and subgroup analysis; external validation on other hospitals' data.
- Privacy: the LLM is an external API, so patient data would leave the hospital. That needs on-premise models or compliant agreements.
- Regulatory process (medical device software) and prospective studies.

## 8.4 How to talk about impact honestly in an interview

> "I didn't measure time saved or diagnostic accuracy, so I don't claim them. What I can show is a working, logged pipeline with semantic similarity of 0.78 BERTScore to radiologist impressions on held-out data. I also found and can explain its failure modes. The potential value is draft generation and evidence lookup, but that would need clinical validation."

**Never invent** percentages for time saved, cost reduction, or accuracy improvement.

---

# PART 9: LIMITATIONS AND FUTURE IMPROVEMENTS

| # | Limitation | Why it exists | Effect | Improvement |
|---|---|---|---|---|
| 1 | **Label detector rarely confirms findings** | 1/N score per keyword; one mention gives < 0.35 | Prompt says "No Finding", so the LLM is biased toward normal reports (false negatives) | Count any non-negated mention as positive; use a negation tool (NegEx/CheXbert); re-evaluate |
| 2 | **Faithfulness contradiction bug** | Case-sensitive label comparison | Contradictions counted as support; 100% faithful artefact | `.lower()`; use P(entailment); enforce threshold |
| 3 | **Faithfulness not enforced** | Only reported | Unfaithful outputs still shown | Abstain or regenerate when score is below a threshold |
| 4 | **No real evidence-sufficiency abstention** | Not designed | System always writes something if guards pass | Abstain on low reranker / retrieval scores; prompt "say insufficient evidence" |
| 5 | **Failure reasons not logged** | `except Exception: failed += 1` | Can't separate refusals from errors | Log exception type per case to `scores.json` and MLflow |
| 6 | **Patient-level leakage** (38 studies) | Split per image, not per uid | Possibly optimistic retrieval | `GroupShuffleSplit` by uid |
| 7 | **LLM never sees the image** | Text-only LLM | Report reflects neighbours, not this image | Vision-language model, or classifier-derived labels from the image |
| 8 | **Image embeddings poorly separate pathology** | General biomedical CLIP; chest X-rays look alike | Visual neighbours ≈ "any chest X-ray" | Chest-specific encoders (e.g. BioViL-T, CheXzero), fine-tuning, or label-filtered retrieval |
| 9 | **Reranker is not medical** | MS MARCO training | Negation and laterality are not well understood | Medical cross-encoder; fine-tune on report pairs |
| 10 | **RadLex matching is noisy** | General MiniLM; unfiltered (`is_radiology` flag unused); no score threshold | Odd concepts in the prompt ("male", "Exam Opened") | SapBERT, filter to radiology terms, minimum similarity |
| 11 | **`XXXX` tokens and empty reports in the prompt** | `clean_report_text` imported but unused; empty findings kept in image index | Noise | Clean evidence; skip empty reports |
| 12 | **Non-deterministic set ordering** | `list(set(...))[:N]` | Different prompts between runs | `sorted()` or `dict.fromkeys()` to keep order |
| 13 | **Seed not passed** | `GROQ_SEED` unused | Less reproducible | Pass `model_kwargs={"seed": 42}` |
| 14 | **Pydantic not enforced** | `JsonOutputParser` only | Wrong types possible | `with_structured_output` / `PydanticOutputParser` |
| 15 | **Metrics are lexical/semantic, not clinical** | Choice of metrics | Can't claim accuracy | CheXbert-label F1, RadGraph F1, radiologist review |
| 16 | **No baselines/ablations** | Not run | Can't attribute gains to retrieval, reranker, or agents | Run ablations; trivial "normal" baseline |
| 17 | **Small, single-hospital dataset; mostly normal** | IU X-ray | Limited generalisation | External datasets (MIMIC-CXR, CheXpert, PadChest) |
| 18 | **External API dependency** | Groq hosting | Latency (22 s avg, 1,037 s max), rate limits, privacy | Local model (e.g. quantised Llama) |
| 19 | **Thresholds not tuned on data** | 0.60 gate and 0.35/0.55 from observation | Unknown false-refusal rate | Tune on a labelled validation set; report ROC |
| 20 | **Synthetic figures** | `graphs/` Fig09 (component error mix) and Fig10 (Recall@K) use *synthetic priors* (stated in their captions) | Could be mistaken for results | Never present these as measured; replace with real data |
| 21 | **Dependency drift** | `open_clip`, `flask` missing from requirements; `hi-ml-multimodal` unused | Setup issues | Update requirements.txt |

**Implemented improvements (already in code, per comments):** temperature 0.1 → 0; max tokens 400 → 1024; three-tier label status with a negation window; median-of-3 consensus scoring; score cache; primary/fallback model switching; `XXXX` cleaning of findings and entities; input/output guards; chest-X-ray gate.

**Proposed (not done):** everything in the "Improvement" column above.

---

# PART 10: END-TO-END EXECUTION WALKTHROUGH

**Running example (hypothetical):** A frontal chest X-ray `case.png` with findings text: *"Heart size is enlarged. Small bilateral pleural effusions. No pneumothorax."* Command:
`python main.py --image data/images/case.png --report "Heart size is enlarged. Small bilateral pleural effusions. No pneumothorax."`

| Stage | What happens (code) | What the system knows | What it does NOT know | Next |
|---|---|---|---|---|
| 0. Startup | `main.py` checks the file exists → `Pipeline()` loads 4 agents + MLflow | Models and indexes are ready | Anything about the patient | `pipe.run()` |
| 1. Input guard | `validate_medical_input(text)` → Groq says YES | Text is medical | Whether it is *correct* | Start MLflow run |
| 2. Image processing | Agent 1: RGB → preprocess → `[1,3,224,224]` tensor | Pixels in model format | Any diagnosis | Embed |
| 3. Image embedding | `encode_image` → 512 numbers → normalise | A "fingerprint" of this X-ray | Which features are abnormal | FAISS search |
| 4. Visual retrieval + gate | Top-10 neighbours, scores ≈ 0.95; mean top-3 ≥ 0.60 → pass | 10 similar past X-rays and their findings (some may be empty) | Whether the neighbours share *this* patient's findings | In parallel: |
| 5. Text retrieval | Agent 2: CXR-BERT [CLS] → FAISS top-20 reports | 20 reports with similar wording | Which are truly relevant | Rerank |
| 6. Reranking | Cross-encoder scores 20 pairs → top-5 | Best-matching reports, e.g. "Cardiomegaly with small bilateral effusions." | Negation errors may remain | Collect findings |
| 7. Aggregation + cleaning | Merge sentences from 1 + 2 → `set` → remove `XXXX` | ~20 candidate sentences | — | Agent 3 |
| 8. Knowledge grounding | scispaCy → e.g. "cardiomegaly", "pleural effusions" → RadLex nearest terms (up to 15 entities) | Standard terms | Whether mappings are sensible | Agent 4 |
| 9. Label detection | `detect_labels(evidence + entities)`. **Likely result:** Cardiomegaly gets one keyword hit = 0.25 → NOT DETECTED; Pleural Effusion with "pleural effusion" + "effusion" = 0.5 → POSSIBLE | A label block for the prompt | — this is where real findings can be downgraded | Build prompt |
| 10. LLM generation | Prompt → Llama-3.1-8B (temp 0) → JSON | Draft impression | The image itself | Parse |
| 11. Validation | `JsonOutputParser` → dict; check `impression`; fill `plain_english` default | Structured fields | Whether field types are valid | Faithfulness |
| 12. Faithfulness | NLI + ClinicalBERT vs evidence → e.g. combined 0.8 | A consistency proxy | True correctness | Output guard |
| 13. Output guard | Keyword check on impression → pass | Output looks medical | — | Save |
| 14. Return + log | `PipelineResult` → `evaluation/results/run_xxxxxxxx.json`; MLflow metrics | Everything above | — | CLI prints IMPRESSION, Faithful, Entities, RadLex concepts, Time, plain-English box |
| 15. (Evaluation only) | `evaluate.py` compares `summary` with the gold impression → ROUGE, ClinicalBERT, later BERTScore | Similarity to radiologist's impression | Clinical correctness | `scores.json`, `summary.json` |

**What the output might look like (illustrative, not a real run):** "Possible small bilateral pleural effusions. No pneumothorax is identified. The cardiomediastinal silhouette…". Notice that the cardiomegaly in the input might be under-reported because of Stage 9. This is a great "what I would fix" story for interviews.

---

# PART 11: MY PERSONAL CONTRIBUTION

**Repository evidence:** a single git commit, `78690cb` "final year project", authored by `Deepakk200`. There is no history showing who wrote which file. `app.py` contains a local path to your own machine, and comments like "CHANGES FROM ORIGINAL" show iteration. **[NEEDS YOUR CONFIRMATION]** for every item below.

| Category | Component | Defensible statement |
|---|---|---|
| **Personally implemented (confirm)** | Orchestrator with async parallel agents and MLflow logging (`orchestrator/pipeline.py`) | "I designed the pipeline that runs image and text retrieval in parallel and logs every run." |
| | Four agent classes and their data contracts (`agent*/`, `shared/data_format.py`) | "I split the system into four specialised components with typed outputs." |
| | Index-building scripts (3 FAISS indexes) | "I built and sanity-checked the image, report, and RadLex vector indexes." |
| | Data preparation and split (`scripts/prepare_*.py`) | "I joined reports to frontal images, cleaned empty rows, and made an 80/20 split." |
| | Guards: chest-X-ray gate, medical input/output validator, `XXXX` cleaner | "I added safety checks for off-topic images and text." |
| | Label detector, prompt design, fallback model logic | "I designed the prompt and a rule-based CheXpert label layer." (Also know its flaw.) |
| | Faithfulness checker and evaluation script | "I implemented an NLI-plus-similarity faithfulness score and an evaluation harness with ROUGE, BERTScore, and MLflow." |
| | Flask web app + chat endpoint | "I built a web demo with a chest-X-ray-only Q&A assistant." |
| **Integrated / configured** | BiomedCLIP, CXR-BERT, cross-encoder, MiniLM, scispaCy, NLI model, ClinicalBERT, Llama via Groq, LangChain | "I selected and integrated these pretrained models; I did not train them." |
| **Pretrained models** | All of the above | "Pretrained by Microsoft, Meta, Allen AI, sentence-transformers authors, etc." |
| **External tools/libraries** | FAISS, PyTorch, Transformers, MLflow, Flask, rouge-score, bert-score, Groq API | Used as libraries |
| **External data** | IU chest X-ray dataset, RadLex | Public resources |
| **Unclear ownership** | `graphs/_build_paper_nb.py`, `_append_error_robustness_cells.py`, `paper_figures.ipynb` (generated-looking helper scripts; some figures are synthetic) | Confirm whether you wrote these, and never present synthetic figures as results |
| | Whether any code came from a template, tutorial, teammate, or AI assistant | Be ready to answer this honestly if asked |

**System builder vs model developer:** you built a *system*: architecture, data pipeline, retrieval, orchestration, prompting, guards, evaluation, and UI. You did **not** develop foundation models. Both are real skills. Say: "My contribution is the end-to-end system and its evaluation, built on pretrained models."

---

# PART 12: MICRON DATA SCIENCE INTERVIEW CONNECTION

**Role context:** Engineer, Data Science at Micron, a highly automated semiconductor manufacturing company using ML, GenAI, and statistics.

**Important:** everything in 12.2 is a *transferable application*. None of it is implemented in this project.

## 12.1 Skill mapping

| In this project | In semiconductor manufacturing |
|---|---|
| Chest X-ray images | Wafer maps, SEM (scanning electron microscope) images, optical inspection images |
| Image embeddings (BiomedCLIP) | Feature vectors of defect images or wafer-map patterns |
| FAISS similarity search over past cases | "Find past wafers or lots with a similar defect signature" |
| Reports attached to retrieved images | Past root-cause notes, 8D reports, and maintenance logs attached to similar cases |
| Cross-encoder reranking | Prioritising the most relevant historical cases for an engineer |
| RadLex term grounding | Mapping free-text tool/fab logs to a standard defect or equipment taxonomy |
| Out-of-distribution gate (similarity < 0.60) | Flagging a "never seen before" defect pattern for human review |
| Abstention / guards | Low-confidence predictions routed to an engineer instead of auto-disposition |
| Group-aware splitting (the leakage lesson) | Splitting by **lot / wafer / tool** to avoid leakage between near-identical dies |
| Faithfulness / metric sanity checks | Validating models against held-out lots; checking metrics against raw examples |
| MLflow tracking | Experiment tracking and model versioning for yield models |
| LLM with structured JSON output | GenAI summarising excursions into a fixed report template |

## 12.2 Two realistic examples (transferable, not implemented)

**1. Image-based wafer defect detection.** Embed wafer-map or SEM images (a CNN or a vision foundation model) → classify defect patterns (center, edge-ring, scratch, donut) → for new patterns, retrieve the 10 most similar historical wafers and their root-cause notes → abstain and escalate when similarity is low (a new defect type). Evaluate with precision/recall per class, because missing a real defect (false negative) costs yield, while too many false alarms waste engineering time.

**2. Equipment/process anomaly investigation.** Sensor time series from etch or deposition tools → anomaly score (e.g. isolation forest, autoencoder, statistical process control limits) → when an anomaly fires, retrieve similar past excursions and their maintenance logs → an LLM drafts a structured summary (tool, chamber, parameter, similar past events, suggested checks) **grounded only in retrieved logs** → an engineer confirms. Track experiments in MLflow, and validate on held-out time periods to avoid temporal leakage.

## 12.3 What is relevant vs what you still need to learn

**Relevant now:** embeddings and similarity search, two-stage retrieval, RAG with structured outputs, evaluation design, experiment tracking, error analysis, data-leakage awareness, Python ML engineering.

**To learn:** statistical process control (SPC, control charts), design of experiments (DOE), hypothesis testing and ANOVA, time-series anomaly detection, wafer-map datasets (e.g. WM-811K), class-imbalance techniques, model monitoring and drift detection, SQL at scale, and basic semiconductor process knowledge (lithography, etch, deposition, CMP, yield).

---

# PART 13: INTERVIEW QUESTIONS AND ANSWERS

Format: **A** = answer · **Concept** · **Ex** = example · **Follow-up** · **Avoid** = common wrong answer.

## Level 1 — Project understanding

**Q1. What problem does your project solve?**
**A:** It drafts a structured chest X-ray impression from an image and/or findings text, using similar past cases as evidence, so the output is grounded rather than written from the LLM's memory.
**Concept:** RAG. **Ex:** Upload an X-ray; get an impression plus a patient-friendly explanation.
**Follow-up:** Who is the user? **Avoid:** "It diagnoses diseases."

**Q2. Why use RAG instead of just asking an LLM?**
**A:** A plain LLM writes from general memory and can hallucinate. RAG gives it real, similar reports to base its answer on and makes the output checkable against that evidence.
**Concept:** grounding. **Ex:** an open-book vs a closed-book exam.
**Follow-up:** Did you measure the improvement? (Honest: no baseline yet.) **Avoid:** "RAG removes hallucinations."

**Q3. What dataset did you use?**
**A:** The Indiana University chest X-ray dataset: 3,851 reports and 7,466 images. I kept frontal views, which gave 3,794 usable image–report rows, split into 3,035 for the retrieval index and 759 for testing.
**Concept:** retrieval corpus vs test set. **Ex:** findings = input; impression = reference.
**Follow-up:** Why frontal only? **Avoid:** "I trained on it."

**Q4. Explain your architecture in one breath.**
**A:** An orchestrator runs an image-retrieval agent (BiomedCLIP + FAISS) and a text-retrieval agent (CXR-BERT + FAISS + cross-encoder) in parallel, then a knowledge agent maps terms to RadLex, and a summarisation agent prompts Llama 3.1 8B for JSON and scores faithfulness. Everything is logged in MLflow.
**Follow-up:** Why four agents? **Avoid:** listing libraries without explaining the flow.

**Q5. Are your four agents real "agents"?**
**A:** They are specialised components with clear inputs and outputs, called by an orchestrator in a fixed order. They don't plan or choose tools autonomously, and only Agent 4 uses an LLM.
**Concept:** agent vs module. **Ex:** an assembly line vs a team that decides its own tasks.
**Follow-up:** How would you make them agentic? **Avoid:** claiming they "reason and collaborate".

**Q6. What is the output?**
**A:** JSON with impression, plain_english, key_findings, confidence, and evidence_source, plus a faithfulness score, extracted entities, RadLex concepts, and timing.
**Follow-up:** Is confidence calibrated? (No, it is self-reported.) **Avoid:** "confidence is a probability".

**Q7. What inputs are supported?**
**A:** Image only, text only, or both. In image-only mode, the top-2 visually similar reports become the text query.
**Follow-up:** Weakness of image-only? **Avoid:** "the LLM looks at the image".

**Q8. What is out of scope?**
**A:** Diagnosis, training models, lateral views, other modalities, localisation, and clinical validation.
**Avoid:** overselling.

**Q9. What is the business value?**
**A:** Potentially faster drafting, reference lookup, and patient-friendly explanations. I didn't measure time savings, so I present these as potential benefits.
**Avoid:** invented percentages.

**Q10. What's your strongest result?**
**A:** On 165 of 200 held-out cases, BERTScore F1 was 0.775 against radiologist impressions, stable across several MLflow runs (0.768–0.787). I can also explain what that metric does not prove.
**Avoid:** "81% accurate".

## Level 2 — Python and ML

**Q11. What is an embedding?**
**A:** A vector of numbers representing meaning, where similar items are close together.
**Ex:** "cardiomegaly" ≈ "enlarged heart". **Follow-up:** Dimensions here? (512 / 768 / 384.) **Avoid:** "a compressed image file".

**Q12. Why convert grayscale X-rays to RGB?**
**A:** BiomedCLIP expects 3-channel input, so the gray channel is copied three times.
**Follow-up:** Does it lose information? (No, it only duplicates.) **Avoid:** "to add colour".

**Q13. What does `unsqueeze(0)` do?**
**A:** It adds a batch dimension: `[3,224,224]` → `[1,3,224,224]`.
**Avoid:** "it normalises the image".

**Q14. Why `torch.no_grad()` and `model.eval()`?**
**A:** `no_grad` skips gradient tracking, saving memory and time during inference. `eval()` turns off training behaviours such as dropout so outputs are consistent.
**Follow-up:** What happens without `eval()`? **Avoid:** mixing the two up.

**Q15. Why use the [CLS] token for CXR-BERT?**
**A:** [CLS] is the first-position vector, which BERT-style models use as a sentence summary. It is simple and standard. Mean pooling is an alternative.
**Follow-up:** Which is better? (Depends on the model; test both.) **Avoid:** "CLS means classification so it classifies the report".

**Q16. Why L2-normalise vectors?**
**A:** After normalising to length 1, the inner product equals cosine similarity, so `IndexFlatIP` performs a cosine search.
**Ex:** two same-direction vectors of different lengths → cosine 1. **Avoid:** "normalising improves accuracy" (it changes the metric).

**Q17. Cosine vs L2 distance?**
**A:** Cosine compares direction; L2 compares straight-line distance. For unit vectors, L2² = 2 − 2·cos, so the rankings are identical.
**Avoid:** "they always give different results".

**Q18. Did you train or fine-tune anything?**
**A:** No. All models are pretrained. My work is the system, retrieval, prompting, guards, and evaluation.
**Follow-up:** What would you fine-tune first? (The reranker or the image encoder on report pairs.) **Avoid:** implying training.

**Q19. How do you handle GPU vs CPU?**
**A:** Each agent checks `torch.cuda.is_available()` and moves the model and tensors to that device.
**Avoid:** "it needs a GPU".

**Q20. How is missing data handled?**
**A:** Rows with both findings and impression empty are dropped. Empty findings are excluded from the text index. Missing images are skipped. Test rows without findings run image-only.
**Follow-up:** Side effects? (Empty reports can reach the prompt.)

**Q21. What is tokenisation?**
**A:** Splitting text into sub-word pieces mapped to IDs; here truncated at 512 tokens.
**Ex:** "cardiomegaly" → "cardio", "##megaly".

**Q22. Why run Agents 1 and 2 in parallel? How?**
**A:** They are independent, so running them together saves time. I used `asyncio.gather` with `run_in_executor`, so each blocking model call runs in a thread.
**Follow-up:** Is it truly parallel with the GIL? (PyTorch and FAISS release the GIL in heavy operations, so there is a real overlap; not verified by profiling.) **Avoid:** "asyncio makes CPU code faster".

## Level 3 — RAG and retrieval

**Q23. What is FAISS and why use it?**
**A:** A library for fast vector similarity search. I used exact `IndexFlatIP`, which is fast at my scale, gives a standard save/load format, and can be upgraded to approximate indexes.
**Avoid:** "FAISS is a database like SQL".

**Q24. What is Top-K?**
**A:** Return the K most similar items: 10 images, 20 → 5 reports, 3 RadLex terms.
**Follow-up:** How would you choose K? (Recall@K on labelled data.)

**Q25. Why does first-stage retrieval return irrelevant results?**
**A:** The bi-encoder compresses each document into one vector without seeing the query, so details like negation or left/right can blur.
**Ex:** "no effusion" retrieved for an "effusion" query.

**Q26. What is a cross-encoder and how is it different from a bi-encoder?**
**A:** A bi-encoder embeds query and document separately (fast, precomputable). A cross-encoder reads both together and outputs a relevance score (accurate, slow). So I retrieve 20 with the bi-encoder and rerank them with the cross-encoder.
**Follow-up:** Why not cross-encode everything? (Cost: 2,642 model calls per query.)

**Q27. Is your reranker medical?**
**A:** No. It was trained on MS MARCO web search. That's a limitation; a medical reranker or a fine-tuned one would be better.
**Avoid:** claiming domain specialisation.

**Q28. Did reranking improve results?**
**A:** I didn't run a with/without ablation, so I can't claim a measured gain. The design rationale is higher precision in the top 5.
**Avoid:** inventing numbers.

**Q29. How does the image retrieval connect to text?**
**A:** Each retrieved image's id maps to its findings in `index_set.csv`, so image neighbours bring their reports as evidence.

**Q30. Can you compare image and text embeddings directly?**
**A:** Not here. They come from different models (BiomedCLIP vs CXR-BERT), so their spaces aren't aligned. The two searches are separate.
**Follow-up:** How would you do cross-modal search? (Use BiomedCLIP's own text tower.)

**Q31. What is RadLex and why map to it?**
**A:** A standard radiology vocabulary. Mapping extracted entities to it adds standard terms to the prompt.
**Follow-up:** Quality? (Noisy matches such as "male" or "degenerative brain disorder"; needs filtering and a better model.)

**Q32. How does RAG reduce hallucination, and why not completely?**
**A:** The model sees relevant evidence and is told to use only that. But it can still add, mix, or misread details, and if retrieval is wrong it will be confidently wrong.

**Q33. What is the out-of-distribution gate?**
**A:** If the mean of the top-3 image similarities is below 0.60, the image is rejected as not a chest X-ray. The threshold sits between observed chest (~0.96) and non-chest (~0.42) scores, according to code comments; I didn't systematically measure it.

## Level 4 — Architecture and implementation

**Q34. How do the agents communicate?**
**A:** Through direct method calls that return dataclasses (`VisualOutput`, `TextOutput`, `KnowledgeOutput`), assembled into a `PipelineResult`. There is no message bus or shared state.

**Q35. What happens if an agent fails?**
**A:** If it fails to load, it is skipped. If Agent 1 fails at runtime, the run continues, unless the image is non-chest, which stops the run. If Agent 2 fails, the run stops. If the LLM fails, the 70B fallback runs; if that fails too, GENERATION_FAILED is returned.

**Q36. How is the prompt built?**
**A:** A role line, top-2 visual reports, top-3 reranked reports, RadLex concepts, up to 10 entities, a label block (CONFIRMED / POSSIBLE / NOT DETECTED), instructions ("Base ONLY on evidence"), and schema-based JSON format instructions.

**Q37. Is the user's own findings text in the prompt?**
**A:** No. It is only the search query; the LLM writes from retrieved reports. That's a design choice worth revisiting, because the direct findings are the strongest evidence.

**Q38. How do you make output deterministic?**
**A:** Temperature 0, the label score cache, and a deterministic label order. But the seed constant isn't actually passed, and `list(set())` ordering varies between processes, so it isn't fully deterministic.

**Q39. What does Pydantic do here?**
**A:** It defines the five-field schema that LangChain turns into format instructions. Parsing returns a dict and only the `impression` key is checked. For strict validation I would use `with_structured_output` or `PydanticOutputParser`.
**Avoid:** "Pydantic guarantees valid output".

**Q40. Why a fallback model?**
**A:** To recover from API errors or bad JSON by trying a larger model (Llama 3.3 70B).
**Follow-up:** Downside? (A different model means different style, which hurts consistency.)

**Q41. What is the label detector and what's wrong with it?**
**A:** A rule-based tagger for 14 CheXpert conditions with negation and hedge windows and three tiers. Its scoring divides by the number of keywords, so a single clear mention like "large pneumothorax" scores 0.25 → NOT DETECTED, and "No Finding" gets confirmed. That biases the LLM toward normal reports. I would fix it so any non-negated mention counts, then re-evaluate.
**Avoid:** defending it blindly.

**Q42. What gets logged to MLflow?**
**A:** Per run: model names, input flags, NLI score, similarity, combined faithfulness, time, and entity count, plus the JSON artifact. Per evaluation: ROUGE, BERTScore, ClinicalBERT similarity, faithfulness, failures, and count.

**Q43. How does the web app work?**
**A:** Flask: `/analyze` saves the uploaded image to a temp file, runs the pipeline, returns JSON, and maps guard errors to HTTP 422. `/chat` answers chest-X-ray-only questions through Groq with topic filtering.

**Q44. How do you handle the `XXXX` anonymisation tokens?**
**A:** A regex cleaner removes them from findings before Agent 3 and from extracted entities. They aren't removed from the evidence reports sent to the LLM, which is a gap.

## Level 5 — Evaluation and data science

**Q45. Explain precision, recall, and F1 in BERTScore.**
**A:** Precision: how much of my output matches the reference. Recall: how much of the reference my output covers. F1: their harmonic mean. Mine: 0.753 / 0.800 / 0.775. Recall is higher because predictions are longer than references.

**Q46. Is 0.78 BERTScore good?**
**A:** It's moderate, but raw BERTScore without baseline rescaling sits in a high, compressed range. I'd need a trivial baseline (e.g. always "No acute abnormality") to judge it. It also doesn't measure clinical correctness.

**Q47. Why is ROUGE so low (0.12)?**
**A:** References are short with different wording, and ROUGE counts exact word overlap. Semantically close but differently worded outputs score low.

**Q48. How is faithfulness calculated?**
**A:** 0.6 × NLI confidence + 0.4 × ClinicalBERT cosine, between the impression and the retrieved evidence. The mean was 0.806.
**Follow-up:** "Any issues?" → Q49.

**Q49. Did you find any problems in your own metrics?**
**A:** Yes. The NLI model returns lowercase labels but the code checks uppercase "CONTRADICTION", so contradictions were never flagged and their confidence counted as support. Six cases had an overall contradiction label and 48 sentences were contradictions, yet 100% were marked faithful. The fix is a one-line case-insensitive comparison plus using P(entailment).
**Why this is a strong answer:** it shows you validate metrics against raw data.

**Q50. What is your abstention rate and what does it mean?**
**A:** 35 of 200 cases (17.5%) produced no output. The pipeline stops when guards fail, but the evaluation loop counted all exceptions together and didn't save reasons, so I can't say how many were deliberate refusals vs API errors. Logging reasons is the first fix.

**Q51. Is a 17.5% abstention rate good?**
**A:** It depends on accuracy on the answered cases and on whether the refusals were justified. If medical-looking inputs were refused, those are false refusals. You evaluate this with risk–coverage analysis.

**Q52. How did you prevent data leakage?**
**A:** Image IDs don't overlap between index and test, and the code asserts this. But I later found 38 studies had different images on both sides, because I split per image instead of per study. The correct approach is to split by study ID.

**Q53. What would a better clinical evaluation look like?**
**A:** CheXbert label F1 (does it mention the right conditions, with correct negation?), RadGraph F1, radiologist review on a sample, a trivial baseline, and ablations.

**Q54. Is "confidence: HIGH" meaningful?**
**A:** No. It's the LLM's self-report (HIGH in 160 of 165). Calibration would require comparing confidence with measured correctness.

## Level 6 — Challenging questions

**Q55. Your LLM never sees the image. So isn't this just "copy the neighbours' reports"?**
**A:** Largely yes, and that's the honest framing: it's retrieval-based report drafting. Image retrieval selects the evidence; the LLM summarises and standardises it. The next step is a vision-language model or image-derived labels.

**Q56. If chest X-rays all score ~0.95 similarity, does image retrieval help at all?**
**A:** It clearly separates chest from non-chest images, which is why the gate works. Whether it separates pathologies is unmeasured; the narrow score band suggests it's weak at that. I'd test this with label-agreement@K between query and neighbours.

**Q57. What did YOU build versus what you used?**
**A:** I built the architecture, data preparation, indexes, orchestration, prompting, guards, faithfulness and evaluation code, and the web app. The models are pretrained and I integrated them. (Confirm specifics honestly.)

**Q58. Why should we trust your 0.78 if you found bugs in your metrics?**
**A:** The BERTScore computation uses a standard library and is independent of the faithfulness bug, and it was stable across runs. But you're right to be sceptical: I'd re-run on a leak-free split with baselines before treating it as a real benchmark. Finding the bugs is part of good evaluation practice.

**Q59. Your graphs folder has a Recall@K chart. What was your Recall@K?**
**A:** I didn't measure it. That figure is explicitly a synthetic illustration because there are no relevance labels in the repo. I wouldn't present it as a result.

**Q60. What would you change first with one more week?**
**A:** (1) Fix the label detector and the faithfulness bug, (2) log failure reasons, (3) re-split by study, (4) add a baseline and ablations, (5) enforce abstention on low faithfulness or low retrieval scores. Then re-evaluate and compare in MLflow.

---

# PART 14: COMPLETE PROJECT EXPLANATION FOR INTERVIEWS

## Version A — 30 seconds

"I built a multimodal RAG prototype that drafts chest X-ray impressions. It searches 3,000 past X-rays by image similarity with BiomedCLIP and past reports by text similarity with CXR-BERT and a reranker, then has Llama 3.1 8B write a structured JSON impression based only on that evidence, with a faithfulness check and safety guards. On 200 held-out cases, 165 completed with a BERTScore F1 of 0.78 against radiologists' impressions. Just as importantly, I identified where the system and its metrics fall short."

## Version B — 2 minutes

"Radiology reporting is repetitive, and LLMs alone can hallucinate. So my final-year project asked: can we draft chest X-ray impressions *grounded in similar past cases*?

I used the Indiana University chest X-ray dataset: frontal images and their reports, split into about 3,000 cases for a retrieval index and 759 held out for testing.

The system has four specialised components run by an orchestrator. The visual component embeds the X-ray with BiomedCLIP and finds the 10 most similar images with FAISS. It also rejects non-chest images if similarity is below 0.6. The text component embeds the findings with CXR-BERT, retrieves 20 reports, and reranks them to the top 5 with a cross-encoder. A knowledge component extracts medical entities with scispaCy and maps them to RadLex. Finally, a summarisation component prompts Llama 3.1 8B through Groq at temperature 0 to produce JSON (an impression, a plain-English version, and key findings), then scores faithfulness against the evidence with an NLI model and ClinicalBERT. Everything is logged in MLflow, and there's a CLI and a Flask web app.

I built the pipeline, indexes, guards, prompts, and evaluation, using pretrained models. I didn't train any model.

On 200 held-out cases, 165 completed. BERTScore F1 was 0.78, stable across several runs. The faithfulness proxy averaged 0.81, and ROUGE-1 was 0.12, because references are short and worded differently.

My key insight came from error analysis. I found that my rule-based label layer was telling the LLM 'No Finding' even for clear findings, that a case-sensitivity bug meant contradictions were never flagged, and that splitting per image rather than per patient study caused some overlap. Those are my next fixes. In practice this could support drafting and evidence lookup, but it would need clinical validation first."

## Version C — 5 minutes

1. **Problem (30s):** Chest X-rays are high-volume; reports are repetitive and technical; LLMs hallucinate. Goal: draft a grounded, structured impression and refuse when inputs are clearly out of scope.

2. **Data (40s):** IU X-ray: 3,851 reports, 7,466 images. Frontal-only join gives 3,794 rows; random 80/20 → 3,035 index and 759 test. No training; the "index" is the knowledge base. Findings are the input; the impression is the gold reference. I later found that splitting per image let 38 studies appear on both sides, so I'd re-split by study.

3. **Architecture (90s):**
   - Orchestrator with asyncio runs visual and text retrieval in parallel.
   - Visual: BiomedCLIP 512-d, cosine search over 3,035 images, top-10, chest gate at 0.6.
   - Text: CXR-BERT [CLS] 768-d, top-20 → MS-MARCO cross-encoder → top-5. Explain bi-encoder vs cross-encoder.
   - Knowledge: scispaCy entities → MiniLM → nearest of 39,753 RadLex terms.
   - Summarise: evidence + entities + CheXpert-style labels → prompt → Llama 3.1 8B (temp 0, 70B fallback) → JSON schema → NLI + ClinicalBERT faithfulness → output guard → JSON saved and logged in MLflow.
   - Guards: LLM-based medical-text check with keyword fallback; output keyword check.

4. **Key decisions (45s):** two-stage retrieval for speed plus precision; schema-based output so the UI can consume fields; temperature 0 for consistency; specialised components so each can be tested and swapped; MLflow for reproducibility.

5. **Evaluation (60s):** 200 held-out cases, 165 completed (35 errors whose reasons I hadn't logged). BERTScore F1 0.775 (P 0.753, R 0.800). ROUGE-1 0.12 and ROUGE-L 0.10. Faithfulness proxy 0.81. Average 22 s per case. I explain why ROUGE is low and why BERTScore needs a baseline. Then error analysis: the faithfulness contradiction bug, the label detector suppressing findings, self-reported confidence (HIGH 160/165), and the per-image split.

6. **Limitations & next steps (35s):** the LLM doesn't see the image; general-domain reranker; noisy RadLex matching; no ablations or clinical metrics. Next: fix bugs, re-split, add baselines, CheXbert-label F1, enforced abstention, and a local model for privacy.

7. **Transfer (20s):** The same pattern (embed, retrieve similar historical cases, rerank, generate a grounded structured summary, abstain when unsure, track in MLflow) applies directly to wafer defect investigation and equipment-excursion analysis.

---

# APPENDIX: FILE MAP AND VERIFIED NUMBERS

## A.1 File map

| Path | Role |
|---|---|
| `main.py` | CLI entry; retry loop for non-medical text; prints results |
| `app.py` | Flask web UI (`/`, `/analyze`, `/chat`) |
| `config.py` | Paths, model names, Top-K, LLM settings, thresholds |
| `orchestrator/pipeline.py` | `Pipeline`: loads agents, async run, cleaning, guards, MLflow, JSON save |
| `agent1_visual/build_index.py`, `visual_agent.py` | BiomedCLIP image index / retrieval |
| `agent2_text/build_index.py`, `text_agent.py` | CXR-BERT text index / retrieval + rerank |
| `agent3_knowledge/build_radlex_index.py`, `knowledge_agent.py` | RadLex index / NER + mapping |
| `agent4_summarize/summarize_agent.py` | Prompt, LLM chain, schema, fallback |
| `agent4_summarize/label_detector.py` | Rule-based CheXpert labels |
| `agent4_summarize/faithfulness.py` | NLI + ClinicalBERT faithfulness |
| `agent4_summarize/extractive_boost.py` | **Unused** (marked "ignoring") |
| `shared/data_format.py` | Dataclass contracts |
| `shared/image_validator.py` | Chest-X-ray gate (0.60) |
| `shared/medical_validator.py` | Input/output medical guards |
| `shared/text_cleaner.py` | `XXXX` removal |
| `scripts/prepare_indiana_data.py`, `prepare_radlex.py`, `verify_setup.py`, `download_openi.sh`, `setup_env.sh` | Setup |
| `evaluation/evaluate.py` | Evaluation harness |
| `evaluation/results/` | `summary.json`, `scores.json`, 170 `run_*.json` (165 from the final evaluation) |
| `mlflow_runs/` | MLflow file store (experiments: `radiology_rag_research`, `radiology_rag_evaluation`) |
| `graphs/` | Paper-figure notebook and scripts (Fig09 and Fig10 are synthetic) |

## A.2 Verified numbers at a glance

| Item | Value |
|---|---|
| Reports / images (raw) | 3,851 / 7,466 (7,470 PNGs on disk) |
| Index / test rows | 3,035 / 759 |
| Image index | 3,035 × 512 |
| Text index | 2,642 × 768 (393 empty findings excluded) |
| RadLex index | 39,753 × 384 (1,104 flagged radiology, flag unused) |
| Top-K | visual 10 · text 20 → 5 · RadLex 3 · evidence to LLM: 2 visual + 3 text |
| LLM | llama-3.1-8b-instant (fallback llama-3.3-70b-versatile), temp 0, 1024 max tokens |
| Chest gate | mean top-3 similarity ≥ 0.60 |
| Label thresholds | ABSENT < 0.35 ≤ POSSIBLE < 0.55 ≤ CONFIRMED |
| Faithfulness formula | 0.6·NLI + 0.4·ClinicalBERT cosine; faithful if not contradiction and > 0.5 |
| Eval: attempted / completed / failed | 200 / 165 / 35 |
| BERTScore P / R / F1 | 0.7531 / 0.8001 / 0.7752 (distilbert-base-uncased) |
| ROUGE-1 / ROUGE-L | 0.1223 / 0.0984 |
| ClinicalBERT similarity | 0.8936 |
| Faithfulness (mean) | 0.8057 |
| Avg / median / max time | 22.0 s / 14.6 s / 1,036.96 s |
| Index–test study (uid) overlap | 38 |
| Test findings found verbatim in index | 184 of 665 |
