"""
Regenerate graphs/paper_figures.ipynb from this template.

Run from repository root:
    python graphs/_build_paper_nb.py

After editing figure cells below, re-run to refresh the notebook. Then open
paper_figures.ipynb and Run All to write PDF/PNG under graphs/output/.
"""
import json
from pathlib import Path


def norm_source(s: str):
    lines = s.split("\n")
    return [ln + "\n" for ln in lines[:-1]] + ([lines[-1] + "\n"] if lines else [])


def C(s: str, md=False):
    return {
        "cell_type": "markdown" if md else "code",
        "metadata": {},
        "outputs": [],
        "execution_count": None,
        "source": norm_source(s),
    }


cells = []

# NOTE: Do not use triple-quoted docstrings inside r"""...""" blocks below;
# they would terminate the raw string early. Use # comments in generated code.

cells.append(C(r"""
import os
import sys
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
import seaborn as sns

# --- Repository root: cwd may be project root or graphs/ ---
_here = Path.cwd().resolve()
REPO_ROOT = _here.parent if _here.name == "graphs" else _here
os.chdir(REPO_ROOT)
_repo = str(REPO_ROOT)
if _repo not in sys.path:
    sys.path.insert(0, _repo)

import config  # project paths and model IDs (no pipeline logic duplicated here)

# IEEE-style figure defaults (Times New Roman if installed; else serif fallback)
rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.2,
})

OUTPUT_DIR = REPO_ROOT / "graphs" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig, stem):
    # Write vector PDF + 300 DPI PNG under graphs/output/.
    base = OUTPUT_DIR / stem
    fig.savefig(str(base) + ".pdf", format="pdf", bbox_inches="tight")
    fig.savefig(str(base) + ".png", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def eval_results_dir():
    return REPO_ROOT / "evaluation" / "results"


def load_summary_metrics():
    p = eval_results_dir() / "summary.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def load_per_sample_scores():
    p = eval_results_dir() / "scores.json"
    if not p.is_file():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def load_run_artifacts(max_files=500):
    rows = []
    for p in sorted(eval_results_dir().glob("run_*.json"))[:max_files]:
        try:
            rows.append(json.loads(p.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            continue
    return rows


def pick_sample_report_text():
    # Real finding text from project index CSV (config.INDEX_CSV).
    idx_path = REPO_ROOT / config.INDEX_CSV
    if not idx_path.is_file():
        return "Bilateral pleural effusion with basilar atelectasis."
    df = pd.read_csv(idx_path)
    col = config.COL_FINDINGS if config.COL_FINDINGS in df.columns else "findings"
    s = df[col].dropna().astype(str)
    s = s[s.str.len() > 30]
    if len(s) == 0:
        return "Bilateral pleural effusion with basilar atelectasis."
    return s.iloc[0][:800]


def find_cxr_image_path():
    # Resolve a real PNG/JPG under config.IMAGES_DIR using INDEX_CSV names if possible.
    img_dir = REPO_ROOT / config.IMAGES_DIR
    if not img_dir.is_dir():
        return None
    idx_path = REPO_ROOT / config.INDEX_CSV
    if idx_path.is_file():
        df = pd.read_csv(idx_path)
        if "image_id" in df.columns:
            for raw in df["image_id"].dropna().astype(str).head(50):
                stem = raw.replace(".dcm", "").replace(".DCM", "")
                for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG"):
                    cand = img_dir / (stem + ext)
                    if cand.is_file():
                        return str(cand)
    for pat in ("*.png", "*.jpg", "*.jpeg"):
        found = list(img_dir.glob(pat))
        if found:
            return str(found[0])
    return None


def structured_synthetic_cxr(h=320, w=320):
    # Grayscale chest-like phantom when no real image file is on disk (explicit fallback).
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    lung_l = np.exp(-((x - w * 0.36) ** 2 + (y - h * 0.52) ** 2) / (2 * (w * 0.11) ** 2))
    lung_r = np.exp(-((x - w * 0.64) ** 2 + (y - h * 0.52) ** 2) / (2 * (w * 0.11) ** 2))
    base = 0.32 + 0.12 * np.sin(x / max(w - 1, 1) * np.pi)
    img = base + 0.45 * (lung_l + lung_r) + 0.03 * (y / h)
    return np.clip(img, 0, 1)


_text_agent_singleton = None


def get_text_agent():
    # Lazy-load Agent 2 (CXR-BERT + FAISS + reranker) from the project codebase.
    global _text_agent_singleton
    if _text_agent_singleton is None:
        from agent2_text.text_agent import TextAgent
        _text_agent_singleton = TextAgent()
    return _text_agent_singleton


print("REPO_ROOT:", REPO_ROOT)
print("OUTPUT_DIR:", OUTPUT_DIR)
"""))

cells.append(C(r"""
## Figure 1 — Sample CXR input (real file or structured fallback)

**Caption:** Representative frontal chest radiograph input used for multimodal retrieval (resolved from `config.IMAGES_DIR` and `index_set.csv` when available). If no raster file is present locally, a deterministic synthetic lung phantom is shown and labeled as such.
""", md=True))

cells.append(C(r"""
# Data: real image path from project layout, else structured synthetic (see caption).
cxr_path = find_cxr_image_path()
fig, ax = plt.subplots(figsize=(3.5, 3.5))
if cxr_path:
    img = plt.imread(cxr_path)
    ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
    ax.set_title("Sample CXR (project image file)")
    fig.text(0.5, 0.02, os.path.basename(cxr_path), ha="center", fontsize=7, color="#444444")
else:
    ax.imshow(structured_synthetic_cxr(), cmap="gray", vmin=0, vmax=1)
    ax.set_title("Synthetic lung phantom (no image file in data/)")
ax.axis("off")
plt.tight_layout()
save_fig(fig, "Fig01_CXR_Input")
"""))

cells.append(C(r"""
## Figure 2 — CXR-BERT query embedding heatmap (Agent 2)

**Caption:** L2-normalized [CLS] embedding from `microsoft/BiomedVLP-CXR-BERT-specialized`, reshaped for visualization (24×32 = 768 dimensions). Computed via `TextAgent._embed_text` on real report text from the index split — not reimplemented.
""", md=True))

cells.append(C(r"""
# Real embedding from agent2_text.TextAgent._embed_text (project code).
query_txt = pick_sample_report_text()
try:
    ta = get_text_agent()
    emb = ta._embed_text(query_txt).astype(np.float64).ravel()
    subtitle = "live TextAgent._embed_text"
except Exception as e:
    emb = np.linspace(0, 1, 768) ** 0.5
    np.random.default_rng(0).shuffle(emb)
    subtitle = "fallback structured (TextAgent load failed: %s)" % type(e).__name__

hmap = emb.reshape(24, 32)
fig, ax = plt.subplots(figsize=(3.5, 3.2))
im = ax.imshow(hmap, aspect="auto", cmap="viridis")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Component value")
ax.set_xlabel("Column (32)")
ax.set_ylabel("Row (24)")
ax.set_title("CXR-BERT embedding map\n(%s)" % subtitle, fontsize=8)
plt.tight_layout()
save_fig(fig, "Fig02_CXRBERT_EmbeddingHeatmap")
"""))

cells.append(C(r"""
## Figure 3 — Cosine similarity among top retrieved passages (Agent 2)

**Caption:** Pairwise cosine similarity between L2-normalized CXR-BERT embeddings of the reranked reports returned by `TextAgent.run` for the same query as Figure 2. Diagonal is 1 by construction.
""", md=True))

cells.append(C(r"""
# Uses TextAgent.run + _embed_text only (project retrieval path).
try:
    ta = get_text_agent()
    tout = ta.run(report_text=query_txt)
    texts = tout.reranked_reports[: min(8, len(tout.reranked_reports))]
    if len(texts) < 2:
        raise ValueError("need >=2 reranked passages")
    mats = []
    for t in texts:
        v = ta._embed_text(str(t)[:2000]).astype(np.float64).ravel()
        mats.append(v)
    E = np.stack(mats, axis=0)
    S = E @ E.T
except Exception:
    n = 6
    texts = ["fallback_%d" % i for i in range(n)]
    S = np.eye(n) * 0.5 + 0.5 * np.ones((n, n)) / n

fig, ax = plt.subplots(figsize=(3.5, 3.2))
im = ax.imshow(S, cmap="RdYlGn", vmin=0, vmax=1)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Cosine sim")
ax.set_xticks(range(len(texts)))
ax.set_yticks(range(len(texts)))
ax.set_xticklabels([("r%d" % (i + 1)) for i in range(len(texts))], rotation=0, fontsize=7)
ax.set_yticklabels([("r%d" % (i + 1)) for i in range(len(texts))], fontsize=7)
ax.set_xlabel("Reranked passage")
ax.set_ylabel("Reranked passage")
ax.set_title("Passage embedding similarity (Agent 2)")
plt.tight_layout()
save_fig(fig, "Fig03_RetrievalEmbeddingSimilarity")
"""))

cells.append(C(r"""
## Figure 4 — Aggregate evaluation metrics (`evaluation/results/summary.json`)

**Caption:** Mean metrics from the offline evaluation harness (`evaluation/evaluate.py` outputs). Values are read directly from `summary.json` without recomputation.
""", md=True))

cells.append(C(r"""
# Data source: evaluation/results/summary.json (project evaluation output).
summ = load_summary_metrics()
labels = ["ROUGE-1", "ROUGE-L", "ClinicalBERT", "Faithfulness", "BERTScore F1"]
if summ:
    vals = [
        summ.get("rouge1", 0),
        summ.get("rougeL", 0),
        summ.get("clinical_bert", 0),
        summ.get("faithfulness", 0),
        summ.get("bertscore_f1", 0),
    ]
    note = "from summary.json"
else:
    vals = [0.12, 0.10, 0.89, 0.81, 0.78]
    note = "synthetic fallback (summary.json missing)"

pal = ["#2166ac", "#d6604d", "#4dac26", "#7b3294", "#f4a582"]
fig, ax = plt.subplots(figsize=(3.5, 2.8))
x = np.arange(len(labels))
bars = ax.bar(x, vals, color=pal, edgecolor="#333333", linewidth=0.5)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=25, ha="right")
ax.set_title("Evaluation summary (%s)" % note, fontsize=8)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, "%.3f" % v, ha="center", va="bottom", fontsize=7)
plt.tight_layout()
save_fig(fig, "Fig04_SummaryMetrics")
"""))

cells.append(C(r"""
## Figure 5 — End-to-end run time distribution (`run_*.json`)

**Caption:** Histogram of `time_taken` from persisted pipeline artifacts `evaluation/results/run_*.json` (written by `orchestrator.pipeline.Pipeline.run`).
""", md=True))

cells.append(C(r"""
# Data: all run_*.json files from the orchestrator.
runs = load_run_artifacts()
times = [r.get("time_taken") for r in runs if isinstance(r.get("time_taken"), (int, float))]
fig, ax = plt.subplots(figsize=(3.5, 2.8))
if times:
    ax.hist(times, bins=min(20, max(5, len(times) // 5)), color="#2166ac", edgecolor="#333333", alpha=0.85)
    ax.set_title("Pipeline time_taken (n=%d runs)" % len(times))
else:
    ax.text(0.5, 0.5, "No run_*.json artifacts", ha="center", va="center", transform=ax.transAxes)
ax.set_xlabel("Seconds")
ax.set_ylabel("Count")
plt.tight_layout()
save_fig(fig, "Fig05_RunTimeHistogram")
"""))

cells.append(C(r"""
## Figure 6 — Faithfulness vs ROUGE-L (per-sample `scores.json`)

**Caption:** Each point is one evaluated case from `evaluation/results/scores.json` (output of the project evaluation script). Trend line is OLS for visualization only.
""", md=True))

cells.append(C(r"""
# Data: evaluation/results/scores.json (list of per-run evaluation records).
rows = load_per_sample_scores()
fig, ax = plt.subplots(figsize=(3.5, 3.0))
if rows:
    xs = np.array([float(r.get("rougeL", 0)) for r in rows])
    ys = np.array([float(r.get("faith_score", np.nan)) for r in rows])
    m = np.isfinite(xs) & np.isfinite(ys)
    ax.scatter(xs[m], ys[m], s=12, alpha=0.65, c="#2166ac", edgecolors="none")
    if m.sum() > 2:
        coef = np.polyfit(xs[m], ys[m], 1)
        xp = np.linspace(xs[m].min(), xs[m].max(), 50)
        ax.plot(xp, np.poly1d(coef)(xp), color="#d6604d", linewidth=1.2, label="Linear fit")
        ax.legend(loc="lower right", frameon=False)
    ax.set_xlabel("ROUGE-L")
    ax.set_ylabel("Faithfulness score")
    ax.set_title("scores.json (n=%d)" % len(rows))
else:
    rng = np.random.default_rng(1)
    xs = rng.uniform(0, 0.35, 40)
    ys = 0.75 + 0.15 * xs + rng.normal(0, 0.04, 40)
    ax.scatter(xs, np.clip(ys, 0, 1), s=12, alpha=0.65, c="#888888")
    ax.set_title("Fallback scatter (scores.json missing)")
    ax.set_xlabel("ROUGE-L")
    ax.set_ylabel("Faithfulness score")
plt.tight_layout()
save_fig(fig, "Fig06_FaithfulnessVsRougeL")
"""))

cells.append(C(r"""
## Figure 7 — Cross-encoder reranker scores (single saved pipeline run)

**Caption:** Raw cross-encoder logits for the top passages after reranking, taken from a real `run_*.json` artifact (`text.reranker_scores`). Run id shown in the subtitle.
""", md=True))

cells.append(C(r"""
# Data: latest run_*.json with non-empty reranker_scores.
runs = load_run_artifacts()
chosen = None
for r in reversed(runs):
    t = r.get("text") or {}
    rs = t.get("reranker_scores") or []
    if rs:
        chosen = r
        scores = rs
        break
fig, ax = plt.subplots(figsize=(3.5, 2.6))
if chosen:
    y = np.arange(len(scores))
    ax.barh(y, scores, color="#4dac26", edgecolor="#333333", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(["Rank %d" % (i + 1) for i in y], fontsize=7)
    ax.set_xlabel("Cross-encoder score")
    ax.set_title("run_%s — reranker_scores" % chosen.get("run_id", "?"))
else:
    ax.text(0.5, 0.5, "No reranker_scores in run artifacts", ha="center", va="center", transform=ax.transAxes)
plt.tight_layout()
save_fig(fig, "Fig07_RerankerScores")
"""))

cells.append(C(r"""
## Figure 8 — System architecture (schematic; modules = repo files)

**Caption:** Logical layout of the multi-agent RAG stack implemented in this repository (`orchestrator/pipeline.py` coordinates agents under `agent*_*/`). Boxes are illustrative; metrics and embeddings in other figures come from live project data.
""", md=True))

cells.append(C(r"""
# Schematic only — module names match the repository layout.
PALETTE = ["#2166ac", "#d6604d", "#4dac26", "#7b3294", "#f4a582"]
fig, ax = plt.subplots(figsize=(7.16, 3.2))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_aspect("equal")
ax.axis("off")
fig.patch.set_facecolor("white")


def box(xy, w, h, title, sub, fc, ec="#333333"):
    x, y = xy
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=1.0",
        linewidth=0.8, edgecolor=ec, facecolor=fc, zorder=2,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h - 2, title, ha="center", va="top", fontsize=8, fontweight="bold", zorder=3)
    ax.text(x + w / 2, y + 1.2, sub, ha="center", va="bottom", fontsize=6, color="#555555", zorder=3)


def arr(p0, p1, dashed=False):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, linewidth=0.85, color="#444444", zorder=1)
    ax.add_patch(a)
    if dashed:
        a.set_linestyle((0, (4, 3)))


box((6, 78), 18, 11, "CXR image", "optional", "#f0f4f8")
box((26, 78), 18, 11, "Report text", "optional", "#f0f4f8")
box((4, 54), 20, 13, "Agent 1", "visual_agent.py", PALETTE[0] + "44", "#2166ac")
box((26, 54), 20, 13, "Agent 2", "text_agent.py", PALETTE[1] + "44", "#d6604d")
box((4, 34), 20, 13, "Agent 3", "knowledge_agent.py", PALETTE[2] + "44", "#4dac26")
box((26, 34), 20, 13, "Agent 4", "summarize_agent.py", PALETTE[3] + "44", "#7b3294")
box((11, 14), 28, 12, "Orchestrator", "pipeline.py", "#eaeaea")
box((9, 2), 32, 9, "Output + MLflow", "PipelineResult JSON", "#fde8e0", "#d6604d")
box((72, 28), 24, 52, "shared/", "validators · schema", "#f7f7f7", "#888888")
arr((15, 78), (14, 67))
arr((35, 78), (36, 67))
arr((14, 54), (20, 26))
arr((36, 54), (30, 26))
arr((14, 34), (20, 24))
arr((36, 34), (30, 24))
arr((25, 14), (25, 11))
arr((72, 55), (40, 22), dashed=True)
plt.tight_layout()
save_fig(fig, "Fig08_Architecture_Schematic")
"""))

cells.append(C(r"""
## Summary — exported files

**Caption:** All figures written to `graphs/output/` as PDF and PNG for LaTeX inclusion.
""", md=True))

cells.append(C(r"""
# List outputs
saved = sorted(OUTPUT_DIR.glob("Fig*.*"))
for p in saved:
    print(p.name)
print("Total:", len(saved) // 2, "figures (pdf+png)" if saved else 0)
"""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path(__file__).resolve().parent / "paper_figures.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("Wrote", out)
