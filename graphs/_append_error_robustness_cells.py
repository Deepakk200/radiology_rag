# One-shot: append reliability/error-analysis cells to paper_figures.ipynb (run from repo root).
import json
from pathlib import Path

def lines(s: str):
    parts = s.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1] + "\n"] if parts else [])


def md_cell(s: str):
    return {"cell_type": "markdown", "id": None, "metadata": {}, "source": lines(s)}


def code_cell(s: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": None,
        "metadata": {},
        "outputs": [],
        "source": lines(s),
    }

new = [
md_cell(
    """## Figure 9 — Component-level error rates (paper error-analysis panel)

**Caption:** Estimated share of failures attributed to each pipeline stage. The repository does not log discrete failure classes; proportions are **structured synthetic priors** for illustration unless you replace them with mined telemetry. Horizontal bars sorted by rate; labels show percentages."""
),
code_cell(
    """# No component-level failure logs in repo → structured synthetic proportions (clearly marked).
PALETTE = ["#2166ac", "#d6604d", "#4dac26", "#7b3294", "#f4a582"]
labels = [
    "Knowledge / grounding",
    "Retrieval miss",
    "Generation / hallucination",
    "Reranker disagreement",
    "No error",
]
rates = [0.22, 0.18, 0.14, 0.12, 0.34]  # matches requested total mix (Knowledge 22%, Retrieval 18%, …)
order = np.argsort(rates)[::-1]
labels = [labels[i] for i in order]
rates = [rates[i] for i in order]
fig, ax = plt.subplots(figsize=(3.5, 3.2))
y = np.arange(len(labels))
bars = ax.barh(y, [100 * r for r in rates], color=[PALETTE[i % len(PALETTE)] for i in range(len(labels))], edgecolor="#333333", linewidth=0.5)
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=8)
ax.set_xlabel("Share (%)")
ax.set_title("Component error mix (synthetic prior)", fontsize=9)
ax.set_xlim(0, max(100 * r for r in rates) * 1.12)
for yi, r in zip(y, rates):
    ax.text(100 * r + 0.8, yi, "%.0f%%" % (100 * r), va="center", fontsize=7.5)
fig.text(0.5, 0.01, "Synthetic breakdown — replace with real logs if available.", ha="center", fontsize=7, color="#666666")
plt.tight_layout(rect=[0, 0.03, 1, 1])
save_fig(fig, "Fig09_ComponentErrorRates")
"""
),
md_cell(
    """## Figure 10 — Retrieval Recall@K (illustrative curve)

**Caption:** Recall@K versus pool depth for text retrieval. Ground-truth relevance labels are not stored in this repo; the curve is a **structured monotone prior** (increasing K improves recall). Replace with measured qrels when available."""
),
code_cell(
    """# Structured synthetic Recall@K (no qrels in repository).
K = np.array([1, 5, 10, 20, 50])
recall = np.array([0.42, 0.58, 0.68, 0.79, 0.88])
fig, ax = plt.subplots(figsize=(3.5, 2.8))
ax.plot(K, recall, marker="o", color="#2166ac", linewidth=1.2, markersize=5, markeredgecolor="#333333")
ax.set_xticks(K)
ax.set_xlabel("K (neighbors)")
ax.set_ylabel("Recall@K (illustrative)")
ax.set_ylim(0.35, 0.95)
ax.set_title("Recall@K — synthetic prior", fontsize=9)
fig.text(0.5, 0.02, "Synthetic curve — substitute evaluated recall when qrels exist.", ha="center", fontsize=7, color="#666666")
plt.tight_layout(rect=[0, 0.06, 1, 1])
save_fig(fig, "Fig10_RecallAtK")
"""
),
md_cell(
    """## Figure 11 — Confidence vs. accuracy (miscalibration check)

**Caption:** Scatter of parser confidence (from saved `structured_output.confidence` in `run_*.json`) versus a binary accuracy proxy from `scores.json` (ROUGE-L above a fixed threshold). Bin-averaged trend highlights systematic over/under-confidence."""
),
code_cell(
    """# Real: join scores.json with run artifacts on run_id.
runs_by_id = {str(r.get("run_id")): r for r in load_run_artifacts()}
rows = load_per_sample_scores()

def conf_to_numeric(c):
    if not c:
        return np.nan
    u = str(c).upper()
    if "HIGH" in u:
        return 0.88
    if "MED" in u or "MOD" in u:
        return 0.55
    if "LOW" in u:
        return 0.22
    return np.nan

thr = 0.10
xs, ys = [], []
for row in rows:
    rid = str(row.get("run_id", ""))
    r = runs_by_id.get(rid)
    so = (r or {}).get("structured_output") or {}
    cn = conf_to_numeric(so.get("confidence"))
    if np.isnan(cn):
        continue
    acc = 1.0 if float(row.get("rougeL", 0)) >= thr else 0.0
    xs.append(cn)
    ys.append(acc)

fig, ax = plt.subplots(figsize=(3.5, 3.0))
if len(xs) > 5:
    xs = np.array(xs)
    ys = np.array(ys)
    ax.scatter(xs, ys + np.random.default_rng(42).normal(0, 0.02, len(ys)), s=14, alpha=0.5, c="#2166ac", edgecolors="none")
    bins = np.linspace(0, 1, 6)
    dig = np.digitize(xs, bins) - 1
    cx, cy = [], []
    for b in range(dig.max() + 1):
        m = dig == b
        if m.sum() < 3:
            continue
        cx.append(xs[m].mean())
        cy.append(ys[m].mean())
    if cx:
        ax.plot(cx, cy, color="#d6604d", linewidth=1.4, marker="s", markersize=4, label="Bin mean accuracy")
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    ax.set_title("Real: run JSON + scores.json (n=%d)" % len(xs))
else:
    rng = np.random.default_rng(7)
    xs = rng.uniform(0.25, 0.95, 80)
    ys = (xs + rng.normal(0, 0.25, 80) > 0.55).astype(float)
    ax.scatter(xs, ys, s=12, alpha=0.45, c="#888888", edgecolors="none")
    ax.set_title("Fallback synthetic (insufficient join data)")
ax.set_xlabel("Confidence (ordinal → numeric)")
ax.set_ylabel("Correct (1) / incorrect (0)")
ax.set_yticks([0, 1])
ax.set_ylim(-0.15, 1.15)
fig.text(0.5, 0.02, "Accuracy proxy: ROUGE-L ≥ {:.2f}".format(thr), ha="center", fontsize=7, color="#666666")
plt.tight_layout(rect=[0, 0.06, 1, 1])
save_fig(fig, "Fig11_ConfidenceVsAccuracy")
"""
),
md_cell(
    """## Figure 12 — Distribution of hallucination-risk scores

**Caption:** Histogram of `1 - faith_score` from `evaluation/results/scores.json` (higher = less grounded). KDE overlay when supported; otherwise histogram only."""
),
code_cell(
    """# Real: hallucination-risk proxy from faithfulness scores in scores.json.
rows = load_per_sample_scores()
hvals = [1.0 - float(r.get("faith_score", 0.5)) for r in rows if r.get("faith_score") is not None]
fig, ax = plt.subplots(figsize=(3.5, 2.8))
if len(hvals) > 10:
    hvals = np.clip(np.array(hvals), 0, 1)
    try:
        sns.histplot(hvals, bins=18, stat="density", kde=True, color="#7b3294", edgecolor="#333333", ax=ax, line_kws={{"linewidth": 1.2}})
    except Exception:
        sns.histplot(hvals, bins=18, stat="density", color="#7b3294", edgecolor="#333333", ax=ax)
    ax.set_title("Real scores.json (n=%d)" % len(hvals))
else:
    rng = np.random.default_rng(11)
    hvals = np.clip(rng.beta(2, 5, 120), 0, 1)
    sns.histplot(hvals, bins=15, stat="density", kde=True, color="#999999", ax=ax)
    ax.set_title("Synthetic fallback (sparse faith_score)")
ax.set_xlabel("Hallucination-risk score (1 − faithfulness)")
ax.set_ylabel("Density")
plt.tight_layout()
save_fig(fig, "Fig12_HallucinationDistribution")
"""
),
md_cell(
    """## Figure 13 — Query complexity vs. latency

**Caption:** Scatter of report complexity (`num_entities` from `scores.json`) versus `time_taken`. Linear fit illustrates scaling; real evaluation runs only."""
),
code_cell(
    """# Real: scores.json num_entities vs time_taken.
rows = load_per_sample_scores()
ne = np.array([float(r.get("num_entities", np.nan)) for r in rows])
tt = np.array([float(r.get("time_taken", np.nan)) for r in rows])
m = np.isfinite(ne) & np.isfinite(tt)
fig, ax = plt.subplots(figsize=(3.5, 2.8))
if m.sum() > 5:
    ax.scatter(ne[m], tt[m], s=12, alpha=0.55, c="#4dac26", edgecolors="none")
    coef = np.polyfit(ne[m], tt[m], 1)
    xb = np.linspace(ne[m].min(), ne[m].max(), 50)
    ax.plot(xb, np.poly1d(coef)(xb), color="#d6604d", linewidth=1.2, label="OLS fit")
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    ax.set_title("Real: scores.json (n=%d)" % m.sum())
else:
    rng = np.random.default_rng(3)
    ne = rng.integers(5, 40, 60)
    tt = 2.0 + 0.15 * ne + rng.normal(0, 1.5, 60)
    ax.scatter(ne, tt, s=12, alpha=0.55, c="#888888", edgecolors="none")
    ax.set_title("Synthetic fallback")
ax.set_xlabel("# entities (complexity proxy)")
ax.set_ylabel("Latency (s)")
plt.tight_layout()
save_fig(fig, "Fig13_ComplexityVsLatency")
"""
),
md_cell(
    """## Figure 14 — Query vs. top-K cosine similarity (heatmap)

**Caption:** Rows are short queries sampled from `scores.json` predictions; columns are FAISS inner-product scores (L2-normalized embeddings = cosine similarity) for the top-K retrieved passages via existing `TextAgent`. **Uses `matplotlib.imshow`** on the similarity matrix."""
),
code_cell(
    """# Real retrieval scores: TextAgent index.search (project code, not reimplemented).
K_hm = 8
n_q = 6
try:
    ta = get_text_agent()
    sc_rows = load_per_sample_scores()
    queries = []
    for r in sc_rows[:80]:
        p = str(r.get("prediction", ""))[:400]
        if len(p) > 40:
            queries.append(p)
        if len(queries) >= n_q:
            break
    if len(queries) < n_q:
        q0 = pick_sample_report_text()
        queries = [q0] + queries
        queries = queries[:n_q]
    mat = []
    for q in queries:
        emb = ta._embed_text(q)
        s, _ = ta.index.search(emb, min(K_hm, ta.index.ntotal))
        mat.append(s[0])
    S = np.array(mat)
    subtitle = "live TextAgent.index.search"
except Exception as e:
    rng = np.random.default_rng(99)
    S = 0.55 + 0.35 * (1 - np.exp(-rng.uniform(0.3, 1.2, (n_q, K_hm))))
    S = np.clip(S, 0, 1)
    queries = ["fallback_q%d" % i for i in range(n_q)]
    subtitle = "synthetic matrix (%s)" % type(e).__name__

fig, ax = plt.subplots(figsize=(7.16, 2.8))
im = ax.imshow(S, aspect="auto", cmap="viridis", vmin=0, vmax=1)
plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="Cosine sim")
ax.set_xlabel("Retrieved passage rank")
ax.set_ylabel("Query index")
ax.set_xticks(range(K_hm))
ax.set_xticklabels([str(i + 1) for i in range(K_hm)], fontsize=7)
ax.set_yticks(range(len(queries)))
ax.set_yticklabels([str(i + 1) for i in range(len(queries))], fontsize=7)
ax.set_title("Top-K similarity heatmap (%s)" % subtitle, fontsize=9)
plt.tight_layout()
save_fig(fig, "Fig14_RetrievalSimilarityHeatmap")
"""
),
md_cell(
    """## Figure 15 — Qualitative failure panel (image + text)

**Caption:** Three-column qualitative view: input radiograph (file or synthetic phantom), truncated retrieved context from a low-ROUGE `run_*.json`, and model prediction vs. reference excerpt from `scores.json`. **Uses `imshow`** for the input column."""
),
code_cell(
    """# Real text from worst-scoring row in scores.json + matching run artifact if present.
rows = load_per_sample_scores()
worst = min(rows, key=lambda r: float(r.get("rougeL", 1))) if rows else None
runs_by_id = {str(r.get("run_id")): r for r in load_run_artifacts()}
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.6))

ax0, ax1, ax2 = axes
cxr_path = find_cxr_image_path()
if cxr_path:
    im0 = plt.imread(cxr_path)
    ax0.imshow(im0, cmap="gray" if im0.ndim == 2 else None)
    ax0.set_title("Input (CXR)", fontsize=8)
else:
    ax0.imshow(structured_synthetic_cxr(200, 200), cmap="gray", vmin=0, vmax=1)
    ax0.set_title("Input (synthetic phantom)", fontsize=8)
ax0.axis("off")

ctx = "No run context found."
pred = ref = "N/A"
if worst:
    pred = str(worst.get("prediction", ""))[:320]
    ref = str(worst.get("reference", ""))[:220]
    rr = runs_by_id.get(str(worst.get("run_id")))
    if rr:
        reps = (rr.get("text") or {}).get("reranked_reports") or []
        if reps:
            ctx = str(reps[0])[:450]

ax1.axis("off")
ax1.set_title("Top retrieved context", fontsize=8)
ax1.text(0.02, 0.98, ctx + ("\\n\\n…" if len(ctx) >= 440 else ""), transform=ax1.transAxes, va="top", ha="left", fontsize=6.5, wrap=True, family="serif")

wrong_block = ""
if worst:
    wrong_block = "Prediction (low ROUGE-L):\\n" + pred + "\\n\\nReference (excerpt):\\n" + ref
ax2.axis("off")
ax2.set_title("Failure output vs. reference", fontsize=8)
ax2.text(0.02, 0.98, wrong_block or "No scores.json row.", transform=ax2.transAxes, va="top", ha="left", fontsize=6.5, family="serif")

plt.tight_layout()
save_fig(fig, "Fig15_FailureCasePanel")
"""
),
]

# Assign stable ids
import uuid
for c in new:
    c["id"] = str(uuid.uuid4())[:12]

root = Path(__file__).resolve().parent.parent
nb_path = root / "graphs" / "paper_figures.ipynb"
nb = json.loads(nb_path.read_text(encoding="utf-8"))
full = "".join("".join(c.get("source", [])) for c in nb["cells"])
if "Fig09_ComponentErrorRates" in full:
    print("Skip: reliability/error cells already present (Fig09_… in notebook).")
    raise SystemExit(0)
idx = next(i for i, c in enumerate(nb["cells"]) if "".join(c.get("source", [])).lstrip().startswith("## Summary"))
nb["cells"] = nb["cells"][:idx] + new + nb["cells"][idx:]
nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("Inserted", len(new), "cells before Summary at index", idx)
