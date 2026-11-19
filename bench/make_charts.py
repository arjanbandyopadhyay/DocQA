"""Render docs/*.png from bench/results/results.json"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results", "results.json")))
OUT = os.path.join(HERE, "..", "docs"); os.makedirs(OUT, exist_ok=True)
C = {"fixed": "#9a9a94", "structure": "#8fb3f5", "structure+title": "#2f6fed"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})

# 1) chunking: context recall by size and strategy
fig, ax = plt.subplots(figsize=(7.5, 3.8))
sizes = [100, 220, 400]
for i, name in enumerate(C):
    vals = [next(r["context_recall"] for r in R["chunking"] if r["label"] == f"{name}-{s}") for s in sizes]
    bars = ax.bar([x + (i - 1) * 0.26 for x in range(3)], vals, 0.26, label=name, color=C[name])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(range(3)); ax.set_xticklabels([f"{s} tokens" for s in sizes]); ax.set_ylim(0, 1.0)
ax.set_ylabel("context recall @ k=4"); ax.set_title("Chunking: was the answer-bearing chunk retrieved?")
ax.legend(frameon=False, loc="upper left", ncol=3)
fig.tight_layout(); fig.savefig(f"{OUT}/chunking_recall.png"); plt.close(fig)

# 2) quality vs context-token cost (the trade-off view)
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for name, col in C.items():
    pts = [r for r in R["chunking"] if r["label"].rsplit("-", 1)[0] == name]
    ax.scatter([p["avg_context_tokens"] for p in pts], [p["context_recall"] for p in pts], color=col, s=55, label=f"{name} (size sweep)", zorder=3)
kp = R["top_k"]
ax.plot([p["avg_context_tokens"] for p in kp], [p["context_recall"] for p in kp], "o--", color="#c27a00", label="structure+title, k=1,2,4,8", zorder=2)
for p in kp:
    ax.annotate(p["label"], (p["avg_context_tokens"], p["context_recall"]), textcoords="offset points", xytext=(6, -10), fontsize=8, color="#c27a00")
ax.set_xlabel("avg context tokens sent to the LLM per query (input-cost proxy)"); ax.set_ylabel("context recall")
ax.set_ylim(0.4, 1.0); ax.set_title("Quality vs. prompt size"); ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/recall_vs_tokens.png"); plt.close(fig)

# 3) top_k sweep: recall + latency
fig, ax = plt.subplots(figsize=(7.5, 3.6)); ks = R["top_k"]; x = range(len(ks))
ax.bar(x, [p["context_recall"] for p in ks], 0.5, color="#2f6fed")
for i, p in enumerate(ks): ax.text(i, p["context_recall"] + 0.01, f"{p['context_recall']:.2f}", ha="center", fontsize=9)
ax.set_xticks(list(x)); ax.set_xticklabels([p["label"] for p in ks]); ax.set_ylim(0, 1.05); ax.set_ylabel("context recall")
ax2 = ax.twinx(); ax2.plot(list(x), [p["p50_ms"] for p in ks], "o-", color="#c27a00"); ax2.set_ylabel("p50 latency (ms)", color="#c27a00")
ax2.spines["top"].set_visible(False); ax2.set_ylim(0, max(p["p50_ms"] for p in ks) * 1.4)
ax.set_title("top_k sweep (structure+title, 220 tokens)")
fig.tight_layout(); fig.savefig(f"{OUT}/topk_sweep.png"); plt.close(fig)
print("charts written")


# ---------- retrieval ablation + citations (bench/results/retrieval.json) ----------
RR = json.load(open(os.path.join(HERE, "results", "retrieval.json")))
names = list(RR["ablation"])
short = {"vector": "vector", "bm25": "BM25", "hybrid (RRF)": "hybrid", "hybrid + rerank": "hybrid\n+rerank",
         "vector + rewrite": "vector\n+rewrite", "hybrid + rerank + rewrite": "hybrid+rerank\n+rewrite"}
titles = {"A": "A: paraphrased questions", "B": "B: hard paraphrases", "C": "C: multi-turn follow-ups"}
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
for ax, key in zip(axes, "ABC"):
    for off, (metric, col, lab) in enumerate([("recall", "#2f6fed", "recall@4"), ("mrr", "#c27a00", "MRR@4")]):
        vals = [RR["ablation"][n][key][metric] for n in names]
        bars = ax.bar([i + (off - 0.5) * 0.38 for i in range(len(names))], vals, 0.38, color=col, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(names))); ax.set_xticklabels([short[n] for n in names], fontsize=7)
    ax.set_title(titles[key], fontsize=10); ax.set_ylim(0, 1.12)
axes[0].set_ylabel("answer-bearing chunk in top 4")
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f"{OUT}/retrieval_ablation.png"); plt.close(fig)

scen = ["clean (extractive provenance)", "sloppy: cite-all", "sloppy: off-by-one"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, (metric, ttl) in zip(axes, [("cite_top1", "top-ranked citation is the answer-bearing chunk"),
                                    ("cite_precision", "share of cited chunks that are answer-bearing")]):
    for off, (lab, col) in enumerate([("raw", "#9a9a94"), ("ranked+repaired", "#2f6fed")]):
        vals = [RR["citations"][f"{s} | {lab}"]["A"][metric] for s in scen]
        bars = ax.bar([i + (off - 0.5) * 0.38 for i in range(3)], vals, 0.38, color=col, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(["clean", "cite-all\n(simulated)", "off-by-one\n(simulated)"], fontsize=8)
    ax.set_title(ttl, fontsize=9); ax.set_ylim(0, 1.12)
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig(f"{OUT}/citations.png"); plt.close(fig)
print("retrieval charts written")
