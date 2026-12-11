"""Charts: methods comparison and the depth/latency trade-off."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PLOTS = Path(__file__).parent / "plots"


def methods_chart(results, bi_name):
    rows = {**{f"Stage 1 only: {k}": v for k, v in results["stage1"].items()},
            **{f"Re-ranked: {k}": v for k, v in results["reranked"].items()}}
    names = sorted(rows, key=lambda n: rows[n]["recall@1"])
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(names) + 1.6))
    y = np.arange(len(names))
    r1 = [rows[n]["recall@1"] for n in names]
    r5 = [rows[n]["recall@5"] for n in names]
    color = ["#2563eb" if n.startswith("Re-ranked") else "#9ca3af" for n in names]
    ax.barh(y, r5, color=color, alpha=0.3, label="correct answer in top 5")
    ax.barh(y, r1, color=color, label="correct answer ranked #1")
    for i, (a, b) in enumerate(zip(r1, r5)):
        ax.text(b + 0.005, i, f"{b:.0%}", va="center", fontsize=9)
        ax.text(a - 0.005, i, f"{a:.0%}", va="center", ha="right", fontsize=8, color="white")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"share of {results['data']['test_questions']:,} questions ({results['data']['answers']:,} answers searched)")
    ax.set_title("Re-ranking the shortlist with a cross-encoder")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PLOTS / "methods.png", dpi=150)
    plt.close(fig)


def depth_chart(results):
    fig, ax1 = plt.subplots(figsize=(8.5, 4.5))
    colors = ["#60a5fa", "#2563eb", "#a78bfa"]
    base = list(results["stage1"].values())[0]["recall@1"]
    ax1.axhline(base, ls="--", color="#9ca3af", lw=1)
    ax1.text(100, base + 0.005, "no re-ranking", ha="right", fontsize=8, color="#6b7280")
    for c, (label, sweep) in zip(colors, results["depth_sweep"].items()):
        depths = [int(d) for d in sweep]
        ax1.plot(depths, [sweep[d]["recall@1"] if d in sweep else sweep[str(d)]["recall@1"] for d in sweep],
                 "o-", color=c, lw=2, label=label)
    ax1.set_xscale("log")
    ax1.set_xticks([10, 20, 50, 100])
    ax1.set_xticklabels(["10", "20", "50", "100"])
    ax1.set_xlabel("candidates re-ranked per question (log scale)")
    ax1.set_ylabel("recall@1 (correct answer ranked first)")
    lat = results["latency"].get(results.get("best_reranker"), None) or next(
        iter(results["latency"][k] for k in results["latency"] if k != "bi_encoder_ms_per_query"))
    ax1.set_title(f"How deep to re-rank? (best re-ranker: ~{lat['ms_per_pair']:.1f} ms per pair → "
                  f"{lat['ms_per_query_depth_10']:.0f}–{lat['ms_per_query_depth_100']:.0f} ms per question)", fontsize=10)
    ax1.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.0, 0.62))
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS / "depth_vs_accuracy.png", dpi=150)
    plt.close(fig)


def make_plots(results, bi_name):
    PLOTS.mkdir(exist_ok=True)
    methods_chart(results, bi_name)
    depth_chart(results)
