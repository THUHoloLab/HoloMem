"""Generate the publication-grade Budget-Sensitivity Curve (Major Comment 3)
and exact exogenous-budget (B=5.0, 10.0 USD/1k) Shapley shares with 95% cluster-bootstrap CIs.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPRO_ROOT = Path(__file__).resolve().parents[1] / "reproduction"
sys.path.insert(0, str(REPRO_ROOT))
from coverage_geometry import coverage_batch


def load_data():
    spec = json.loads((REPRO_ROOT / "freeze.json").read_text(encoding="utf-8"))
    with (REPRO_ROOT / "quality_per_question.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    records = {(r["method"], r["qid"]): r for r in rows}
    methods = spec["coverage"]["roster"]
    questions = sorted(qid for m, qid in records if m == "mempool_full")
    articles = sorted({records["mempool_full", qid]["article"] for qid in questions})
    art_idx = {a: i for i, a in enumerate(articles)}
    codes = np.array([art_idx[records["mempool_full", qid]["article"]] for qid in questions])
    art_n = np.bincount(codes, minlength=len(articles))

    sums = np.zeros((len(articles), len(methods), 3), dtype=float)
    rate = spec["cny_per_usd"]  # CNY per USD (1 USD = rate CNY)
    # Convert attributed_cost_cny per question -> USD per 1,000 questions
    for j, m in enumerate(methods):
        for i, qid in enumerate(questions):
            r = records[m, qid]
            correct = int(r["correct"])
            gain = float(r["prior_loss_bits"]) - float(r["evidence_loss_bits"])
            cost_usd_per_1k = (float(r["attributed_cost_cny"]) / rate) * 1000.0
            sums[codes[i], j] += [correct, gain, cost_usd_per_1k]

    point = sums.sum(axis=0) / len(questions)
    return spec, methods, articles, art_n, sums, point


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPRO_ROOT.parent / "figures")
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    spec, methods, articles, art_n, sums, point = load_data()
    # Verify USD/1k matches Table 1 (e.g., MemPool = 2.255, Mem0 = 7.296)
    print("Method costs (USD / 1k queries):")
    for m, p in zip(methods, point):
        print(f"  {m:22s}: A={p[0]*100:.2f}%, G={p[1]:.3f}, C={p[2]:.3f}")

    # 1. Exact bootstrap CIs at B = 5.0 and B = 10.0 USD/1k
    rng = np.random.default_rng(spec["coverage_seed"])
    draw = rng.multinomial(len(articles), [1 / len(articles)] * len(articles), size=spec["coverage_draws"])
    draws = np.einsum("ba,amk->bmk", draw, sums) / (draw @ art_n)[:, None, None]

    for B in [5.0, 10.0]:
        phi, vol = coverage_batch(point[None], B)
        shares = 100.0 * phi[0] / vol[0]
        b_phi, b_vol = coverage_batch(draws, B)
        ci = np.quantile(100.0 * b_phi / b_vol[:, None], [0.025, 0.975], axis=0)
        print(f"\n=== Exogenous Budget B = {B:.1f} USD/1k ===")
        for j, m in enumerate(methods):
            print(f"  {m:22s}: {shares[j]:6.3f}%  [{ci[0, j]:6.3f}, {ci[1, j]:6.3f}]")

    # 2. Continuous Budget-Sensitivity Curve B in [0.20, 12.00]
    B_grid = np.concatenate([
        np.linspace(0.20, 1.00, 40, endpoint=False),
        np.linspace(1.00, 4.00, 120, endpoint=False),
        np.linspace(4.00, 12.00, 161),
    ])
    curve = np.zeros((len(B_grid), len(methods)), dtype=float)
    for idx, B in enumerate(B_grid):
        phi, vol = coverage_batch(point[None], float(B))
        curve[idx] = 100.0 * phi[0] / vol[0]

    # Locate exact crossover where MemPool overtakes RRF
    idx_mp = methods.index("mempool_full")
    idx_rrf = methods.index("hybrid_rrf")
    idx_rerank = methods.index("llm_rerank")
    idx_bge = methods.index("bge_small_dense_rag")
    idx_mem0 = methods.index("mem0")
    idx_raptor = methods.index("raptor")

    overtake_rrf_idx = np.where(curve[:, idx_mp] > curve[:, idx_rrf])[0][0]
    B_overtake_rrf = B_grid[overtake_rrf_idx]
    share_overtake_rrf = curve[overtake_rrf_idx, idx_mp]
    print(f"\nExact crossover (MemPool > RRF): B = {B_overtake_rrf:.2f} USD/1k (share = {share_overtake_rrf:.2f}%)")

    # 3. Plot publication-grade figure (Elsevier / IP&M clean academic style)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=300)

    series = [
        (idx_mp, "MemPool (Ours)", "#C0392B", "-", 2.4, 5),
        (idx_rerank, "LLM rerank", "#2874A6", "-", 1.8, 4),
        (idx_rrf, "RRF", "#1E8449", "--", 1.8, 4),
        (idx_bge, "BGE-small Dense", "#D4AC0D", "-.", 1.5, 3),
        (idx_mem0, "Mem0", "#7D3C98", ":", 1.8, 3),
        (idx_raptor, "RAPTOR", "#7F8C8D", ":", 1.5, 2),
    ]

    for m_idx, label, color, ls, lw, z in series:
        ax.plot(B_grid, curve[:, m_idx], label=label, color=color, linestyle=ls, linewidth=lw, zorder=z)

    # Vertical reference lines
    ax.axvline(B_overtake_rrf, color="#C0392B", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.scatter([B_overtake_rrf], [share_overtake_rrf], color="#C0392B", s=28, zorder=6)
    ax.annotate(
        f"Crossover\n($B\\approx${B_overtake_rrf:.2f})",
        xy=(B_overtake_rrf, share_overtake_rrf),
        xytext=(B_overtake_rrf - 1.15, 26.8),
        fontsize=8.2,
        color="#922B21",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#922B21", lw=0.9, connectionstyle="arc3,rad=-0.12"),
    )

    ax.axvline(7.296, color="#7D3C98", linestyle=":", linewidth=1.0, alpha=0.65)
    ax.text(7.296 - 0.15, 33.8, "Max cost\n($B=7.296$)", ha="right", va="top", fontsize=7.8, color="#5B2C6F")

    ax.axvline(10.0, color="#2C3E50", linestyle="-.", linewidth=1.0, alpha=0.65)
    ax.text(10.0 + 0.15, 33.8, "Exogenous\n($B=10.0$)", ha="left", va="top", fontsize=7.8, color="#2C3E50")

    ax.set_xlim(0.2, 12.0)
    ax.set_ylim(0, 36)
    ax.set_xlabel("Budget Upper Bound $B$ (USD / 1,000 queries)")
    ax.set_ylabel("Shapley Coverage Share (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.80), frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    fig.tight_layout()
    pdf_path = output / "budget_sensitivity_curve.pdf"
    png_path = output / "budget_sensitivity_curve.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=220)
    print(f"\nSaved figures to:\n  {pdf_path}\n  {png_path}")


if __name__ == "__main__":
    main()
