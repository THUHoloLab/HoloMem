"""S-grade & A-grade pure-ledger sensitivity analyses (0 GPU cost):
1. Lower-bound truncated demand space (A_min, G_min) Shapley shares & crossover B*.
2. Cross-session cost-variance propagation via joint Cluster Bootstrap + Monte Carlo cost perturbation.
"""

import csv
import json
from pathlib import Path

import numpy as np

REPRO_ROOT = Path(__file__).resolve().parents[1] / "reproduction"


def coverage_batch_truncated(points, budget, a_min=0.0, g_min=0.0):
    """Exact Shapley allocations for truncated demand space [a_min, A_m] x [g_min, G_m] x [0, B - C_m]."""
    points = np.asarray(points, dtype=float)
    batch, n, _ = points.shape
    phi = np.zeros((batch, n), dtype=float)
    union = np.zeros(batch, dtype=float)
    for mask in range(1, 1 << n):
        ids = [j for j in range(n) if mask & (1 << j)]
        subset = points[:, ids, :]
        a = np.maximum(0.0, subset[:, :, 0].min(axis=1) - a_min)
        g = np.maximum(0.0, subset[:, :, 1].min(axis=1) - g_min)
        cost_width = np.maximum(0.0, budget - subset[:, :, 2].max(axis=1))
        dividend = (1 if len(ids) % 2 else -1) * a * g * cost_width
        union += dividend
        phi[:, ids] += dividend[:, None] / len(ids)
    phi = np.maximum(0.0, phi)
    return phi, union


def find_crossover_b(point, idx_mp, idx_rrf, a_min=0.0, g_min=0.0):
    lo, hi = float(point[idx_mp, 2]) + 1e-4, 12.0
    phi_hi, vol_hi = coverage_batch_truncated(point[None], hi, a_min=a_min, g_min=g_min)
    if vol_hi[0] <= 0 or phi_hi[0, idx_mp] <= phi_hi[0, idx_rrf]:
        return float("nan")
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        phi, vol = coverage_batch_truncated(point[None], mid, a_min=a_min, g_min=g_min)
        if vol[0] > 0 and phi[0, idx_mp] > phi[0, idx_rrf]:
            hi = mid
        else:
            lo = mid
    return hi


def main():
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
    rate = spec["cny_per_usd"]

    sums = np.zeros((len(articles), len(methods), 3), dtype=float)
    for j, m in enumerate(methods):
        for i, qid in enumerate(questions):
            r = records[m, qid]
            correct = int(r["correct"])
            gain = float(r["prior_loss_bits"]) - float(r["evidence_loss_bits"])
            cost_usd_1k = (float(r["attributed_cost_cny"]) / rate) * 1000.0
            sums[codes[i], j] += [correct, gain, cost_usd_1k]

    point = sums.sum(axis=0) / len(questions)
    rng = np.random.default_rng(spec["coverage_seed"])
    draw = rng.multinomial(len(articles), [1.0 / len(articles)] * len(articles), size=spec["coverage_draws"])
    draws = np.einsum("ba,amk->bmk", draw, sums) / (draw @ art_n)[:, None, None]

    idx_mp = methods.index("mempool_full")
    idx_rrf = methods.index("hybrid_rrf")
    idx_rerank = methods.index("llm_rerank")
    idx_mem0 = methods.index("mem0")
    idx_bm25 = methods.index("bm25")

    print("=== 1. Lower-Bound Truncation Sensitivity (B = 10.0 USD/1k) ===")
    for a_min, g_min in [(0.0, 0.0), (0.70, 0.50), (0.75, 0.90)]:
        phi, vol = coverage_batch_truncated(point[None], 10.0, a_min=a_min, g_min=g_min)
        shares = 100.0 * phi[0] / vol[0]
        b_phi, b_vol = coverage_batch_truncated(draws, 10.0, a_min=a_min, g_min=g_min)
        b_shares = 100.0 * b_phi / b_vol[:, None]
        ci = np.quantile(b_shares, [0.025, 0.975], axis=0)
        b_star = find_crossover_b(point, idx_mp, idx_rrf, a_min=a_min, g_min=g_min)
        print(f"\nThreshold (A_min={a_min:.2f}, G_min={g_min:.2f}) | Crossover B* = {b_star:.2f} USD/1k:")
        for idx in [idx_bm25, idx_rrf, idx_rerank, idx_mem0, idx_mp]:
            print(f"  {methods[idx]:15s}: {shares[idx]:6.3f}%  [{ci[0, idx]:6.3f}, {ci[1, idx]:6.3f}]")

    print("\n=== 2. Cross-Session Cost-Variance Monte Carlo Propagation (B = 10.0 USD/1k) ===")
    mc_rng = np.random.default_rng(20261130)
    for sigma in [0.15, 0.25]:
        # Independent multiplicative log-normal cost noise per method per bootstrap draw
        # (mean-preserving: exp(N(-0.5*s^2, s^2)))
        z = mc_rng.normal(loc=-0.5 * sigma * sigma, scale=sigma, size=(draws.shape[0], len(methods)))
        mult = np.exp(z)
        pert = draws.copy()
        pert[:, :, 2] = draws[:, :, 2] * mult
        b_phi, b_vol = coverage_batch_truncated(pert, 10.0, a_min=0.0, g_min=0.0)
        b_shares = 100.0 * b_phi / b_vol[:, None]
        ci = np.quantile(b_shares, [0.025, 0.975], axis=0)
        rank1_rate = 100.0 * np.mean(np.argmax(b_shares, axis=1) == idx_mp)

        # Estimate B* distribution on 500 draws for speed
        b_stars = []
        for k in range(500):
            bs = find_crossover_b(pert[k], idx_mp, idx_rrf, a_min=0.0, g_min=0.0)
            if not np.isnan(bs):
                b_stars.append(bs)
        b_lo, b_med, b_hi = np.quantile(b_stars, [0.025, 0.50, 0.975])

        print(f"\nCost perturbation sigma = {int(sigma*100)}% (log-normal, 5,000 joint draws):")
        print(f"  MemPool rank-1 probability: {rank1_rate:.2f}%")
        print(f"  Crossover B* median [95% CI]: {b_med:.2f} [{b_lo:.2f}, {b_hi:.2f}] USD/1k")
        for idx in [idx_rrf, idx_rerank, idx_mem0, idx_mp]:
            print(f"  {methods[idx]:15s}: 95% CI [{ci[0, idx]:6.3f}, {ci[1, idx]:6.3f}]")


if __name__ == "__main__":
    main()
