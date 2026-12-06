"""Major Comment 2: Cross-Reader Robustness Verification on QuALITY Subset.

Evaluates a secondary reader model (e.g., Llama-3.1-8B-Instruct or Qwen2.5-14B-Instruct)
on a stratified QuALITY subset (or the 301-question packing cohort) to verify:
  1. Rank stability of A_m and G_m across memory systems (Spearman rho & Kendall tau vs Qwen3.6-27B).
  2. Persistence of both-wrong probability differentiation (Delta G > 0 for MemPool vs RRF).
  3. Cross-model consistency of Anchors-first vs Interleaved packing trade-off.

Input JSONL format (one record per question):
{
  "qid": "q_20048_...",
  "article": "20048",
  "question_with_options": "...",
  "gold": "B",
  "contexts": {
    "rrf": "...",
    "llm_rerank": "...",
    "mem0": "...",
    "mempool": "...",
    "interleaved": "..."   // optional packing variant
  }
}

Usage:
  python run_major2_cross_reader_robustness.py \
      --input quality_subset_301.jsonl \
      --base-url http://localhost:8000/v1 \
      --api-key EMPTY \
      --model meta-llama/Llama-3.1-8B-Instruct \
      --output major2_cross_reader_results.json
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from openai import OpenAI
from scipy.stats import kendalltau, spearmanr


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduction"))
from option_label import label

LABELS = ("A", "B", "C", "D")
PRIMARY_G_REF = {
    "rrf": 1.138,
    "llm_rerank": 1.260,
    "mem0": 1.173,
    "mempool": 1.511,
}


def query_mcq_and_logprobs(client: OpenAI, model: str, context: str, question_block: str) -> Tuple[str, Dict[str, float]]:
    sys_msg = (
        "Read the retrieved evidence carefully and answer the multiple-choice question.\n"
        "Answer with only the correct option letter (A, B, C, or D).\n\n"
        f"Evidence:\n{context if context else '(No evidence retrieved)'}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": question_block},
        ],
        temperature=0.0,
        max_tokens=1,
        logprobs=True,
        top_logprobs=20,
    )
    choice = resp.choices[0]
    pred = label(choice.message.content or "")
    top = choice.logprobs.content[0].top_logprobs if (choice.logprobs and choice.logprobs.content) else []

    raw_lp = {}
    for item in top or []:
        tok = item.token.strip().upper()
        if tok in LABELS and math.isfinite(item.logprob) and -9999 < item.logprob <= 0:
            raw_lp[tok] = max(raw_lp.get(tok, -math.inf), item.logprob)
    missing = set(LABELS) - raw_lp.keys()
    if missing:
        raise ValueError(f"Missing option log probabilities for {sorted(missing)} on question {question_block!r}")

    m = max(raw_lp.values())
    exps = {k: math.exp(v - m) for k, v in raw_lp.items()}
    total = sum(exps.values())
    probs = {k: max(v / total, 1e-12) for k, v in exps.items()}
    return pred, probs


def cluster_bootstrap_ci(values: np.ndarray, articles: List[str], n_boot: int = 5000, seed: int = 20261129):
    uniq = sorted(set(articles))
    a_idx = {a: i for i, a in enumerate(uniq)}
    by_a = [[] for _ in uniq]
    for v, a in zip(values, articles):
        by_a[a_idx[a]].append(v)
    sums = np.array([sum(xs) for xs in by_a], dtype=float)
    cnts = np.array([len(xs) for xs in by_a], dtype=float)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(uniq), [1.0 / len(uniq)] * len(uniq), size=n_boot)
    boot = (w @ sums) / (w @ cnts)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(np.mean(values)), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", default="major2_cross_reader_results.json")
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]

    items = []
    for r in rows:
        gold = r["gold"].strip().upper()
        _, p0 = query_mcq_and_logprobs(client, args.model, "", r["question_with_options"])
        p0_gold = p0[gold]
        m_out = {}
        for m, ctx in r["contexts"].items():
            pred, pm = query_mcq_and_logprobs(client, args.model, ctx, r["question_with_options"])
            gain = math.log2(pm[gold]) - math.log2(p0_gold)
            m_out[m] = {"pred": pred, "correct": int(pred == gold), "gain_bits": gain}
        items.append({"qid": r["qid"], "article": r["article"], "gold": gold, "methods": m_out})

    articles = [x["article"] for x in items]
    methods = sorted(items[0]["methods"].keys())
    summary = {"n": len(items), "secondary_reader": args.model, "methods": {}}

    for m in methods:
        acc = np.array([x["methods"][m]["correct"] for x in items], dtype=float)
        gs = np.array([x["methods"][m]["gain_bits"] for x in items], dtype=float)
        mean_g, lo_g, hi_g = cluster_bootstrap_ci(gs, articles)
        summary["methods"][m] = {
            "A_pct": float(100.0 * acc.mean()),
            "G_mean": mean_g,
            "G_ci95": [lo_g, hi_g],
        }

    # Rank correlation against Qwen3.6-27B primary G ranking
    shared = [m for m in PRIMARY_G_REF if m in summary["methods"]]
    if len(shared) >= 3:
        ref_vec = [PRIMARY_G_REF[m] for m in shared]
        sec_vec = [summary["methods"][m]["G_mean"] for m in shared]
        rho, p_rho = spearmanr(ref_vec, sec_vec)
        tau, p_tau = kendalltau(ref_vec, sec_vec)
        summary["rank_correlation_vs_primary_G"] = {
            "methods": shared,
            "spearman_rho": float(rho),
            "spearman_p": float(p_rho),
            "kendall_tau": float(tau),
            "kendall_p": float(p_tau),
        }

    # Both-wrong diagnostic (MemPool vs RRF)
    if "mempool" in methods and "rrf" in methods:
        bw_diffs, bw_arts = [], []
        for x in items:
            mp, rrf = x["methods"]["mempool"], x["methods"]["rrf"]
            if mp["correct"] == 0 and rrf["correct"] == 0:
                bw_diffs.append(mp["gain_bits"] - rrf["gain_bits"])
                bw_arts.append(x["article"])
        if bw_diffs:
            m_bw, lo_bw, hi_bw = cluster_bootstrap_ci(np.array(bw_diffs), bw_arts)
            summary["both_wrong_mempool_minus_rrf"] = {
                "n_both_wrong": len(bw_diffs),
                "mean_delta_G": m_bw,
                "ci95": [lo_bw, hi_bw],
            }

    # Anchors-first vs Interleaved check
    if "mempool" in methods and "interleaved" in methods:
        acc_diff = np.array([100.0 * (x["methods"]["mempool"]["correct"] - x["methods"]["interleaved"]["correct"]) for x in items])
        g_diff = np.array([x["methods"]["mempool"]["gain_bits"] - x["methods"]["interleaved"]["gain_bits"] for x in items])
        ma, loa, hia = cluster_bootstrap_ci(acc_diff, articles)
        mg, log, hig = cluster_bootstrap_ci(g_diff, articles)
        summary["anchors_first_minus_interleaved"] = {
            "delta_A_pp": ma,
            "delta_A_ci95": [loa, hia],
            "delta_G_bits": mg,
            "delta_G_ci95": [log, hig],
        }

    Path(args.output).write_text(json.dumps({"summary": summary, "items": items}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
