"""Major Comment 1: Open-Domain Proxy Information Gain (G_judge) & Cross-Family Judge Check.

Evaluates AIC-Mem's proxy information gain on open-ended QA benchmarks (LoCoMo / LongMemEval-S)
using a calibrated judge model's first-token log-probabilities for Yes vs. No equivalence judgments:

    p_judge(Yes | q, y_hat) = softmax(l_Yes, l_No)[Yes]
    g_judge(m, i) = log2 p_judge(Yes | q_i, y_hat_{m,i}) - log2 p_judge(Yes | q_i, y_hat_{0,i})

Input JSONL format (one record per question):
{
  "qid": "sample_001",
  "cluster": "conv_1",
  "question": "...",
  "gold_answer": "...",
  "empty_answer": "...",
  "methods": {"rrf": "...", "mempool": "..."},
  "orig_judge": {"rrf": 0, "mempool": 1}   // optional: original binary judge labels for Cohen's kappa
}

Usage:
  python run_major1_open_domain_proxy_gain.py \
      --input open_qa_200.jsonl \
      --base-url http://localhost:8000/v1 \
      --api-key EMPTY \
      --model meta-llama/Llama-3.3-70B-Instruct \
      --output major1_proxy_gain_results.json
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from openai import OpenAI


JUDGE_SYSTEM = (
    "You are an impartial factual equivalence judge. Given a question, a reference answer, "
    "and a candidate answer, decide whether the candidate answer is factually correct and "
    "semantically equivalent to the reference answer. Respond with only 'Yes' or 'No'."
)


def extract_yes_no_prob(client: OpenAI, model: str, question: str, gold: str, cand: str) -> Tuple[str, float]:
    user_msg = (
        f"Question: {question}\n"
        f"Reference Answer: {gold}\n"
        f"Candidate Answer: {cand}\n\n"
        "Is the candidate answer factually correct? Answer with only Yes or No."
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        max_tokens=1,
        logprobs=True,
        top_logprobs=20,
    )
    choice = resp.choices[0]
    text = (choice.message.content or "").strip()
    top = choice.logprobs.content[0].top_logprobs if (choice.logprobs and choice.logprobs.content) else []

    observed = {}
    for item in top or []:
        token = item.token.strip().lower()
        if token in ("yes", "no") and math.isfinite(item.logprob) and -9999 < item.logprob <= 0:
            observed[token] = max(item.logprob, observed.get(token, -math.inf))
    missing = {"yes", "no"} - observed.keys()
    if missing:
        raise ValueError(f"Missing judge log probabilities for {sorted(missing)} on question {question!r}")
    peak = max(observed.values())
    ey = math.exp(observed["yes"] - peak)
    en = math.exp(observed["no"] - peak)
    p_yes = max(min(ey / (ey + en), 1.0 - 1e-9), 1e-9)
    return text, p_yes


def cohen_kappa(y1: List[int], y2: List[int]) -> float:
    a1, a2 = np.asarray(y1, dtype=int), np.asarray(y2, dtype=int)
    po = float(np.mean(a1 == a2))
    p_yes = float(np.mean(a1 == 1) * np.mean(a2 == 1))
    p_no = float(np.mean(a1 == 0) * np.mean(a2 == 0))
    pe = p_yes + p_no
    return (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else 1.0


def cluster_bootstrap_ci(values: np.ndarray, clusters: List[str], n_boot: int = 5000, seed: int = 20261129):
    uniq = sorted(set(clusters))
    c_idx = {c: i for i, c in enumerate(uniq)}
    by_c = [[] for _ in uniq]
    for v, c in zip(values, clusters):
        by_c[c_idx[c]].append(v)
    sums = np.array([sum(xs) for xs in by_c], dtype=float)
    cnts = np.array([len(xs) for xs in by_c], dtype=float)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(uniq), [1.0 / len(uniq)] * len(uniq), size=n_boot)
    boot = (w @ sums) / (w @ cnts)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(np.mean(values)), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="JSONL file with open-domain QA answers")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", required=True)
    ap.add_argument("--baseline", default="rrf")
    ap.add_argument("--focus", default="mempool")
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--output", default="major1_proxy_gain_results.json")
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[: args.max_samples]

    per_item = []
    orig_labels, new_labels = [], []

    for r in rows:
        q, gold = r["question"], r["gold_answer"]
        _, p0 = extract_yes_no_prob(client, args.model, q, gold, r.get("empty_answer", "I do not know."))
        m_res = {}
        for m, ans in r["methods"].items():
            txt, pm = extract_yes_no_prob(client, args.model, q, gold, ans)
            g = math.log2(pm) - math.log2(p0)
            pred_bin = 1 if pm >= 0.5 else 0
            m_res[m] = {"p_yes": pm, "g_judge": g, "pred_bin": pred_bin, "raw": txt}
            if "orig_judge" in r and m in r["orig_judge"]:
                orig_labels.append(int(r["orig_judge"][m]))
                new_labels.append(pred_bin)
        per_item.append({"qid": r["qid"], "cluster": r.get("cluster", r["qid"]), "p0": p0, "methods": m_res})

    summary = {"n": len(per_item), "judge_model": args.model, "methods": {}}
    if orig_labels:
        summary["cohen_kappa_vs_orig_judge"] = cohen_kappa(orig_labels, new_labels)
        summary["raw_agreement_vs_orig_judge"] = float(np.mean(np.array(orig_labels) == np.array(new_labels)))

    clusters = [x["cluster"] for x in per_item]
    method_names = sorted(per_item[0]["methods"].keys())
    for m in method_names:
        gs = np.array([x["methods"][m]["g_judge"] for x in per_item])
        acc = np.array([x["methods"][m]["pred_bin"] for x in per_item], dtype=float)
        mean_g, lo_g, hi_g = cluster_bootstrap_ci(gs, clusters)
        summary["methods"][m] = {
            "judge_acc_pct": float(100.0 * acc.mean()),
            "G_judge_mean": mean_g,
            "G_judge_ci95": [lo_g, hi_g],
        }

    # Both-wrong diagnostic slice (focus vs baseline)
    if args.focus in method_names and args.baseline in method_names:
        bw_diffs, bw_clusters = [], []
        for x in per_item:
            fm, bm = x["methods"][args.focus], x["methods"][args.baseline]
            if fm["pred_bin"] == 0 and bm["pred_bin"] == 0:
                bw_diffs.append(fm["g_judge"] - bm["g_judge"])
                bw_clusters.append(x["cluster"])
        if bw_diffs:
            m_bw, lo_bw, hi_bw = cluster_bootstrap_ci(np.array(bw_diffs), bw_clusters)
            summary["both_wrong_delta_G_judge"] = {
                "n_both_wrong": len(bw_diffs),
                "mean": m_bw,
                "ci95": [lo_bw, hi_bw],
            }

    Path(args.output).write_text(json.dumps({"summary": summary, "items": per_item}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
