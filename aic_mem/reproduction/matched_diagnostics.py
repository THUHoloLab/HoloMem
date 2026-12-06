"""Reproduce the joint-error and matched-session diagnostics from local numeric records."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
MEM, RRF, EMPTY = "mempool_full", "hybrid_rrf", "no_memory"


def error_controls(scores):
    records = ROOT / "presubmission"
    gold = json.loads((records / "keys.json").read_text())
    empty = {row["qid"]: row["label"] for row in json.loads((records / "empty.json").read_text())}
    joint = {qid for qid, arms in scores.items() if all(int(arms[m]["correct"]) == 0 for m in (MEM, RRF))}
    assert set(empty) == set(scores) == set(gold)
    packing = Counter()
    articles = set()
    changed_questions = {}
    for row in json.loads((records / "packing.json").read_text()):
        qid = row["qid"]
        if qid in joint:
            correct = [row["arms"][a]["label"] == gold[qid] for a in ("anchors", "anchor_first", "interleaved")]
            pattern = "".join("1" if x else "0" for x in correct)
            packing[pattern] += 1
            if len(set(correct)) > 1:
                changed_questions[qid] = pattern
            articles.add(row["article"])
    return {
        "empty_correct": sum(empty[q] == gold[q] for q in joint),
        "empty_incorrect": sum(empty[q] != gold[q] for q in joint),
        "packing_articles": len(articles),
        "questions_with_packing_disagreement": changed_questions,
        "packing_patterns_anchors_only_anchors_first_interleaved": dict(sorted(packing.items())),
    }


def joint_errors():
    scores = defaultdict(dict)
    with (ROOT / "quality_per_question.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["method"] in (MEM, RRF):
                scores[row["qid"]][row["method"]] = row
    probs = defaultdict(dict)
    with (ROOT / "major/raw_four_labels.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            labels = {a: math.exp(float(row["logp_" + a])) for a in "ABCD"}
            total = sum(labels.values())
            gold = row["gold"]
            probs[row["qid"]][row["arm"]] = (gold, labels[gold]/total,
                max(v for a,v in labels.items() if a != gold)/total)
    assert set(scores) == set(probs) and len(scores) == 2086
    counts = Counter()
    deltas = []
    for qid, arms in scores.items():
        if any(int(arms[m]["correct"]) for m in (MEM, RRF)):
            continue
        m,r,e = (probs[qid][a] for a in (MEM,RRF,EMPTY))
        assert m[0] == r[0] == e[0]
        delta = math.log2(m[1]/r[1])
        archive = float(arms[RRF]["evidence_loss_bits"])-float(arms[MEM]["evidence_loss_bits"])
        assert abs(delta-archive) < 1e-7
        deltas.append(delta)
        if delta > 0:
            counts["positive"] += 1
            counts["positive_and_above_empty"] += m[1] > e[1]
            counts["positive_and_below_empty"] += m[1] < e[1]
            counts["positive_and_below_max_distractor"] += m[1] < m[2]
            counts["positive_and_lower_max_distractor_than_RRF"] += m[2] < r[2]
    assert len(deltas) == 216 and round(mean(deltas), 3) == .798
    return dict(counts, n=len(deltas), mean_delta=mean(deltas), controls=error_controls(scores))


def service_sessions():
    records = [json.loads(p.read_text()) for p in sorted((ROOT/"review/records").glob("question_*.json"))]
    early = {r["id"]:r["cost"][MEM] for r in records}
    passes = [json.loads(p.read_text()) for p in sorted((ROOT/"major").glob("cost_pass_*.json"))]
    ids = [r["id"] for r in passes[0]]
    assert len(set(ids)) == len(ids) == 18 and len(passes) == 3
    assert all({r["id"] for r in run} == set(ids) for run in passes)
    repeated = [{r["id"]:r["methods"][MEM] for r in run} for run in passes]
    tokens = {k:early[k]["answer"]["input_tokens"] for k in ids}
    cutoff = median(tokens.values())
    delta = {k: {s:early[k][s]["seconds"]-mean(run[k][key] for run in repeated)
                 for s,key in [("selector","selection_seconds"),("answer","answer_seconds")]} for k in ids}
    out = {"cutoff_answer_input_tokens":cutoff}
    for group, subset in [("all",ids),("shorter",[k for k in ids if tokens[k]<=cutoff]),
                           ("longer",[k for k in ids if tokens[k]>cutoff])]:
        out[group] = dict(n=len(subset), **{s:mean(delta[k][s] for k in subset) for s in ("selector","answer")})
    return out


if __name__ == "__main__":
    print(json.dumps({"joint_errors":joint_errors(),"service_sessions":service_sessions()},indent=2))