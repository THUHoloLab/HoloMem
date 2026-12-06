"""Recompute the manuscript's QuALITY tables offline from the packaged records."""

import csv
import json
from pathlib import Path

import numpy as np

from coverage_geometry import coverage_batch


ROOT = Path(__file__).resolve().parent


def csv_rows(name):
    with (ROOT / name).open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def interval(values, axis=None):
    return np.quantile(values, [.025, .975], axis=axis)


def weights(seed, draws, articles):
    return np.random.default_rng(seed).multinomial(articles, [1 / articles] * articles, size=draws)


def main():
    spec = json.loads((ROOT / 'freeze.json').read_text(encoding='utf-8'))
    reference = {row['method']: row for row in csv_rows('quality_reference.csv')}
    records = {(row['method'], row['qid']): row for row in csv_rows('quality_per_question.csv')}
    methods = spec['coverage']['roster']
    focus, baseline = 'mempool_full', 'hybrid_rrf'
    questions = sorted(qid for method, qid in records if method == focus)
    articles = sorted({records[focus, qid]['article'] for qid in questions})
    assert len(records) == len(methods) * len(questions) == 20860
    assert len(questions) == 2086 and len(articles) == 115
    article_index = {article: i for i, article in enumerate(articles)}
    codes = np.array([article_index[records[focus, qid]['article']] for qid in questions])
    article_n = np.bincount(codes, minlength=len(articles))
    sums = np.zeros((len(articles), len(methods), 3), dtype=float)
    scores = {}
    for j, method in enumerate(methods):
        scores[method] = []
        for i, qid in enumerate(questions):
            row = records[method, qid]
            assert row['article'] == articles[codes[i]]
            correct = int(row['correct'])
            assert correct in (0, 1)
            gain = float(row['prior_loss_bits']) - float(row['evidence_loss_bits'])
            cost = float(row['attributed_cost_cny'])
            sums[codes[i], j] += [correct, gain, cost]
            scores[method].append((bool(correct), gain))

    point = sums.sum(axis=0) / len(questions)
    budget = spec['coverage']['reference_budget_cny_per_question']
    phi, volume = coverage_batch(point[None], budget)
    shares = 100 * phi[0] / volume[0]
    draw = weights(spec['coverage_seed'], spec['coverage_draws'], len(articles))
    draws = np.einsum('ba,amk->bmk', draw, sums) / (draw @ article_n)[:, None, None]
    boot_phi, boot_volume = coverage_batch(draws, budget)
    share_ci = interval(100 * boot_phi / boot_volume[:, None], axis=0)
    metric_ci = interval(draws, axis=0)
    rate = spec['cny_per_usd']
    base_index = methods.index(baseline)
    table = []
    for j, method in enumerate(methods):
        a, g, c = point[j]
        ref = reference[method]
        for actual, key in zip([a, g, c, shares[j], *share_ci[:, j]],
                               ['A', 'G', 'C', 'coverage_share_pct', 'coverage_lo_pct', 'coverage_hi_pct']):
            np.testing.assert_allclose(actual, float(ref[key]), rtol=0, atol=1e-9)
        for k, name in enumerate('AGC'):
            np.testing.assert_allclose(metric_ci[:, j, k], [float(ref[f'{name}_lo']), float(ref[f'{name}_hi'])],
                                       rtol=0, atol=1e-9)
        delta_a, delta_g, delta_c = point[j] - point[base_index]
        icib = delta_c / delta_g if delta_g else None
        if icib is not None:
            np.testing.assert_allclose(icib, float(ref['icib_signed']), rtol=0, atol=1e-9)
        table.append(dict(method=method, accuracy_pct=100*a, gain_bits_per_question=g,
                          gain_ci95=metric_ci[:, j, 1].tolist(), usd_per_1000_questions=c*1000/rate,
                          coverage_share_pct=shares[j], coverage_ci95=share_ci[:, j].tolist(),
                          delta_accuracy_pp=100*delta_a, delta_gain_bits_per_question=delta_g,
                          delta_usd_per_1000_questions=delta_c*1000/rate,
                          signed_icib_usd_per_bit=None if icib is None else icib/rate))

    cost_draw = weights(spec['icib_seed'], spec['icib_draws'], len(articles))
    article_delta = sums[:, methods.index(focus)] - sums[:, base_index]
    _, g, c = (cost_draw @ article_delta).T
    upgrade = (g > 0) & (c >= 0)
    icib_interval = interval(c[upgrade] / g[upgrade] / rate).tolist() if upgrade.any() else None
    archived_icib = json.loads(spec['icib_reference']['conditional_upgrade_only_icib_ci95'])
    np.testing.assert_allclose(icib_interval, np.array(archived_icib) / rate, rtol=0, atol=1e-9)

    one, other = (np.array(scores[method]) for method in (focus, baseline))
    x, y = one[:, 0].astype(bool), other[:, 0].astype(bool)
    delta = one[:, 1] - other[:, 1]
    masks = {'all': x | ~x, 'both_correct': x & y, 'both_wrong': ~x & ~y,
             'only_MP_correct': x & ~y, 'only_other_correct': ~x & y, 'same_correctness': x == y}
    paired_reference = {row['subset']: row for row in csv_rows('paired_reference.csv')
                        if row['comparator'] == baseline}
    paired = {}
    draw = weights(spec['paired_seed'], spec['paired_draws'], len(articles))
    for name, mask in masks.items():
        values = delta[mask]
        count = draw @ np.bincount(codes[mask], minlength=len(articles))
        total = draw @ np.bincount(codes[mask], weights=values, minlength=len(articles))
        ci = interval(total[count > 0] / count[count > 0]).tolist()
        stats = dict(n=len(values), mean=float(values.mean()), median=float(np.median(values)), ci95=ci,
                     abs_at_least_half_bit=int((np.abs(values) >= .5).sum()),
                     contribution=float(values.sum()/len(questions)))
        ref = paired_reference[name]
        assert stats['n'] == int(ref['n'])
        np.testing.assert_allclose([stats['mean'], stats['median'], *ci, stats['contribution']],
                                   [float(ref[k]) for k in ('mean','median','ci_lo','ci_hi','contribution')],
                                   rtol=0, atol=1e-9)
        paired[name] = stats

    print(json.dumps(dict(questions=len(questions), articles=len(articles), quality=table,
                          mempool_icib_conditional_ci95_usd_per_bit=icib_interval,
                          valid_icib_draws=int(upgrade.sum()), paired_vs_rrf=paired),
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
