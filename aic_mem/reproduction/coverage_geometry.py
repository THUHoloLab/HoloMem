# Exact function copied from outputs/mempool-coverage-score-v1-20261026/review/statistics/bootstrap_coverage.py.
import numpy as np

def coverage_batch(points, budget):
    """Return exact Shapley allocations and union volumes for [batch,n,3].

    Coverage game: inclusion-exclusion expresses it as a sum of unanimity
    games with dividend (-1)^(|T|+1)*intersection_volume(T). Each dividend
    is divided equally among members of T by the Shapley allocation.
    """
    points = np.asarray(points, dtype=float)
    batch, n, _ = points.shape
    phi = np.zeros((batch, n), dtype=float)
    union = np.zeros(batch, dtype=float)
    for mask in range(1, 1 << n):
        ids = [j for j in range(n) if mask & (1 << j)]
        subset = points[:, ids, :]
        a = np.maximum(0, subset[:, :, 0].min(axis=1))
        g = np.maximum(0, subset[:, :, 1].min(axis=1))
        cost_width = np.maximum(0, budget - subset[:, :, 2].max(axis=1))
        dividend = (1 if len(ids) % 2 else -1) * a * g * cost_width
        union += dividend
        phi[:, ids] += dividend[:, None] / len(ids)
    assert np.all(phi >= -1e-11), phi.min()
    # Only round-off is clipped; economic or statistical negatives are not.
    phi = np.maximum(0, phi)
    np.testing.assert_allclose(phi.sum(axis=1), union, rtol=1e-10, atol=1e-11)
    assert np.all(union > 0)
    return phi, union
