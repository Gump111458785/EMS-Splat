# SPDX-License-Identifier: MIT
"""Sequence-cluster inference for paired scene errors."""
import numpy as np

SEED = 2026
REPS = 10_000
KEY = ('subject', 'action', 'subaction', 'image_id')


class Bootstrap:
    def __init__(self, ids, *, reps=REPS):
        assert len(set(ids)) == len(ids) and ids
        groups = {g: j for j, g in enumerate(dict.fromkeys(i[:3] for i in ids))}
        self.group = np.array([groups[i[:3]] for i in ids])
        cols = len(groups)
        assert cols >= 2
        sampled = np.random.default_rng(SEED).integers(0, cols, size=(reps, cols))
        self.weights = np.stack([np.bincount(row, minlength=cols) for row in sampled])
        self.n = len(ids)
        self.clusters = cols

    def _median(self, delta, w):
        order = np.argsort(delta, kind='stable')
        actual = w[:, self.group[order]]
        cumulative = actual.cumsum(axis=1)
        total = cumulative[:, -1]
        lo = (cumulative <= ((total - 1) // 2)[:, None]).sum(axis=1)
        hi = (cumulative <= (total // 2)[:, None]).sum(axis=1)
        return (delta[order[lo]] + delta[order[hi]]) / 2.0

    def contrast(self, conditions):
        """Each condition has seed x frame errors, with duplicate masks removed upstream."""
        point, draws = [], []
        for base, candidate in conditions:
            base, candidate = np.asarray(base, float), np.asarray(candidate, float)
            assert base.shape == candidate.shape and base.shape[1:] == (self.n,)
            assert np.isfinite(base).all() and np.isfinite(candidate).all()
            improvement = base - candidate
            # Each mask has its own paired baseline denominator within a draw.
            gain = improvement.mean(1)
            assert (base.mean(1) > 0).all()
            point.append([gain.mean(), (100 * gain / base.mean(1)).mean(), np.median(improvement, axis=1).mean()])
            count = np.bincount(self.group, minlength=self.clusters)
            denominator = self.weights @ count
            sims = []
            for b, d in zip(base, improvement, strict=True):
                bsum = self.weights @ np.bincount(self.group, weights=b, minlength=self.clusters)
                dsum = self.weights @ np.bincount(self.group, weights=d, minlength=self.clusters)
                assert (bsum > 0).all()
                med = np.concatenate([self._median(d, self.weights[i:i+128]) for i in range(0, len(self.weights), 128)])
                sims.append(np.column_stack((dsum / denominator, 100 * dsum / bsum, med)))
            draws.append(np.mean(sims, axis=0))
        values = np.mean(point, axis=0)
        distribution = np.mean(draws, axis=0)
        ci95 = np.percentile(distribution, [2.5, 97.5], axis=0)
        ci975 = np.percentile(distribution, [1.25, 98.75], axis=0)
        return {key: {'point': float(values[j]), 'ci95': ci95[:, j].tolist(), 'ci975': ci975[:, j].tolist()}
                for j, key in enumerate(('absolute_mm', 'relative_percent', 'median_mm'))}
