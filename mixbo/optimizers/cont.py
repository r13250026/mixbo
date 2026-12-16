from __future__ import annotations

import numpy as np

from .base import AcqOptimizer


class ContinuousSearch(AcqOptimizer):
    """Continuous-only acquisition search for a *fixed* categorical part (used by CoCaBO).
    Half the budget on uniform samples in the TR box, the rest on shrinking Gaussian perturbations
    around the current top-k.  Gradient-free, same evaluation budget as the other optimisers."""

    def __init__(self, space, rng, max_evals=1000, top_k=5, rounds=5, **kw):
        self.top_k, self.rounds = top_k, rounds
        super().__init__(space, rng, max_evals)

    def optimize(self, acq, X_obs, tr, cat_row=None):
        self._begin()
        sp, nc = self.space, self.space.n_cont
        cat = np.asarray(cat_row, dtype=float)
        n1 = max(1, self.max_evals // 2)
        lo, hi = tr.box()
        C = np.empty((n1, sp.dim))
        C[:, :nc] = lo + (hi - lo) * self.rng.random((n1, nc))
        C[:, nc:] = cat
        X1, s1 = self._score(acq, C)
        k = min(self.top_k, len(s1))
        top = X1[np.argsort(-s1)[:k]]
        sigma = 0.1 * max(tr.width(), 1e-3)
        per = max(1, self.remaining() // self.rounds)
        for _ in range(self.rounds):
            if self.remaining() <= 0:
                break
            B = top[np.arange(per) % len(top)].copy()
            B[:, :nc] += self.rng.normal(0, sigma, (per, nc))
            B[:, :nc] = np.clip(B[:, :nc], lo, hi)
            Xb, sb = self._score(acq, B)
            # keep best k among (top, new batch) using the recorded scores
            Xa, sa = np.vstack(self._cx), np.concatenate(self._cs)
            top = Xa[np.argsort(-sa)[:k]]
            sigma *= 0.5
        return self._best(X_obs, tr)
