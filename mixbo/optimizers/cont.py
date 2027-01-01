from __future__ import annotations

import numpy as np

from .hc import HillClimbing


class ContinuousSearch(HillClimbing):
    """Continuous-only acquisition search for a *fixed* categorical part (used by CoCaBO).

    Same climb as ``HC`` (lock-step starts, adaptive sigma, same stopping rule, same ``max_evals`` cap and ``n_starts``)
    without the categorical moves.  Only the pool differs: with the categories fixed it holds continuous points only
    (the centre's continuous part + uniform samples in the TR box), and it is larger (500 instead of 100) because the
    climb converges long before the cap."""

    def __init__(self, space, rng, max_evals=2000, n_pool=500, **kw):
        super().__init__(space, rng, max_evals=max_evals, n_pool=n_pool, **kw)
        self.n_pool = max(1, min(self.n_pool, self.max_evals // 4))         # leave most of a small budget to the climb

    def _cands_adaptive(self, cur, tr, frac, include_cat):
        return super()._cands_adaptive(cur, tr, frac, False)

    def optimize(self, acq, X_obs, tr, cat_row=None):
        self._begin()
        nc = self.space.n_cont
        lo, hi = tr.box()
        P = np.empty((self.n_pool, self.space.dim))
        P[:, :nc] = lo + (hi - lo) * self.rng.random((self.n_pool, nc))
        P[0, :nc] = tr.center()[:nc]
        P[:, nc:] = np.asarray(cat_row, dtype=float)
        Xp, sp_ = self._score(acq, P)
        order = np.argsort(-sp_)[: self.n_starts]
        self._climb_adaptive(acq, tr, Xp[order].copy(), sp_[order].copy())
        return self._best(X_obs, tr)
