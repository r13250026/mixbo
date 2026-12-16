from __future__ import annotations

import numpy as np

from ..registry import register
from .base import AcqOptimizer


@register("optimizer", "SA")
class SimulatedAnnealing(AcqOptimizer):
    """Parallel-chain SA (chains are evaluated as one batch so the surrogate is called once per step).
    Move = change one categorical variable OR Gaussian-perturb the continuous part; geometric cooling
    from T0 = t0_scale * std(initial scores) down to 1% of T0."""

    def __init__(self, space, rng, max_evals=1000, n_chains=20, t0_scale=0.5, cool_to=0.01,
                 perturb_frac=0.2, p_cat=0.5, **kw):
        self.n_chains, self.t0_scale, self.cool_to = n_chains, t0_scale, cool_to
        self.perturb_frac, self.p_cat = perturb_frac, p_cat
        super().__init__(space, rng, max_evals)

    def _propose(self, cur, tr):
        sp, rng = self.space, self.rng
        prop = cur.copy()
        n = len(cur)
        if sp.n_cat and sp.n_cont:
            cat_move = rng.random(n) < self.p_cat
        else:
            cat_move = np.full(n, bool(sp.n_cat))
        if cat_move.any():
            prop[cat_move] = sp.random_cat_move(cur[cat_move], rng)
        if (~cat_move).any() and sp.n_cont:
            sigma = self.perturb_frac * max(tr.width(), 1e-3)
            m = ~cat_move
            prop[m, : sp.n_cont] += rng.normal(0, sigma, (int(m.sum()), sp.n_cont))
        return tr.project(prop)

    def optimize(self, acq, X_obs, tr):
        self._begin()
        rng = self.rng
        cur = tr.project(np.vstack([tr.center()[None, :], tr.sample(self.n_chains - 1)]))
        cur, s = self._score(acq, cur)
        n_steps = max(1, self.remaining() // max(len(cur), 1))
        T0 = self.t0_scale * (float(np.std(s)) + 1e-12)
        decay = self.cool_to ** (1.0 / n_steps)
        T = T0
        while self.remaining() >= len(cur) > 0:
            prop, sp_ = self._score(acq, self._propose(cur, tr))
            if len(sp_) < len(cur):
                break
            acc = (sp_ >= s) | (rng.random(len(s)) < np.exp(np.minimum(0.0, (sp_ - s) / max(T, 1e-300))))
            cur[acc], s[acc] = prop[acc], sp_[acc]
            T *= decay
        return self._best(X_obs, tr)
