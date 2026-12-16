from __future__ import annotations

import numpy as np

from ..registry import register
from .base import AcqOptimizer


@register("optimizer", "GA")
class GeneticAlgorithm(AcqOptimizer):
    """Elitist GA: tournament selection, uniform crossover, per-gene mutation; children repaired into the TR."""

    def __init__(self, space, rng, max_evals=1000, pop_size=50, elite=2, tournament=3,
                 p_cross=0.9, mut_sigma=0.1, **kw):
        self.pop_size, self.elite, self.tournament = pop_size, elite, tournament
        self.p_cross, self.mut_sigma = p_cross, mut_sigma
        super().__init__(space, rng, max_evals)

    def optimize(self, acq, X_obs, tr):
        self._begin()
        sp, rng = self.space, self.rng
        pop = tr.project(np.vstack([tr.center()[None, :], tr.sample(self.pop_size - 1)]))
        pop, s = self._score(acq, pop)
        while self.remaining() > 0 and len(pop) > 1:
            n_child = min(self.pop_size - self.elite, self.remaining())
            # tournament selection: draw candidates, pick the best score in each row
            idx = rng.integers(0, len(pop), (2 * n_child, self.tournament))
            win = idx[np.arange(2 * n_child), np.argmax(s[idx], axis=1)]
            A, B = pop[win[:n_child]], pop[win[n_child:]]
            do_x = rng.random(n_child) < self.p_cross
            child = np.where(do_x[:, None], sp.crossover(A, B, rng), A)
            child = tr.project(sp.mutate(child, rng, sigma=self.mut_sigma * max(tr.width(), 1e-3)))
            Xc, sc = self._score(acq, child)
            keep = np.argsort(-s)[: self.elite]
            pop, s = np.vstack([pop[keep], Xc]), np.concatenate([s[keep], sc])
        return self._best(X_obs, tr)
