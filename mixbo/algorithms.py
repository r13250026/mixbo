"""Top-level unit seen by the loop: an Algorithm suggests the next point from the current window's data."""
from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod

import numpy as np

from .optimizers.cont import ContinuousSearch


class Algorithm(ABC):
    @abstractmethod
    def suggest(self, X, y, tr, n_ref) -> np.ndarray:
        """X, y: data of the current TR window. Returns the next point, shape (1, d)."""

    def observe(self, x, y_new):
        """Called with every BO-step evaluation (not with init / restart points)."""

    def stats(self) -> dict:
        return {}


class ModularBO(Algorithm):
    """Free combination surrogate x acquisition x optimiser."""

    def __init__(self, surrogate, acq, optimizer):
        self.surrogate, self.acq, self.optimizer = surrogate, acq, optimizer
        self._stats = {}

    def suggest(self, X, y, tr, n_ref):
        t0 = time.perf_counter()
        self.surrogate.fit(X, y, n_ref=n_ref)
        t1 = time.perf_counter()
        self.acq.update(self.surrogate, float(np.min(y)))
        x = self.optimizer.optimize(self.acq, X, tr)
        t2 = time.perf_counter()
        self._stats = dict(fit_time=t1 - t0, acq_time=t2 - t1, **self.optimizer.stats(), **self.surrogate.step_info())
        return x

    def stats(self):
        return self._stats


class CoCaBO(Algorithm):
    """CoCaBO(+TR): one EXP3 agent per categorical variable picks h; the continuous part is then
    optimised for fixed h with GP-Over + EI.  With the same GP, EI and continuous climb as GP-Over+HC, the two differ
    in how the categories are chosen (and in the size of the starting pool, see ContinuousSearch).

    * reward (paper): the value just observed, min-max normalised to [0, 1] over the values seen by the bandit.  The
      official code uses the best value so far of the category, not normalised.
    * gamma = min(1, sqrt(K ln K / ((e-1) g))), g = 2/3 * number of BO steps (official code; not given in the paper).
    * EI instead of UCB, gradient-free continuous search, lambda fixed at 0.5 (via GP-Over), GP refitted every step.
    * with a trust region, h is repaired with tr.project and EXP3 is updated with the arms actually played.
    """

    def __init__(self, space, rng, surrogate, acq, max_evals=2000, n_bo_steps=200):
        self.space, self.rng, self.surrogate, self.acq = space, rng, surrogate, acq
        self.search = ContinuousSearch(space, rng, max_evals=max_evals)
        self.logw = [np.zeros(L) for L in space.cat_levels]
        g = max(1.0, 2.0 * n_bo_steps / 3.0)
        self.gamma = [min(1.0, math.sqrt(L * math.log(L) / ((math.e - 1) * g))) for L in space.cat_levels]
        self.y_lo, self.y_hi = np.inf, -np.inf
        self._stats = {}

    def _probs(self, j):
        w = np.exp(self.logw[j] - self.logw[j].max())
        L = len(w)
        return (1 - self.gamma[j]) * w / w.sum() + self.gamma[j] / L

    def suggest(self, X, y, tr, n_ref):
        sp, nc = self.space, self.space.n_cont
        t0 = time.perf_counter()
        self.surrogate.fit(X, y, n_ref=n_ref)
        t1 = time.perf_counter()
        self.acq.update(self.surrogate, float(np.min(y)))
        z = tr.center()
        for j in range(sp.n_cat):
            z[nc + j] = self.rng.choice(sp.cat_levels[j], p=self._probs(j))
        z = tr.project(z[None, :])[0]  # repair h into the Hamming ball
        if nc:
            x = self.search.optimize(self.acq, X, tr, cat_row=z[nc:])
        else:
            x = z[None, :]
        t2 = time.perf_counter()
        self._stats = dict(fit_time=t1 - t0, acq_time=t2 - t1, **self.search.stats(), **self.surrogate.step_info())
        return x

    def observe(self, x, y_new):
        sp, nc = self.space, self.space.n_cont
        self.y_lo, self.y_hi = min(self.y_lo, y_new), max(self.y_hi, y_new)
        span = self.y_hi - self.y_lo
        r = 0.5 if span < 1e-12 else (self.y_hi - y_new) / span  # minimisation -> low y = high reward
        for j in range(sp.n_cat):
            a = int(round(x[nc + j]))
            p = self._probs(j)[a]
            self.logw[j][a] += self.gamma[j] * (r / p) / sp.cat_levels[j]

    def stats(self):
        return self._stats


class RandomSearch(Algorithm):
    """Uniform random sampling over the whole space (same initial design as every other method; no surrogate, no TR)."""

    def __init__(self, space, rng):
        self.space, self.rng = space, rng

    def suggest(self, X, y, tr, n_ref):
        return self.space.sample(1, self.rng)
