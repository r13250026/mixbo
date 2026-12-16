"""Synthetic test problems (minimisation)."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .registry import register
from .space import SearchSpace


class Problem(ABC):
    name: str
    space: SearchSpace
    f_opt: float = 0.0

    @abstractmethod
    def __call__(self, X: np.ndarray) -> np.ndarray: ...

    def info(self) -> dict:
        return {}


@register("problem", "Ackley")
class Ackley(Problem):
    """Mixed Ackley on the window [-scale, scale]^d (default scale = 32.768, the standard Ackley domain).

    continuous x in [0,1]            -> u = 2*scale*(x - 0.5)                    (optimum at x = 0.5, the centre)
    categorical label -> level m     -> u = -scale + 2*scale*m/(L-1)             (two-sided symmetric grid)
    f(u) = -a exp(-b sqrt(mean u^2)) - exp(mean cos(c u)) + a + e,  optimum 0 at u = 0.
    ``levels`` must be odd so that u = 0 is on the grid (otherwise the optimum value would not be 0).
    scale = 32.768 reproduces the MCBO definition; smaller scales make the landscape more funnel-dominated.

    perm: how category *labels* map to levels (a per-variable permutation hides the ordinal structure)
      "seed"  - permutation drawn from the run's problem RNG (different instance per seed; default)
      "fixed" - permutation drawn from ``perm_seed`` (same instance for all seeds)
      "none"  - identity (optimum at the centre label (L-1)/2 of every variable; handy for tests)
    """

    def __init__(self, cont=3, cat=5, levels=7, scale=32.768, perm="seed", perm_seed=0, rng=None,
                 a=20.0, b=0.2, c=2 * np.pi):
        assert levels % 2 == 1 and levels >= 3, "levels must be odd (>= 3) so that u = 0 is on the grid"
        self.name = "Ackley"
        self.cont, self.cat, self.levels, self.scale = cont, cat, levels, float(scale)
        self.space = SearchSpace(cont, [levels] * cat)
        self.a, self.b, self.c = a, b, c
        self.perm_mode = perm
        if perm == "none":
            perms = [np.arange(levels) for _ in range(cat)]
        elif perm == "fixed":
            r = np.random.default_rng(perm_seed)
            perms = [r.permutation(levels) for _ in range(cat)]
        elif perm == "seed":
            if rng is None:
                raise ValueError("perm='seed' needs rng")
            perms = [rng.permutation(levels) for _ in range(cat)]
        else:
            raise ValueError(f"unknown perm mode {perm}")
        self.perms = np.array(perms, dtype=int).reshape(cat, levels)  # label -> level index
        self.center_level = (levels - 1) // 2
        self.f_opt = 0.0

    def __call__(self, X):
        X = np.atleast_2d(X)
        cont = X[:, : self.cont]
        lab = np.rint(X[:, self.cont:]).astype(int)
        lvl = self.perms[np.arange(self.cat)[None, :], lab]
        s = self.scale
        u = np.hstack([2.0 * s * (cont - 0.5), -s + 2.0 * s * lvl / (self.levels - 1)])
        d = u.shape[1]
        t1 = -self.a * np.exp(-self.b * np.sqrt((u ** 2).sum(1) / d))
        t2 = -np.exp(np.cos(self.c * u).sum(1) / d)
        return t1 + t2 + self.a + np.e

    def optimum_x(self) -> np.ndarray:
        labels = [int(np.where(p == self.center_level)[0][0]) for p in self.perms]
        return np.array([0.5] * self.cont + labels, dtype=float)

    def info(self):
        return dict(perm_mode=self.perm_mode, perms=self.perms.tolist(), scale=self.scale,
                    center_level=self.center_level, optimum_x=self.optimum_x().tolist(), f_opt=self.f_opt)
