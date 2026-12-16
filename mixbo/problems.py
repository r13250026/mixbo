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
    """Mixed Ackley. Categorical level k -> value k/(L-1) in [0,1] (binary case = paper's {0,1});
    continuous u in [0,1] -> x = 2u-1 in [-1,1]. Optimum value 0 at all-zero z.

    perm: how category *labels* map to levels (a per-variable permutation hides the ordinal structure)
      "seed"  - permutation drawn from the run's problem RNG (different instance per seed; default)
      "fixed" - permutation drawn from ``perm_seed`` (same instance for all seeds)
      "none"  - identity (optimum at label 0 for every variable; handy for tests)
    """

    def __init__(self, cont=3, cat=5, levels=7, perm="seed", perm_seed=0, rng=None,
                 a=20.0, b=0.2, c=2 * np.pi):
        self.name = "Ackley"
        self.cont, self.cat, self.levels = cont, cat, levels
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
        self.perms = np.array(perms, dtype=int).reshape(cat, levels)  # label -> level
        self.f_opt = 0.0

    def __call__(self, X):
        X = np.atleast_2d(X)
        cont = X[:, : self.cont]
        lab = np.rint(X[:, self.cont:]).astype(int)
        lvl = self.perms[np.arange(self.cat)[None, :], lab]
        z = np.hstack([lvl / (self.levels - 1), 2.0 * cont - 1.0])
        d = z.shape[1]
        t1 = -self.a * np.exp(-self.b * np.sqrt((z ** 2).sum(1) / d))
        t2 = -np.exp(np.cos(self.c * z).sum(1) / d)
        return t1 + t2 + self.a + np.e

    def optimum_x(self) -> np.ndarray:
        labels = [int(np.where(p == 0)[0][0]) for p in self.perms]
        return np.array([0.5] * self.cont + labels, dtype=float)

    def info(self):
        return dict(perm_mode=self.perm_mode, perms=self.perms.tolist(),
                    optimum_x=self.optimum_x().tolist(), f_opt=self.f_opt)
