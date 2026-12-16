"""Mixed search space.

Data layout (one float ndarray): ``[continuous (n_cont, in [0,1]) | categorical (n_cat, int index 0..L-1)]``.
Everything internally is *minimisation*.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SearchSpace:
    n_cont: int
    cat_levels: list

    def __post_init__(self):
        self.cat_levels = [int(l) for l in self.cat_levels]
        assert all(l >= 2 for l in self.cat_levels), "every categorical variable needs >= 2 levels"

    @property
    def n_cat(self) -> int:
        return len(self.cat_levels)

    @property
    def dim(self) -> int:
        return self.n_cont + self.n_cat

    # ---- helpers -------------------------------------------------------
    def split(self, X):
        X = np.atleast_2d(X)
        return X[:, : self.n_cont], np.rint(X[:, self.n_cont:]).astype(np.int64)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        X = np.empty((n, self.dim))
        X[:, : self.n_cont] = rng.random((n, self.n_cont))
        for j, L in enumerate(self.cat_levels):
            X[:, self.n_cont + j] = rng.integers(0, L, size=n)
        return X

    def hamming(self, X, center) -> np.ndarray:
        _, H = self.split(X)
        _, c = self.split(center)
        return (H != c).sum(1)

    # ---- primitives shared by HC / GA / SA -----------------------------
    def cat_neighbors(self, x) -> np.ndarray:
        """All Hamming-distance-1 neighbours of a single point (continuous part unchanged)."""
        x = np.asarray(x, dtype=float).ravel()
        out = []
        for j, L in enumerate(self.cat_levels):
            col = self.n_cont + j
            cur = int(round(x[col]))
            for v in range(L):
                if v != cur:
                    nb = x.copy()
                    nb[col] = v
                    out.append(nb)
        return np.array(out) if out else np.empty((0, self.dim))

    def random_cat_move(self, X, rng) -> np.ndarray:
        """Change exactly one random categorical variable of each row to a different level."""
        X = np.array(X, dtype=float, copy=True)
        n = len(X)
        j = rng.integers(0, self.n_cat, size=n)
        for i in range(n):
            L = self.cat_levels[j[i]]
            col = self.n_cont + j[i]
            X[i, col] = (int(round(X[i, col])) + rng.integers(1, L)) % L
        return X

    def mutate(self, X, rng, p_cat=None, p_cont=None, sigma=0.1) -> np.ndarray:
        X = np.array(X, dtype=float, copy=True)
        n = len(X)
        if self.n_cat:
            p = 1.0 / self.n_cat if p_cat is None else p_cat
            mask = rng.random((n, self.n_cat)) < p
            for j, L in enumerate(self.cat_levels):
                col = self.n_cont + j
                step = rng.integers(1, L, size=n)
                new = (np.rint(X[:, col]).astype(int) + step) % L
                X[:, col] = np.where(mask[:, j], new, X[:, col])
        if self.n_cont:
            p = 1.0 / self.n_cont if p_cont is None else p_cont
            mask = rng.random((n, self.n_cont)) < p
            noise = rng.normal(0.0, sigma, size=(n, self.n_cont))
            X[:, : self.n_cont] = np.clip(X[:, : self.n_cont] + mask * noise, 0.0, 1.0)
        return X

    def crossover(self, A, B, rng) -> np.ndarray:
        """Uniform crossover."""
        mask = rng.random(A.shape) < 0.5
        return np.where(mask, A, B)


def rows_in(X: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Boolean mask: which rows of X are exactly present in ref."""
    if len(ref) == 0:
        return np.zeros(len(X), dtype=bool)
    ref_set = {r.tobytes() for r in np.ascontiguousarray(ref, dtype=float)}
    return np.array([r.tobytes() in ref_set for r in np.ascontiguousarray(X, dtype=float)])
