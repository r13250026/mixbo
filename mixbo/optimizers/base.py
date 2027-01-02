from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..registry import class_params
from ..space import rows_in


class AcqOptimizer(ABC):
    """Maximise ``acq`` within the trust region using at most ``max_evals`` acquisition evaluations
    per BO round (the shared compute budget).  Every call to ``acq`` goes through ``_score`` so the
    number of evaluated points and of surrogate calls is counted."""

    def __init__(self, space, rng, max_evals=1000, **kw):
        self.space, self.rng, self.max_evals = space, rng, int(max_evals)
        self._begin()

    def _begin(self):
        self.n_evals = 0
        self.n_calls = 0
        self._cx, self._cs = [], []

    def remaining(self) -> int:
        return self.max_evals - self.n_evals

    def _score(self, acq, X):
        X = np.atleast_2d(X)
        rem = self.remaining()
        if rem <= 0 or len(X) == 0:
            return X[:0], np.empty(0)
        X = X[:rem]
        s = np.asarray(acq(X), dtype=float)
        self.n_evals += len(X)
        self.n_calls += 1
        self._cx.append(X)
        self._cs.append(s)
        return X, s

    def _best(self, X_obs, tr) -> np.ndarray:
        """Best scored candidate that has not been evaluated yet (ties broken at random)."""
        if not self._cx:
            return tr.sample(1)
        Xa, sa = np.vstack(self._cx), np.concatenate(self._cs)
        keep = ~rows_in(Xa, X_obs)
        if not keep.any():
            return tr.sample(1)
        Xa, sa = Xa[keep], sa[keep]
        top = np.flatnonzero(sa >= sa.max())
        return Xa[self.rng.choice(top)][None, :]

    @abstractmethod
    def optimize(self, acq, X_obs: np.ndarray, tr) -> np.ndarray:
        """Return the next point, shape (1, d)."""

    def info(self) -> dict:
        """All settings really in use, defaults included; stored in the seed file."""
        return {k: getattr(self, k) for k in class_params(type(self)) if k not in ("space", "rng") and hasattr(self, k)}

    def stats(self) -> dict:
        return dict(acq_evals=int(self.n_evals), surrogate_calls=int(self.n_calls))
