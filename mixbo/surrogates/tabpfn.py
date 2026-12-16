"""TabPFN surrogate.  NOTE: UNTESTED in the development sandbox (no model weights / GPU there).

mean  = predict(output_type="mean")
std   ~ (q84 - q16) / 2 from output_type="quantiles"   (swap for the full-distribution variance if you prefer)
Check the TabPFN version you install: the predict() signature has changed across releases.
"""
from __future__ import annotations

import numpy as np

from ..registry import register
from .base import Surrogate


@register("surrogate", "TabPFN")
class TabPFNSurrogate(Surrogate):
    def __init__(self, space, rng, cat_encoding="onehot", device="cpu", n_estimators=8, **kw):
        super().__init__(space, rng)
        assert cat_encoding in ("onehot", "ordinal")
        self.cat_encoding, self.device, self.n_estimators, self.kw = cat_encoding, device, n_estimators, kw
        self.model = None

    def _encode(self, X):
        X = np.atleast_2d(X)
        nc = self.space.n_cont
        parts = [X[:, :nc]]
        H = np.rint(X[:, nc:]).astype(int)
        for j, L in enumerate(self.space.cat_levels):
            if self.cat_encoding == "onehot":
                parts.append(np.eye(L)[H[:, j]])
            else:
                parts.append((H[:, j:j + 1] / (L - 1)))
        return np.hstack(parts)

    def fit(self, X, y, n_ref=None):
        from tabpfn import TabPFNRegressor  # lazy import
        y = np.asarray(y, float)
        self.ymean, self.ystd = self._standardiser(y, n_ref)
        self.model = TabPFNRegressor(device=self.device, n_estimators=self.n_estimators,
                                     random_state=int(self.rng.integers(2 ** 31 - 1)), **self.kw)
        self.model.fit(self._encode(X), (y - self.ymean) / self.ystd)
        return self

    def predict(self, X):
        Xe = self._encode(X)
        mu = np.asarray(self.model.predict(Xe, output_type="mean"))
        q = self.model.predict(Xe, output_type="quantiles", quantiles=[0.1587, 0.8413])
        sd = (np.asarray(q[1]) - np.asarray(q[0])) / 2.0
        return mu * self.ystd + self.ymean, np.maximum(sd, 1e-9) * self.ystd
