"""TabPFN surrogate with exact EI from the predicted bar distribution (default).

Follows the PFNs4BO / ``tabpfn_extensions.bayesian_optimization`` approach (Prior Labs, Apache-2.0):
``predict(output_type="full")`` returns the logits and the raw-space ``FullSupportBarDistribution``;
EI is then computed in closed form with ``criterion.ei(logits, best_f, maximize=True)``.

* TabPFN's ``ei`` only supports *maximisation*, so we fit TabPFN on **-y** and use ``best_f = -min(y)``.
  predict() maps back to the original scale (mean = -E[-y], std unchanged).
* ei_mode="bar"      (default): exact EI from the bar distribution (no Gaussian assumption).
  ei_mode="gaussian"           : Gaussian EI on mean/std taken from the same distribution (ablation baseline).
* y is passed unstandardised (TabPFN z-normalises internally), so ``n_ref`` is ignored.
* cat_encoding: "native" (default; raw index + ``categorical_features_indices``) | "onehot" | "ordinal" (index/(L-1)).

* fit_mode="fit_with_cache" (default): the training set is processed once per fit() instead of once per predict(); HC
  calls predict() about 10 times per BO step.  kv_cache_precision="auto" keeps the cache uncompressed (the package default is
  int8, which changes the predictions).  The cache belongs to one fit(), so every new point is used.
  Models without cache support (v2.6): surrogate_kwargs {"fit_mode": "fit_preprocessors", "kv_cache_precision": null}.
* device="auto": CUDA if available, else CPU.  Apple's MPS is never chosen automatically: it was slower than the CPU in this
  setting (18.2 s against 11.3 s per BO step) and tabpfn-extensions advises against it.  {"device": "mps"} still works.

Run end to end with tabpfn 10.5.0 and the v3.5 architecture (random weights) in the development sandbox.  Needs the full
``tabpfn`` package, not tabpfn-client.
"""
from __future__ import annotations

import copy
import os

import numpy as np

from ..registry import register
from .base import Surrogate


@register("surrogate", "TabPFN")
class TabPFNSurrogate(Surrogate):
    def __init__(self, space, rng, ei_mode="bar", cat_encoding="native", device="auto",
                 n_estimators=8, fit_mode="fit_with_cache", kv_cache_precision="auto", **kw):
        super().__init__(space, rng)
        assert ei_mode in ("bar", "gaussian") and cat_encoding in ("onehot", "ordinal", "native")
        self.ei_mode, self.cat_encoding = ei_mode, cat_encoding
        self.device, self.n_estimators = self._pick(device), n_estimators
        self.kw = {**kw, "fit_mode": fit_mode, "kv_cache_precision": kv_cache_precision}
        self.kw = {k: v for k, v in self.kw.items() if v is not None}
        self.model, self._const = None, None

    @staticmethod
    def _pick(device):
        if device != "auto":
            return device
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"

    @classmethod
    def resolve_device(cls, device="auto", **kw) -> str:
        """"auto" = CUDA if available, else CPU (TabPFN itself would prefer MPS to the CPU)."""
        device = cls._pick(device)
        try:
            from tabpfn.utils import infer_devices
        except ImportError:
            return str(device)
        return ",".join(str(d) for d in infer_devices(device))

    # ---- encoding ------------------------------------------------------
    def _encode(self, X):
        X = np.atleast_2d(X)
        nc = self.space.n_cont
        parts = [X[:, :nc]]
        H = np.rint(X[:, nc:]).astype(int)
        for j, L in enumerate(self.space.cat_levels):
            if self.cat_encoding == "onehot":
                parts.append(np.eye(L)[H[:, j]])
            elif self.cat_encoding == "ordinal":
                parts.append(H[:, j:j + 1] / (L - 1))
            else:  # native
                parts.append(H[:, j:j + 1].astype(float))
        return np.hstack(parts)

    # ---- fit / predict ---------------------------------------------------
    def fit(self, X, y, n_ref=None):
        os.environ.setdefault("TABPFN_MODEL_CACHE_SIZE", "1")  # keep the loaded network between BO steps
        from tabpfn import TabPFNRegressor  # lazy import: only needed for this surrogate
        y = np.asarray(y, float)
        self._const = bool(np.ptp(y) == 0.0)
        self._y0 = float(y[0])
        kw = dict(self.kw)
        if self.cat_encoding == "native" and self.space.n_cat:
            kw["categorical_features_indices"] = list(range(self.space.n_cont, self.space.dim))
        self.model = TabPFNRegressor(n_estimators=self.n_estimators, device=self.device,
                                     random_state=int(self.rng.integers(2 ** 31 - 1)), **kw)
        self.model.fit(self._encode(X), -y)  # maximise -y  <=>  minimise y
        return self

    def info(self):
        """Read from the network that was really loaded, not from the package version."""
        out = dict(fit_mode=self.kw.get("fit_mode"), kv_cache_precision=self.kw.get("kv_cache_precision"),
                   n_estimators=self.n_estimators)
        nets, cfgs = getattr(self.model, "models_", None), getattr(self.model, "configs_", None)
        if nets:
            out["n_parameters"] = [int(sum(p.numel() for p in m.parameters())) for m in nets]
        if cfgs:
            out["architecture"] = [str(getattr(c, "name", type(c).__name__)) for c in cfgs]
        try:
            from tabpfn.settings import settings
            v = settings.tabpfn.model_version
            out["default_model_version"] = str(getattr(v, "value", v))
        except Exception:
            pass
        return out

    def _full(self, X):
        """(logits, criterion) with matching device/dtype.  The criterion is deep-copied because
        moving the regressor's own module would break its next predict() on GPU."""
        out = self.model.predict(self._encode(X), output_type="full")
        logits = out["logits"].detach().float().cpu()
        return logits, copy.deepcopy(out["criterion"]).to(device=logits.device).float()

    def predict(self, X):
        n = len(np.atleast_2d(X))
        if self._const:
            return np.full(n, self._y0), np.full(n, 1e-9)
        logits, bd = self._full(X)
        mean_neg = bd.mean(logits).numpy()
        std = bd.variance(logits).clamp_min(0.0).sqrt().numpy()
        return -mean_neg, np.maximum(std, 1e-9)

    def expected_improvement(self, X, y_best):
        if self.ei_mode != "bar":
            return None  # EI acquisition falls back to Gaussian EI on predict()
        if self._const:
            return np.zeros(len(np.atleast_2d(X)))
        logits, bd = self._full(X)
        return bd.ei(logits, -float(y_best), maximize=True).numpy()
