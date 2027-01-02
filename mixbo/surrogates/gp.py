"""Exact GP in PyTorch with three categorical-kernel variants.

GP-Over  : overlap k_h  = mean_i 1[h_i = h'_i]                        + CoCaBO mix (lambda = 0.5)
GP-Trans : transformed overlap k_h = exp((1/c) sum_i ell_i 1[h_i=h'_i]) + CoCaBO mix (lambda = 0.5)   [Casmopolitan]
GP-Dict  : Hamming embedding via random dictionary (m = 128) + Matern-5/2 ARD, *product* with k_x   [BODi]

k_x = Matern-5/2 ARD on the continuous part.  CoCaBO mix: lam*k_x*k_h + (1-lam)*(k_x + k_h).
Hyper-parameters are fitted by maximising the marginal likelihood with Adam (lr 0.1, 100 steps, 3 restarts),
within bounds from the Casmopolitan appendix (lengthscale [0.01,0.5], outputscale [0.5,5], noise [1e-5,0.1]).
Bounds for ell (TO) and the embedding lengthscales (Dict) are NOT given in the papers: see ell_bounds / ls_d_bounds.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ..registry import register, register_alias
from .base import Surrogate

DT = torch.float64
SQRT5 = math.sqrt(5.0)


def _inv_sigmoid_bounded(v, lo, hi):
    p = min(max((v - lo) / (hi - lo), 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _matern52(A, B, ls):
    a, b = A / ls, B / ls
    d2 = (a * a).sum(-1)[:, None] + (b * b).sum(-1)[None, :] - 2.0 * a @ b.T
    r = torch.sqrt(d2.clamp_min(0.0) + 1e-12)
    return (1.0 + SQRT5 * r + 5.0 * r * r / 3.0) * torch.exp(-SQRT5 * r)


class GPSurrogate(Surrogate):
    def __init__(self, space, rng, cat_kernel="overlap", mix="cocabo", lam=0.5, m=128,
                 n_restarts=3, n_steps=100, lr=0.1, jitter=1e-6,
                 ls_x_bounds=(0.01, 0.5), outputscale_bounds=(0.5, 5.0), noise_bounds=(1e-5, 0.1),
                 ell_bounds=(0.01, 20.0), ls_d_bounds=(0.05, 100.0), standardize="all"):
        super().__init__(space, rng)
        if standardize not in ("all", "init"):
            raise ValueError(f"standardize must be 'all' or 'init', got {standardize!r}")
        self.standardize = standardize      # mean / SD of y: "all" points seen so far (new at every fit) | "init"ial design only
        assert cat_kernel in ("overlap", "transformed", "dict") and mix in ("cocabo", "product")
        self.cat_kernel, self.mix, self.lam, self.m = cat_kernel, mix, lam, m
        self.n_restarts, self.n_steps, self.lr, self.jitter = n_restarts, n_steps, lr, jitter
        nc, c = space.n_cont, space.n_cat
        S = {}
        if nc:
            S["ls_x"] = ((nc,), *ls_x_bounds, 0.25)
        S["outputscale"] = ((), *outputscale_bounds, 1.0)
        S["noise"] = ((), *noise_bounds, 0.01)
        if c and cat_kernel == "transformed":
            S["ell"] = ((c,), *ell_bounds, 1.0)
        if c and cat_kernel == "dict":
            S["ls_d"] = ((m,), *ls_d_bounds, math.sqrt(m))
        self.specs = S
        self.dictionary = None
        self._fitted = False

    # ---- BODi dictionary -----------------------------------------------
    def _sample_dictionary(self) -> np.ndarray:
        """Diverse random dictionary (BODi, categorical variant): theta ~ simplex, per-variable
        sample tau_j entries of theta, renormalise, draw a category."""
        lv = self.space.cat_levels
        tmax = max(lv)
        A = np.empty((self.m, len(lv)), dtype=np.int64)
        for i in range(self.m):
            theta = self.rng.dirichlet(np.ones(tmax))
            for j, L in enumerate(lv):
                p = theta[self.rng.choice(tmax, size=L, replace=False)]
                A[i, j] = self.rng.choice(L, p=p / p.sum())
        return A

    # ---- tensors / kernels -----------------------------------------------
    def _prep(self, X):
        X = np.atleast_2d(X)
        nc = self.space.n_cont
        cont = torch.as_tensor(X[:, :nc], dtype=DT)
        H = torch.as_tensor(np.rint(X[:, nc:]).astype(np.int64))
        feat = None
        if self.cat_kernel == "dict" and self.space.n_cat:
            feat = (H[:, None, :] != self._A[None, :, :]).sum(-1).to(DT)
        return cont, H, feat

    def _hp(self, raw):
        return {n: lo + (hi - lo) * torch.sigmoid(raw[n]) for n, (_, lo, hi, _) in self.specs.items()}

    def _kernel(self, hp, a, b):
        ca, Ha, fa = a
        cb, Hb, fb = b
        nc, c = self.space.n_cont, self.space.n_cat
        kx = _matern52(ca, cb, hp["ls_x"]) if nc else None
        kh = None
        if c:
            if self.cat_kernel == "dict":
                kh = _matern52(fa, fb, hp["ls_d"])
            else:
                delta = (Ha[:, None, :] == Hb[None, :, :]).to(DT)
                kh = delta.mean(-1) if self.cat_kernel == "overlap" else torch.exp((delta * hp["ell"]).sum(-1) / c)
        if kx is None:
            base = kh
        elif kh is None:
            base = kx
        elif self.mix == "cocabo":
            base = self.lam * kx * kh + (1 - self.lam) * (kx + kh)
        else:
            base = kx * kh
        return hp["outputscale"] * base

    def _diag(self, hp, n):
        nc, c = self.space.n_cont, self.space.n_cat
        kh = torch.exp(hp["ell"].mean()) if (c and self.cat_kernel == "transformed") else torch.tensor(1.0, dtype=DT)
        if nc == 0:
            d = kh
        elif c == 0:
            d = torch.tensor(1.0, dtype=DT)
        elif self.mix == "cocabo":
            d = self.lam * kh + (1 - self.lam) * (kh + 1.0)
        else:
            d = kh
        return (hp["outputscale"] * d).expand(n)

    def _nll(self, hp, data, yt):
        n = len(yt)
        K = self._kernel(hp, data, data) + (hp["noise"] + self.jitter) * torch.eye(n, dtype=DT)
        L, info = torch.linalg.cholesky_ex(K)
        if int(info) != 0:
            return None
        alpha = torch.cholesky_solve(yt[:, None], L)
        return 0.5 * (yt @ alpha[:, 0]) + torch.log(torch.diagonal(L)).sum() + 0.5 * n * math.log(2 * math.pi)

    # ---- fit / predict --------------------------------------------------
    def fit(self, X, y, n_ref=None):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.ymean, self.ystd = self._standardiser(y, n_ref if self.standardize == "init" else None)
        yt = torch.as_tensor((y - self.ymean) / self.ystd, dtype=DT)
        if self.cat_kernel == "dict":
            self._A = torch.as_tensor(self._sample_dictionary())
            self.dictionary = self._A.numpy().copy()
        data = self._prep(X)
        gen = torch.Generator().manual_seed(int(self.rng.integers(2 ** 31 - 1)))

        best = None
        for r in range(self.n_restarts):
            raw = {}
            for n, (shape, lo, hi, init) in self.specs.items():
                base = torch.full(shape, _inv_sigmoid_bounded(init, lo, hi), dtype=DT)
                if r > 0:
                    base = base + torch.randn(shape, generator=gen, dtype=DT)
                raw[n] = base.requires_grad_(True)
            opt = torch.optim.Adam(list(raw.values()), lr=self.lr)
            for _ in range(self.n_steps):
                opt.zero_grad()
                nll = self._nll(self._hp(raw), data, yt)
                if nll is None:
                    break
                nll.backward()
                opt.step()
            with torch.no_grad():
                hp = self._hp(raw)
                nll = self._nll(hp, data, yt)
            if nll is not None and (best is None or nll.item() < best[0]):
                best = (nll.item(), {k: v.detach().clone() for k, v in hp.items()})
        if best is None:  # fall back to default hyper-parameters
            raw = {n: torch.full(s, _inv_sigmoid_bounded(i, lo, hi), dtype=DT) for n, (s, lo, hi, i) in self.specs.items()}
            best = (float("nan"), {k: v.detach() for k, v in self._hp(raw).items()})
        self.hp, self.nll = best[1], best[0]
        with torch.no_grad():
            n = len(yt)
            K = self._kernel(self.hp, data, data) + (self.hp["noise"] + self.jitter) * torch.eye(n, dtype=DT)
            L, info = torch.linalg.cholesky_ex(K)
            if int(info) != 0:
                K = K + 1e-4 * torch.eye(n, dtype=DT)
                L = torch.linalg.cholesky(K)
            self._L, self._data = L, data
            self._alpha = torch.cholesky_solve(yt[:, None], L)
        self._fitted = True
        return self

    @torch.no_grad()
    def predict(self, X, chunk=2048):
        X = np.atleast_2d(X)
        means, stds = [], []
        for s in range(0, len(X), chunk):
            t = self._prep(X[s:s + chunk])
            Ks = self._kernel(self.hp, t, self._data)
            mu = (Ks @ self._alpha)[:, 0]
            v = torch.linalg.solve_triangular(self._L, Ks.T, upper=False)
            var = (self._diag(self.hp, len(Ks)) - (v * v).sum(0)).clamp_min(1e-12)
            means.append(mu.numpy())
            stds.append(var.sqrt().numpy())
        return np.concatenate(means) * self.ystd + self.ymean, np.concatenate(stds) * self.ystd

    def hyperparameters(self) -> dict:
        return {k: v.numpy().tolist() for k, v in self.hp.items()}

    def info(self) -> dict:
        return dict(standardize=self.standardize)

    def step_info(self) -> dict:
        """4 significant digits; the 128 dictionary lengthscales of GP-Dict are summarised as [min, median, max]."""
        r = lambda v: float(f"{float(v):.4g}")
        out = {}
        for k, v in self.hp.items():
            v = v.numpy()
            if k == "ls_d":
                out[k] = [r(v.min()), r(np.median(v)), r(v.max())]
            else:
                out[k] = r(v) if v.ndim == 0 else [r(u) for u in v]
        return dict(hp=out)


@register("surrogate", "GP-Over")
class GPOverlap(GPSurrogate):
    def __init__(self, space, rng, **kw):
        super().__init__(space, rng, cat_kernel="overlap", mix="cocabo", **kw)


@register("surrogate", "GP-Trans")
class GPTransformedOverlap(GPSurrogate):
    def __init__(self, space, rng, **kw):
        super().__init__(space, rng, cat_kernel="transformed", mix="cocabo", **kw)


@register("surrogate", "GP-Dict")
class GPDictionary(GPSurrogate):
    def __init__(self, space, rng, **kw):
        super().__init__(space, rng, cat_kernel="dict", mix="product", **kw)


for _old, _new in (("GP(O)", "GP-Over"), ("GP(TO)", "GP-Trans"), ("GP(Dict)", "GP-Dict")):    # old names still accepted
    register_alias("surrogate", _old, _new)
