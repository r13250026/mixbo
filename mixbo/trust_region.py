"""Casmopolitan-style trust region (Hamming ball on categorical + TuRBO box on continuous).

Parameters follow the Casmopolitan appendix:
  categorical: L_h in {0..n_cat}, L_h0 = min(20, n_cat) (20 = default of the official code; the paper caps L_h at n_cat), L_h_min = 0
  continuous : L_x0 = 0.8, L_x_min = 0.5**7, L_x_max = 1.6 (TuRBO defaults), box side length L_x
  shared     : succ_tol = 2, fail_tol = 40, alpha_s = 0.667 (alpha_e = 1/alpha_s)
One success/failure signal drives both regions; restart when either hits its minimum.
Only the *random* restart is implemented (UCB restart: TODO).
If ``enabled=False`` the region is the whole space and never restarts, but the incumbent
(``center``) is still tracked so optimisers can start from the best point.
"""
from __future__ import annotations

import numpy as np


class TrustRegion:
    def __init__(self, space, rng, enabled=True, L_h0=20, L_x0=0.8, L_x_min=0.5 ** 7,
                 L_x_max=1.6, succ_tol=2, fail_tol=40, alpha_s=0.667, success_rel=1e-3,
                 restart="random"):
        if restart != "random":
            raise NotImplementedError("only restart='random' is implemented")
        self.space, self.rng, self.enabled = space, rng, enabled
        self.L_h_min, self.L_h_max = 0, space.n_cat
        lo = 1 if space.n_cat else 0
        self.L_h0 = int(np.clip(L_h0, lo, space.n_cat))
        self.L_x0, self.L_x_min, self.L_x_max = L_x0, L_x_min, L_x_max
        self.succ_tol, self.fail_tol = succ_tol, fail_tol
        self.alpha_s, self.alpha_e = alpha_s, 1.0 / alpha_s
        self.success_rel = success_rel
        self.n_restarts = 0
        self.center_x = None
        self.best = np.inf
        self.reset_sizes()

    # ---- state ---------------------------------------------------------
    def reset_sizes(self):
        self.L_h, self.L_x = self.L_h0, self.L_x0
        self.succ = self.fail = 0

    def begin_window(self, X, y):
        i = int(np.argmin(y))
        self.center_x = np.array(X[i], dtype=float)
        self.best = float(y[i])
        self.reset_sizes()

    def center(self) -> np.ndarray:
        return self.center_x.copy()

    def box(self):
        nc = self.space.n_cont
        if not self.enabled or nc == 0:
            return np.zeros(nc), np.ones(nc)
        c = self.center_x[:nc]
        half = self.L_x / 2.0
        return np.clip(c - half, 0, 1), np.clip(c + half, 0, 1)

    def width(self) -> float:
        lo, hi = self.box()
        return float((hi - lo).mean()) if len(lo) else 0.0

    def state(self) -> dict:
        return dict(L_h=int(self.L_h), L_x=float(self.L_x), succ=int(self.succ),
                    fail=int(self.fail), restarts=int(self.n_restarts), best=float(self.best))

    @property
    def needs_restart(self) -> bool:
        if not self.enabled:
            return False
        sp = self.space
        return (sp.n_cat > 0 and self.L_h <= self.L_h_min) or (sp.n_cont > 0 and self.L_x < self.L_x_min)

    # ---- update --------------------------------------------------------
    def update(self, x, y) -> bool:
        """Register a new observation; returns True if a restart is needed."""
        y = float(y)
        success = (not np.isfinite(self.best)) or y < self.best - self.success_rel * abs(self.best)
        if y < self.best:
            self.best = y
            self.center_x = np.array(x, dtype=float).ravel()
        if not self.enabled:
            return False
        if success:
            self.succ, self.fail = self.succ + 1, 0
        else:
            self.succ, self.fail = 0, self.fail + 1
        if self.succ >= self.succ_tol:
            self.L_h = min(self.L_h_max, int(np.ceil(self.L_h * self.alpha_e)))
            self.L_x = min(self.L_x_max, self.L_x * self.alpha_e)
            self.succ = 0
        if self.fail >= self.fail_tol:
            self.L_h = int(np.floor(self.L_h * self.alpha_s))
            self.L_x = self.L_x * self.alpha_s
            self.fail = 0
        return self.needs_restart

    def restart(self, n: int) -> np.ndarray:
        """Random restart: new random centre + (n-1) random points inside the reset region."""
        self.n_restarts += 1
        c = self.space.sample(1, self.rng)[0]
        self.center_x = c
        self.best = np.inf
        self.reset_sizes()
        if n <= 1:
            return c[None, :][:n]
        return np.vstack([c[None, :], self.sample(n - 1)])

    # ---- geometry ------------------------------------------------------
    def project(self, X) -> np.ndarray:
        """Repair candidates so they lie inside the region (clip box; revert excess cat changes)."""
        X = np.array(np.atleast_2d(X), dtype=float, copy=True)
        sp, nc = self.space, self.space.n_cont
        if nc:
            lo, hi = self.box()
            X[:, :nc] = np.clip(X[:, :nc], lo, hi)
        if self.enabled and sp.n_cat:
            cc = self.center_x[nc:]
            diff = X[:, nc:] != cc
            excess = diff.sum(1) - self.L_h
            for i in np.where(excess > 0)[0]:
                idx = np.where(diff[i])[0]
                rev = self.rng.choice(idx, size=int(excess[i]), replace=False)
                X[i, nc + rev] = cc[rev]
        return X

    def contains(self, X) -> np.ndarray:
        X = np.atleast_2d(X)
        sp, nc = self.space, self.space.n_cont
        ok = np.ones(len(X), dtype=bool)
        if nc:
            lo, hi = self.box()
            ok &= ((X[:, :nc] >= lo - 1e-12) & (X[:, :nc] <= hi + 1e-12)).all(1)
        if self.enabled and sp.n_cat:
            ok &= (X[:, nc:] != self.center_x[nc:]).sum(1) <= self.L_h
        return ok

    def sample(self, n: int) -> np.ndarray:
        sp, nc = self.space, self.space.n_cont
        if not self.enabled:
            return sp.sample(n, self.rng)
        X = np.empty((n, sp.dim))
        if nc:
            lo, hi = self.box()
            X[:, :nc] = lo + (hi - lo) * self.rng.random((n, nc))
        if sp.n_cat:
            cc = self.center_x[nc:]
            X[:, nc:] = cc
            k = self.rng.integers(0, self.L_h + 1, size=n)
            for i in range(n):
                if k[i] > 0:
                    for j in self.rng.choice(sp.n_cat, size=int(k[i]), replace=False):
                        L = sp.cat_levels[j]
                        X[i, nc + j] = (int(round(cc[j])) + self.rng.integers(1, L)) % L
        return X
