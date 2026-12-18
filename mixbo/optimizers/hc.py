"""Batched multi-start hill climbing (steepest ascent) on the mixed space.

One step evaluates *all* feasible Hamming-1 neighbours plus ``n_cont_perturb`` Gaussian perturbations of
the continuous part in a single batch, and moves to the best if it improves.  Starts: the TR centre plus
the best of a pool of 'spray' (centre's neighbours) and random-in-TR points.
``parallel=True`` advances all starts in lock-step (one predict() per step instead of one per start and step), which keeps
the systematic neighbourhood search but needs far fewer calls.  Casmopolitan's HC is the k=1 (one random neighbour per step) special case; BODi's is this steepest version.
The continuous part uses gradient-free perturbation so that it also works with TabPFN
(a gradient-based 'faithful' variant for GPs is TODO).
"""
from __future__ import annotations

import numpy as np

from ..registry import register
from .base import AcqOptimizer


@register("optimizer", "HC")
class HillClimbing(AcqOptimizer):
    def __init__(self, space, rng, max_evals=1000, n_pool=100, n_starts=3, n_cont_perturb=10,
                 perturb_frac=0.2, parallel=False, **kw):
        self.n_pool, self.n_starts, self.parallel = n_pool, n_starts, bool(parallel)
        self.n_cont_perturb, self.perturb_frac = n_cont_perturb, perturb_frac
        super().__init__(space, rng, max_evals)

    def _candidates(self, cur, tr):
        sp = self.space
        parts = []
        if sp.n_cat:
            nb = sp.cat_neighbors(cur)
            if len(nb):
                parts.append(nb[tr.contains(nb)])
        if sp.n_cont and self.n_cont_perturb:
            C = np.tile(cur, (self.n_cont_perturb, 1))
            sigma = self.perturb_frac * max(tr.width(), 1e-3)
            C[:, : sp.n_cont] += self.rng.normal(0, sigma, (self.n_cont_perturb, sp.n_cont))
            parts.append(tr.project(C))
        return np.vstack(parts) if parts else np.empty((0, sp.dim))

    def _climb_parallel(self, acq, tr, cur, cur_s):
        active = np.ones(len(cur), dtype=bool)
        while self.remaining() > 0 and active.any():
            idx = np.flatnonzero(active)
            sets = [self._candidates(cur[i], tr) for i in idx]
            if sum(len(c) for c in sets) == 0:
                break
            Xc, sc = self._score(acq, np.vstack([c for c in sets if len(c)]))
            pos = 0
            for i, c in zip(idx, sets):
                seg_x, seg_s = Xc[pos: pos + len(c)], sc[pos: pos + len(c)]
                pos += len(c)
                if len(seg_s) and seg_s.max() > cur_s[i]:
                    j = int(np.argmax(seg_s))
                    cur[i], cur_s[i] = seg_x[j], seg_s[j]
                else:
                    active[i] = False

    def optimize(self, acq, X_obs, tr):
        self._begin()
        sp = self.space
        center = tr.center()
        pool = [center[None, :]]
        if sp.n_cat:
            nb = sp.cat_neighbors(center)
            nb = nb[tr.contains(nb)] if len(nb) else nb
            if len(nb):
                k = min(len(nb), max(1, self.n_pool // 4))
                pool.append(nb[self.rng.choice(len(nb), k, replace=False)])
        n_rand = max(0, self.n_pool - sum(len(p) for p in pool))
        if n_rand:
            pool.append(tr.sample(n_rand))
        Xp, sp_ = self._score(acq, np.vstack(pool))
        order = np.argsort(-sp_)[: self.n_starts]
        if self.parallel:                      # lock-step: all starts advance together, ONE predict() per step
            self._climb_parallel(acq, tr, Xp[order].copy(), sp_[order].copy())
            return self._best(X_obs, tr)
        for x0, s0 in zip(Xp[order], sp_[order]):
            cur, cur_s = x0, s0
            while self.remaining() > 0:
                cands = self._candidates(cur, tr)
                if len(cands) == 0:
                    break
                Xc, sc = self._score(acq, cands)
                if len(sc) == 0:
                    break
                i = int(np.argmax(sc))
                if sc[i] > cur_s:
                    cur, cur_s = Xc[i], sc[i]
                else:
                    break
        return self._best(X_obs, tr)
