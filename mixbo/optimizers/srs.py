"""Sampled Refinement Search (SRS): few, large acquisition batches (suited to TabPFN, whose cost is per predict() call).

Port of the user's MCBO optimizer (sampled_refinement_acq_optimizer.py) to this framework:
  stage 1  score ``n_candidates`` random points inside the trust region + the incumbent in ONE batch
  stage 2  the best ``top_k`` (+ incumbent) are refined for ``n_local_rounds`` rounds; every round each survivor
           produces ``n_local`` proposals scored in ONE batch:
             continuous : + N(0, sigma) (sigma = num_sigma * 0.5**round), clipped to the TR box
             categorical: flip 1..max_flip variables (max_flip shrinks by 1 per round) to another level
           proposals outside the Hamming TR are discarded (not scored); a survivor is replaced by its best proposal
           only if that is better (elitist).
  result   best not-yet-observed point among everything scored.
predict() calls per BO iteration = 1 + n_local_rounds.  If n_candidates / n_local are not given they are derived from
``max_evals`` (about 40% of the budget in stage 1), so SRS gets the same budget as the other optimisers.
"""
from __future__ import annotations

import numpy as np

from ..registry import register
from .base import AcqOptimizer


@register("optimizer", "SRS")
class SampledRefinement(AcqOptimizer):
    def __init__(self, space, rng, max_evals=1000, n_candidates=None, top_k=4, n_local_rounds=3, n_local=None,
                 num_sigma=0.1, max_n_flip=3, include_incumbent=True, **kw):
        super().__init__(space, rng, max_evals)
        self.top_k, self.n_local_rounds = top_k, n_local_rounds
        self.num_sigma, self.max_n_flip, self.include_incumbent = num_sigma, max_n_flip, include_incumbent
        self.n_candidates = int(0.4 * max_evals) if n_candidates is None else n_candidates
        m = top_k + int(include_incumbent)
        self.n_local = (max(1, (max_evals - self.n_candidates - 1) // (m * n_local_rounds))
                        if n_local is None else n_local)

    def _propose(self, parents, sigma, max_flip, tr):
        sp, rng = self.space, self.rng
        props = np.repeat(parents, self.n_local, axis=0)
        n = len(props)
        if sp.n_cont:
            lo, hi = tr.box()
            props[:, : sp.n_cont] = np.clip(props[:, : sp.n_cont] + rng.normal(0, sigma, (n, sp.n_cont)), lo, hi)
        if sp.n_cat:
            k = rng.integers(1, min(max_flip, sp.n_cat) + 1, size=n)
            for i in range(n):
                for j in rng.choice(sp.n_cat, size=int(k[i]), replace=False):
                    L = sp.cat_levels[j]
                    col = sp.n_cont + j
                    props[i, col] = (int(round(props[i, col])) + rng.integers(1, L)) % L
        return props

    def optimize(self, acq, X_obs, tr):
        self._begin()
        center = tr.center()
        cand = tr.sample(self.n_candidates)
        batch = np.vstack([cand, center[None, :]]) if self.include_incumbent else cand
        batch, a = self._score(acq, batch)                                     # ONE call
        n_c = min(len(cand), len(batch))
        top = np.argsort(-a[:n_c])[: min(self.top_k, n_c)]
        seeds, seed_a = batch[top].copy(), a[top].copy()
        if self.include_incumbent and len(batch) > len(cand):
            seeds, seed_a = np.vstack([seeds, batch[-1:]]), np.concatenate([seed_a, a[-1:]])
        for r in range(self.n_local_rounds):
            if self.remaining() <= 0:
                break
            props = self._propose(seeds, self.num_sigma * 0.5 ** r, max(1, self.max_n_flip - r), tr)
            valid = tr.contains(props)
            if not valid.any():
                continue
            idx = np.flatnonzero(valid)
            Xp, ap = self._score(acq, props[idx])                              # ONE call per round
            full = np.full(len(props), -np.inf)
            full[idx[: len(ap)]] = ap
            mat = full.reshape(len(seeds), self.n_local)
            bj = mat.argmax(1)
            best = mat[np.arange(len(seeds)), bj]
            improved = best > seed_a
            picked = props.reshape(len(seeds), self.n_local, -1)[np.arange(len(seeds)), bj]
            seeds[improved], seed_a[improved] = picked[improved], best[improved]
        return self._best(X_obs, tr)
