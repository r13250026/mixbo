from __future__ import annotations

import time

import numpy as np


class BOLoop:
    """Sequential (q=1) BO loop with TR windows.

    * ``budget`` = total number of objective evaluations, *including* the initial design and any restart points.
    * The surrogate only sees the data of the current TR window (since the last restart).
    """

    def __init__(self, problem, algorithm, tr, X_init, budget, verbose=False, print_every=10, tag=""):
        self.problem, self.algorithm, self.tr = problem, algorithm, tr
        self.X_init, self.budget, self.verbose = np.asarray(X_init, float), int(budget), verbose
        self.print_every, self.tag = int(print_every), tag

    def run(self) -> dict:
        t_start = time.perf_counter()
        problem, alg, tr = self.problem, self.algorithm, self.tr
        n_init = len(self.X_init)
        X = self.X_init.copy()
        y = np.asarray(problem(X), float)
        phase = ["init"] * n_init
        tr.begin_window(X, y)
        ws, n_ref, restart_pending = 0, n_init, False
        steps = []
        while len(y) < self.budget:
            if restart_pending:
                n_new = min(n_init, self.budget - len(y))
                Xn = tr.restart(n_new)
                yn = np.asarray(problem(Xn), float)
                ws = len(y)
                X, y = np.vstack([X, Xn]), np.concatenate([y, yn])
                phase += ["restart"] * len(yn)
                tr.begin_window(Xn, yn)
                n_ref, restart_pending = len(yn), False
                continue
            t0 = time.perf_counter()
            x = alg.suggest(X[ws:], y[ws:], tr, n_ref)
            y_new = float(problem(x)[0])
            alg.observe(x[0], y_new)
            restart_pending = tr.update(x[0], y_new)
            X, y = np.vstack([X, x]), np.concatenate([y, [y_new]])
            phase.append("bo")
            steps.append(dict(eval_idx=len(y), y=y_new, best_so_far=float(y.min()),
                              step_time=time.perf_counter() - t0, window_start=ws,
                              tr=tr.state(), **alg.stats()))
            if self.verbose and self.print_every > 0 and len(steps) % self.print_every == 0:
                el = time.perf_counter() - t_start
                eta = el / len(steps) * (self.budget - len(y))
                msg = f"[{self.tag}] eval {len(y):4d}/{self.budget}  best {y.min():.4g}  ({el / 60:.1f} min, ETA {eta / 60:.0f} min)"
                if tr.enabled:
                    st = tr.state()
                    msg += f"   TR h={st['L_h']} x={st['L_x']:.2f}" + (f" restarts={st['restarts']}" if st["restarts"] else "")
                print(msg, flush=True)
        return dict(X=X, y=y, phase=phase, best_so_far=np.minimum.accumulate(y),
                    steps=steps, n_restarts=tr.n_restarts, total_time=time.perf_counter() - t_start)
