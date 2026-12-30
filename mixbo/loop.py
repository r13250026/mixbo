from __future__ import annotations

import time

import numpy as np


def fmt_time(seconds) -> str:
    """0:07, 12:30, 1:02:03"""
    s = int(round(seconds))
    h, m, s = s // 3600, s % 3600 // 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class BOLoop:
    """Sequential (q=1) BO loop with TR windows.

    * ``budget`` = total number of objective evaluations, *including* the initial design and any restart points.
    * The surrogate only sees the data of the current TR window (since the last restart).
    """

    def __init__(self, problem, algorithm, tr, X_init, budget, verbose=False, print_every=10, header="", seed=""):
        self.problem, self.algorithm, self.tr = problem, algorithm, tr
        self.X_init, self.budget, self.verbose = np.asarray(X_init, float), int(budget), verbose
        self.print_every, self.header, self.seed = int(print_every), header, str(seed)

    def _print_header(self):
        print(f"\n{self.header}\n{'seed':>5s}{'eval':>10s}{'best':>11s}{'elapsed':>10s}{'ETA':>10s}"
              + (f"{'TR L_h':>9s}{'TR L_x':>8s}{'restarts':>10s}" if self.tr.enabled else ""), flush=True)

    def _print_row(self, y, elapsed, eta):
        row = f"{self.seed:>5s}{f'{len(y)}/{self.budget}':>10s}{y.min():11.4g}{fmt_time(elapsed):>10s}{fmt_time(eta):>10s}"
        if self.tr.enabled:
            st = self.tr.state()
            row += f"{st['L_h']:>9}{st['L_x']:8.2f}{st['restarts']:10d}"
        print(row, flush=True)

    def run(self) -> dict:
        show = self.verbose and self.print_every > 0
        if show:
            self._print_header()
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
            if show and len(steps) % self.print_every == 0:
                el = time.perf_counter() - t_start
                self._print_row(y, el, el / len(steps) * (self.budget - len(y)))
        if show:
            print(f"seed {self.seed} done   best {y.min():.4g}   time {fmt_time(time.perf_counter() - t_start)}", flush=True)
        return dict(X=X, y=y, phase=phase, best_so_far=np.minimum.accumulate(y),
                    steps=steps, n_restarts=tr.n_restarts, total_time=time.perf_counter() - t_start)
