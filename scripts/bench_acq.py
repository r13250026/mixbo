"""Compare acquisition optimisers on IDENTICAL fitted surrogates (differences come only from the optimiser).

    python scripts/bench_acq.py --surrogate GP-Over --problem Levy --trials 20 --n-train 100
    python scripts/bench_acq.py --surrogate TabPFN --trials 5          # real wall-clock per predict() call

Each trial draws a random dataset, fits the surrogate once, and runs every optimiser with the same budget
(--acq-evals).  Reported per optimiser: predict() calls and evaluated points per BO iteration, wall time,
and the EI of the chosen point relative to the best EI found by any optimiser in that trial
(1.0 = best of all; 'near-best' = share of trials within 95% of the best).
Optimiser spec: NAME or NAME:key=value,key=value   e.g.  HC:n_starts=5,max_evals=2000  or  SRS:max_evals=3000
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mixbo import build, available  # noqa: E402
from mixbo.acquisition import ExpectedImprovement  # noqa: E402
from mixbo.trust_region import TrustRegion  # noqa: E402
from mixbo.problems import fixed_dims  # noqa: E402


def parse_spec(s):
    name, _, kw = s.partition(":")
    d = {}
    for item in filter(None, kw.split(",")):
        k, v = item.split("=")
        d[k] = float(v) if "." in v else int(v)
    return name, d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--surrogate", default="GP-Over")
    ap.add_argument("--surrogate-kwargs", default="{}")
    ap.add_argument("--problem", default="Ackley", choices=available("problem"))
    ap.add_argument("--cont", type=int, default=3)
    ap.add_argument("--cat", type=int, default=5)
    ap.add_argument("--levels", type=int, default=11)
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--acq-evals", type=int, default=2000)
    ap.add_argument("--tr", action="store_true", help="use a trust region (default: optimise over the whole space)")
    ap.add_argument("--optimizers", nargs="+",
                    default=["HC", "HC-seq", "GA", "SA", "SRS"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import json
    sk = json.loads(a.surrogate_kwargs)
    specs = [parse_spec(s) for s in a.optimizers]
    labels = [s for s in a.optimizers]
    stats = {l: dict(calls=[], evals=[], t=[], ei=[]) for l in labels}
    rel_rows, skipped = [], 0
    for t in range(a.trials):
        ss = np.random.SeedSequence([a.seed, t]); r_prob, r_data, r_sur, r_tr = [np.random.default_rng(s) for s in ss.spawn(4)]
        dims = fixed_dims(a.problem) or dict(cont=a.cont, cat=a.cat, levels=a.levels)
        prob = build("problem", a.problem, **dims, rng=r_prob)
        sp = prob.space
        X = sp.sample(a.n_train, r_data); y = prob(X)
        sur = build("surrogate", a.surrogate, sp, r_sur, **sk).fit(X, y, n_ref=min(20, len(y)))
        acq = ExpectedImprovement(); acq.update(sur, float(y.min()))
        tr = TrustRegion(sp, r_tr, enabled=a.tr); tr.begin_window(X, y)
        eis = []
        for (name, kw), lab in zip(specs, labels):
            kw = dict(kw); budget = kw.pop("max_evals", a.acq_evals)      # per-optimiser budget override
            opt = build("optimizer", name, sp, np.random.default_rng(1000 + t), max_evals=budget, **kw)
            t0 = time.perf_counter(); x = opt.optimize(acq, X, tr); dt = time.perf_counter() - t0
            ei = float(acq(x)[0]); eis.append(ei)
            s = stats[lab]; s["calls"].append(opt.n_calls); s["evals"].append(opt.n_evals); s["t"].append(dt); s["ei"].append(ei)
        if max(eis) <= 0:
            skipped += 1; rel_rows.append([np.nan] * len(labels))
        else:
            rel_rows.append([e / max(eis) for e in eis])
    rel = np.array(rel_rows)
    print(f"\nsurrogate {a.surrogate} | problem {a.problem} c{dims['cont']}/k{dims['cat']}/L{dims['levels']} | n_train {a.n_train} | "
          f"{'TR on' if a.tr else 'no TR'} | budget {a.acq_evals} | {a.trials} trials"
          + (f" ({skipped} skipped: EI = 0 for every optimiser)" if skipped else ""))
    print(f"{'optimiser':28s}{'calls':>7s}{'points':>8s}{'time [s]':>10s}{'rel. EI':>9s}{'near-best':>11s}{'best':>6s}")
    best_idx = np.nanargmax(rel, axis=1) if len(rel) else []
    for k, lab in enumerate(labels):
        s = stats[lab]; col = rel[:, k]; ok = ~np.isnan(col)
        wins = int(sum(1 for i, b in enumerate(best_idx) if ok[i] and rel[i, k] >= 0.9999))
        print(f"{lab:28s}{np.mean(s['calls']):7.1f}{np.mean(s['evals']):8.0f}{np.mean(s['t']):10.3f}"
              f"{np.nanmean(col):9.3f}{100 * np.mean(col[ok] >= 0.95):10.0f}%{wins:6d}")


if __name__ == "__main__":
    main()
