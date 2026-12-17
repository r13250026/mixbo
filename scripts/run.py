"""Run one experiment config (all seeds). Example:
    python scripts/run.py --surrogate "GP(O)" --optimizer GA --cont 3 --cat 5 --levels 7 --seeds 42 43
    python scripts/run.py --preset Casmo --seeds 42 43
    python scripts/run.py --surrogate TabPFN --optimizer GA --surrogate-kwargs '{"cat_encoding": "native"}'
    python scripts/run.py --config my_config.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mixbo import ExperimentConfig, ConfigError, run, available, validate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="JSON file with ExperimentConfig fields")
    ap.add_argument("--preset", choices=["Casmo", "BODi", "CoCaBO"])
    ap.add_argument("--surrogate", default="GP(O)")
    ap.add_argument("--acq", default="EI")
    ap.add_argument("--optimizer", default="HC")
    ap.add_argument("--no-tr", action="store_true")
    ap.add_argument("--problem", default="Ackley", choices=available("problem"),
                    help="Branin needs --cont+--cat = 2, Hartmann 3 or 6")
    ap.add_argument("--cont", type=int, default=3)
    ap.add_argument("--cat", type=int, default=5)
    ap.add_argument("--levels", type=int, default=7)
    ap.add_argument("--scale", type=float, default=None,
                    help="window half-width in the function's own units; default = half the standard domain "
                         "(Ackley 32.768, Levy 10, Rosenbrock 7.5, Branin 7.5, Hartmann 0.5)")
    ap.add_argument("--layout", default="cat_first", choices=["cat_first", "cont_first", "interleaved"],
                    help="which function coordinates are categorical (irrelevant for Ackley)")
    ap.add_argument("--transform", default=None, choices=["none", "log1p"],
                    help="objective transform (default: log1p for Rosenbrock, none otherwise)")
    ap.add_argument("--perm", default="seed", choices=["seed", "fixed", "none"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--n-init", type=int, default=20)
    ap.add_argument("--budget", type=int, default=200, help="total evaluations (incl. init)")
    ap.add_argument("--acq-evals", type=int, default=1000)
    ap.add_argument("--surrogate-kwargs", default="{}", help='JSON, e.g. \'{"cat_encoding": "native"}\'')
    ap.add_argument("--tr-kwargs", default="{}",
                    help='JSON for the trust region, e.g. \'{"fail_tol": 8, "succ_tol": 3}\' '
                         '(non-default values are added to the result folder name)')
    ap.add_argument("--optimizer-kwargs", default="{}", help="JSON passed to the optimiser")
    ap.add_argument("--tag", default="")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.config:
        cfg = ExperimentConfig(**json.load(open(a.config)))
    else:
        cfg = ExperimentConfig(
            preset=a.preset, surrogate=a.surrogate, acq=a.acq, optimizer=a.optimizer,
            trust_region=not a.no_tr, seeds=a.seeds, n_init=a.n_init, budget=a.budget,
            acq_evals=a.acq_evals, tag=a.tag,
            surrogate_kwargs=json.loads(a.surrogate_kwargs), optimizer_kwargs=json.loads(a.optimizer_kwargs),
            tr_kwargs=json.loads(a.tr_kwargs),
            problem=dict(name=a.problem, cont=a.cont, cat=a.cat, levels=a.levels,
                         **({} if a.scale is None else {"scale": a.scale}),
                         **({} if a.transform is None else {"transform": a.transform}),
                         **({} if a.layout == "cat_first" else {"layout": a.layout}),
                         **({} if a.perm == "seed" else {"perm": a.perm})))
    try:
        validate(cfg)
    except ConfigError as e:
        sys.exit(f"error: {e}")
    run(cfg, results_dir=a.results_dir, overwrite=a.overwrite)


if __name__ == "__main__":
    main()
