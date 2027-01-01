"""Run experiments from a config file and/or flags.  Resumable (finished seeds are skipped) and parallel.

    python scripts/run.py examples/main.json --dry-run                 # what is done / what is left
    python scripts/run.py examples/main.json --jobs 2                  # run everything that is missing
    python scripts/run.py examples/single.json --seeds 1-5 --tr        # flags override the file
    python scripts/run.py --surrogate GP-Trans --optimizer HC --problem Levy --cont 3 --cat 5 --levels 11 --seeds 1-20
    python scripts/run.py --surrogate GP-Trans --problem Func2C         # fixed variables: no --cont / --cat / --levels
    python scripts/run.py examples/main.json --problems Levy --methods TabPFN --max-seeds 10

Config file: either ONE experiment (ExperimentConfig fields + "problem": {...}) or a grid
  {"shared": {...}, "problems": [{"name": "Ackley", "cont": 3, "cat": 5, "levels": 11}, ...], "methods": [{...}, ...]}
where every (problem, method) gets  shared + method fields  (method fields override shared ones).
Seeds: "1-20" (both ends included), "1-5,10", [1, 2, 3], {"start": 1, "count": 20}.
A task is one (problem, method, seed).  Ctrl-C and re-run the same command to continue; a failing task is logged to
<results_dir>/failures.log and the others continue.
"""
import argparse
import json
import multiprocessing as mp
import os
import signal
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mixbo import ExperimentConfig, ConfigError, run, validate, available  # noqa: E402
from mixbo.loop import fmt_time  # noqa: E402
from mixbo.problems import fixed_dims  # noqa: E402
from mixbo.runner import device_of  # noqa: E402

COST_RANK = {"TabPFN": 4, "GP-Dict": 2, "GP-Trans": 1.5, "GP-Over": 1}      # slow tasks first (load balance)
FIELDS = ["surrogate", "acq", "optimizer", "algorithm", "n_init", "budget", "acq_evals", "tag", "label"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="JSON/YAML file (single experiment or grid)")
    g = ap.add_argument_group("experiment (flags override the config file)")
    g.add_argument("--surrogate"); g.add_argument("--acq"); g.add_argument("--optimizer")
    g.add_argument("--algorithm", choices=["ModularBO", "CoCaBO", "Random"])
    g.add_argument("--tr", action="store_const", const=True, default=None, help="enable the trust region")
    g.add_argument("--n-init", type=int); g.add_argument("--budget", type=int, help="total evaluations incl. init")
    g.add_argument("--acq-evals", type=int); g.add_argument("--seeds", help='e.g. "1-20", "1-5,10"')
    g.add_argument("--surrogate-kwargs", help="JSON"); g.add_argument("--optimizer-kwargs", help="JSON")
    g.add_argument("--tr-kwargs", help="JSON"); g.add_argument("--tag"); g.add_argument("--label")
    p = ap.add_argument_group("problem")
    p.add_argument("--problem", choices=available("problem"), help="replaces the problems of the config file")
    p.add_argument("--cont", type=int); p.add_argument("--cat", type=int); p.add_argument("--levels", type=int)
    p.add_argument("--scale", type=float, help="window half-width (default: per problem)")
    p.add_argument("--perm", choices=["seed", "fixed", "none"]); p.add_argument("--transform", choices=["none", "log1p"])
    p.add_argument("--layout", choices=["cat_first", "cont_first", "interleaved"])
    c = ap.add_argument_group("run control")
    c.add_argument("--results-dir", default="results")
    c.add_argument("--jobs", type=int, default=1, help="worker processes (TabPFN on CPU: jobs compete for the cores)")
    c.add_argument("--max-seeds", type=int, help="only the first N seeds of every experiment")
    c.add_argument("--problems", nargs="+", help="keep problems whose folder name contains one of these")
    c.add_argument("--methods", nargs="+", help="keep methods whose label / folder contains one of these")
    c.add_argument("--print-every", type=int, default=10, help="progress line every N evaluations (0 = off; jobs=1 only)")
    c.add_argument("--dry-run", action="store_true"); c.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def load_file(path):
    text = Path(path).read_text()
    if str(path).endswith((".yaml", ".yml")):
        import yaml
        return yaml.safe_load(text)
    return json.loads(text)


def assemble_grid(a):
    g = load_file(a.config) if a.config else {}
    if "methods" not in g or "problems" not in g:                       # one experiment -> 1 problem x 1 method
        g = dict(g)
        prob = g.pop("problem", None)
        g = {"shared": g, "problems": [prob] if prob else [], "methods": [{}]}
    shared = g.setdefault("shared", {})
    for k in FIELDS:
        if getattr(a, k) is not None:
            shared[k] = getattr(a, k)
    if a.tr:
        shared["trust_region"] = True
    for k in ("surrogate_kwargs", "optimizer_kwargs", "tr_kwargs"):
        if getattr(a, k) is not None:
            shared[k] = json.loads(getattr(a, k))
    if a.seeds is not None:
        shared["seeds"] = a.seeds
    problems = g["problems"]
    if a.problem or not problems:
        name = a.problem or "Ackley"
        problems = [dict(name=name) if fixed_dims(name) else dict(name=name, cont=3, cat=5, levels=11)]
    flags = {k: getattr(a, k) for k in ("cont", "cat", "levels", "scale", "perm", "transform", "layout")
             if getattr(a, k) is not None}
    g["problems"] = [{**p, **flags} for p in problems]
    return g


def build_configs(grid, a):
    shared = grid.get("shared", {})
    cfgs = []
    for prob in grid["problems"]:
        for m in grid["methods"]:
            d = {**deepcopy(shared), **deepcopy(m), "problem": dict(prob)}
            try:                                # filter first: --surrogate-kwargs for TabPFN must not be checked against the GPs
                cfg = ExperimentConfig(**d).resolve()
                if a.problems and not any(p.lower() in cfg.problem_tag().lower() for p in a.problems):
                    continue
                if a.methods and not any(q.lower() in (cfg.display_name() + " " + cfg.method_tag()).lower() for q in a.methods):
                    continue
                validate(cfg)
            except (ConfigError, TypeError, KeyError, ValueError) as e:
                sys.exit(f"error in config (problem {prob}, method {m}): {e}")
            if a.max_seeds:
                cfg.seeds = cfg.seeds[: a.max_seeds]
            cfgs.append(cfg)
    return cfgs


def seed_path(cfg, seed, results_dir):
    return Path(results_dir) / cfg.problem_tag() / cfg.method_tag() / f"seed_{seed}.json"


def _init_worker(threads):
    signal.signal(signal.SIGINT, signal.SIG_IGN)          # Ctrl-C is handled by the main process, which stops the workers
    import torch
    torch.set_num_threads(threads)


def _stop_workers(ex):
    """Stop at once: drop the waiting tasks and end the running ones (their seeds are not saved and will be run again)."""
    procs = list((getattr(ex, "_processes", None) or {}).values())
    ex.shutdown(wait=False, cancel_futures=True)
    for p in procs:
        p.terminate()
    for p in procs:
        p.join(5)


def _task(cfg, seed, results_dir, verbose, print_every, overwrite, prefix=""):
    t0 = time.perf_counter()
    try:
        run(replace(cfg, seeds=[seed]), results_dir=results_dir, verbose=verbose, print_every=print_every, overwrite=overwrite, prefix=prefix)
        return True, "", time.perf_counter() - t0
    except Exception:
        return False, traceback.format_exc(), time.perf_counter() - t0


def main():
    a = parse_args()
    cfgs = build_configs(assemble_grid(a), a)
    if not cfgs:
        sys.exit("nothing selected")
    tasks, rows = [], []
    for cfg in cfgs:
        todo = [s for s in cfg.seeds if a.overwrite or not seed_path(cfg, s, a.results_dir).exists()]
        rows.append((cfg.problem_tag(), cfg.display_name(), len(cfg.seeds) - len(todo), len(cfg.seeds), device_of(cfg)))
        tasks += [(cfg, s) for s in todo]
    w = max(len(r[1]) for r in rows) + 2
    print(f"{'problem':44s}{'method'.ljust(w)}{'device':10s}{'done':>8s}")
    for p, m, d, n, dev in rows:
        print(f"{p:44s}{m.ljust(w)}{dev:10s}{f'{d}/{n}':>8s}")
    print(f"\n{len(tasks)} tasks left of {sum(r[3] for r in rows)}  ({len(cfgs)} experiments)")
    if a.dry_run or not tasks:
        return
    tasks.sort(key=lambda t: -COST_RANK.get(t[0].surrogate, 1))
    Path(a.results_dir).mkdir(parents=True, exist_ok=True)
    fail_log = Path(a.results_dir) / "failures.log"
    n_fail, t_start = 0, time.perf_counter()

    def report(k, cfg, seed, ok, msg, dt):
        nonlocal n_fail
        tag = f"[{k}/{len(tasks)}] seed {seed} | {cfg.problem_title('short')} | {cfg.display_name()}"
        if ok:
            if a.jobs > 1 or a.print_every <= 0:      # otherwise the progress table already ends with a "done" line
                print(f"{tag}   done in {fmt_time(dt)}", flush=True)
        else:
            n_fail += 1
            print(f"{tag}  FAILED (see {fail_log})", flush=True)
            with open(fail_log, "a") as f:
                f.write(f"==== {time.strftime('%F %T')} {tag}\n{msg}\n")

    try:
        if a.jobs <= 1:
            for k, (cfg, s) in enumerate(tasks, 1):
                report(k, cfg, s, *_task(cfg, s, a.results_dir, a.print_every > 0, a.print_every, a.overwrite,
                                           f"[{k}/{len(tasks)}] "))
        else:
            threads = max(1, (os.cpu_count() or 1) // a.jobs)
            with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                                     initargs=(threads,)) as ex:
                try:
                    futs = {ex.submit(_task, cfg, s, a.results_dir, False, 0, a.overwrite): (cfg, s) for cfg, s in tasks}
                    for k, fu in enumerate(as_completed(futs), 1):
                        cfg, s = futs[fu]
                        report(k, cfg, s, *fu.result())
                except KeyboardInterrupt:
                    _stop_workers(ex)
                    raise
    except KeyboardInterrupt:
        print("\ninterrupted: finished seeds are saved, re-run the same command to continue", flush=True)
        sys.exit(130)
    print(f"\nfinished in {fmt_time(time.perf_counter() - t_start)}, {n_fail} failed task(s)")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
