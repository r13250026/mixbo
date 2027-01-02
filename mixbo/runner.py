from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from .config import ExperimentConfig, ConfigError
from .registry import build, get_class, class_params
from .algorithms import ModularBO, CoCaBO, RandomSearch
from .loop import BOLoop
from .trust_region import TrustRegion


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


def _atomic_write_json(path: Path, obj):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")     # per process: parallel seeds share config.json
    with open(tmp, "w") as f:
        json.dump(_jsonable(obj), f)
    os.replace(tmp, path)


def _env_info() -> dict:
    info = dict(python=platform.python_version(), platform=platform.platform())
    for m in ("numpy", "scipy", "torch", "tabpfn"):
        try:
            info[m] = __import__(m).__version__
        except Exception:
            info[m] = None
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, cwd=Path(__file__).parent).decode().strip()
    except Exception:
        info["git_commit"] = None
    return info


def _torch_threads():
    """Part of every seed file: the thread count can change the last digits, and with them the path of a run."""
    try:
        import torch
        return torch.get_num_threads()
    except ImportError:
        return None


def device_of(cfg: ExperimentConfig) -> str:
    """Device of the surrogate: "cpu", "mps", "cuda:0"."""
    if cfg.algorithm == "Random":
        return "cpu"
    name = "GP-Over" if cfg.algorithm == "CoCaBO" else cfg.surrogate
    return get_class("surrogate", name).resolve_device(**cfg.surrogate_kwargs)


def build_loop(cfg: ExperimentConfig, seed: int, verbose=False, print_every=10, prefix="") -> BOLoop:
    """Same seed -> same problem instance and same initial design for every method."""
    ss = np.random.SeedSequence(seed)
    c_init, c_prob, c_sur, c_opt, c_tr = [np.random.default_rng(s) for s in ss.spawn(5)]
    pk = dict(cfg.problem)
    problem = build("problem", pk.pop("name"), rng=c_prob, **pk)
    space = problem.space
    X_init = space.sample(cfg.n_init, c_init)
    tr = TrustRegion(space, c_tr, enabled=cfg.trust_region and cfg.algorithm != "Random", **cfg.tr_kwargs)
    surrogate = None
    if cfg.algorithm == "Random":
        alg = RandomSearch(space, c_opt)
    elif cfg.algorithm == "CoCaBO":
        surrogate = build("surrogate", "GP-Over", space, c_sur, **cfg.surrogate_kwargs)
        alg = CoCaBO(space, c_opt, surrogate, build("acquisition", cfg.acq), max_evals=cfg.acq_evals,
                     n_bo_steps=cfg.total_budget - cfg.n_init)
    else:
        surrogate = build("surrogate", cfg.surrogate, space, c_sur, **cfg.surrogate_kwargs)
        opt = build("optimizer", cfg.optimizer, space, c_opt, max_evals=cfg.acq_evals, **cfg.optimizer_kwargs)
        alg = ModularBO(surrogate, build("acquisition", cfg.acq), opt)
    loop = BOLoop(problem, alg, tr, X_init, cfg.total_budget, verbose=verbose, print_every=print_every,
                  seed=seed, header=f"{prefix}seed {seed} | {cfg.problem_title('short')} | {cfg.display_name()} | {device_of(cfg)}")
    loop.surrogate = surrogate
    loop.optimizer = getattr(alg, "optimizer", None) or getattr(alg, "search", None)       # CoCaBO: its continuous search
    return loop


def _check_kwargs(kind, name, kwargs, what):
    known = set(class_params(get_class(kind, name)))
    bad = sorted(set(kwargs) - known)
    if bad:
        raise ValueError(f"unknown {what} option(s) {bad} for {name}; known: {sorted(known - {'space', 'rng'})}")


def validate(cfg: ExperimentConfig) -> None:
    """Fail early (before any folder is created) on invalid settings."""
    try:
        cfg.resolve()
        if cfg.algorithm not in ("ModularBO", "CoCaBO", "Random"):
            raise ValueError(f"unknown algorithm '{cfg.algorithm}' (ModularBO | CoCaBO | Random)")
        pk = dict(cfg.problem)
        problem = build("problem", pk.pop("name"), rng=np.random.default_rng(0), **pk)
        TrustRegion(problem.space, np.random.default_rng(0), enabled=cfg.trust_region, **cfg.tr_kwargs)
        if cfg.algorithm == "ModularBO":
            get_class("acquisition", cfg.acq)
            _check_kwargs("surrogate", cfg.surrogate, cfg.surrogate_kwargs, "surrogate")
            _check_kwargs("optimizer", cfg.optimizer, cfg.optimizer_kwargs, "optimizer")
        elif cfg.algorithm == "CoCaBO":
            _check_kwargs("surrogate", "GP-Over", cfg.surrogate_kwargs, "surrogate")
    except (ValueError, AssertionError, TypeError, KeyError, NotImplementedError) as e:
        raise ConfigError(str(e)) from e


def run(cfg: ExperimentConfig, results_dir="results", overwrite=False, verbose=True, print_every=10, prefix="") -> list:
    validate(cfg)
    out_dir = Path(results_dir) / cfg.problem_tag() / cfg.method_tag()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / "config.json"
    if cfg_path.exists() and not overwrite:
        old = json.loads(cfg_path.read_text())
        if old.get("config") != _jsonable(cfg.core_dict()):
            raise RuntimeError(f"{cfg_path} exists with a different config; set cfg.tag or results_dir "
                               f"(or overwrite=True)")
    _atomic_write_json(cfg_path, dict(config=cfg.core_dict(), display_name=cfg.display_name(),
                                      env=_env_info(), created=time.strftime("%Y-%m-%d %H:%M:%S")))
    paths = []
    for seed in cfg.seeds:
        path = out_dir / f"seed_{seed}.json"
        paths.append(path)
        if path.exists() and not overwrite:
            if verbose:
                print(f"[skip] {path} exists")
            continue
        loop = build_loop(cfg, seed, verbose=verbose, print_every=print_every, prefix=prefix)
        res = loop.run()
        res.update(seed=seed, device=device_of(cfg), display_name=cfg.display_name(), problem=loop.problem.info(),
                   f_opt=loop.problem.f_opt, env=_env_info(), torch_threads=_torch_threads(),
                   surrogate_info=loop.surrogate.info() if loop.surrogate is not None else {},
                   optimizer_info=loop.optimizer.info() if loop.optimizer is not None else {})
        _atomic_write_json(path, res)
    return paths
