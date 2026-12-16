import sys, json, tempfile
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mixbo import ExperimentConfig, run, build_loop, build
from mixbo.space import SearchSpace
from mixbo.trust_region import TrustRegion
from mixbo.problems import Ackley


def test_ackley_optimum_all_modes():
    for perm in ("none", "fixed", "seed"):
        p = Ackley(3, 5, 7, perm=perm, rng=np.random.default_rng(0))
        assert abs(p(p.optimum_x()[None])[0]) < 1e-12
        X = p.space.sample(200, np.random.default_rng(1))
        assert (p(X) >= -1e-12).all()


def test_tr_project_and_contains():
    sp = SearchSpace(3, [7] * 5)
    rng = np.random.default_rng(0)
    tr = TrustRegion(sp, rng)
    X0 = sp.sample(20, rng); y0 = rng.random(20)
    tr.begin_window(X0, y0)
    assert tr.L_h == 4
    for _ in range(50):
        P = tr.project(sp.sample(100, rng))
        assert tr.contains(P).all()
        assert (sp.hamming(P, tr.center()) <= tr.L_h).all()
        S = tr.sample(100)
        assert tr.contains(S).all()
    # shrink to restart: 4 -> 2 -> 1 -> 0 with fail_tol = 40 each
    flag = False
    for i in range(3 * 40):
        flag = tr.update(X0[0], 1e9)
    assert flag and tr.L_h == 0
    Xn = tr.restart(20)
    assert len(Xn) == 20 and tr.L_h == 4 and tr.n_restarts == 1


def test_kernels_psd_and_predict():
    sp = SearchSpace(3, [7] * 5)
    rng = np.random.default_rng(0)
    p = Ackley(3, 5, 7, perm="none")
    X = sp.sample(40, rng); y = p(X)
    for name in ("GP(O)", "GP(TO)", "GP(Dict)"):
        gp = build("surrogate", name, sp, np.random.default_rng(1), n_steps=30, n_restarts=2)
        gp.fit(X, y, n_ref=20)
        mu, sd = gp.predict(X)
        assert np.isfinite(mu).all() and (sd > 0).all()
        assert np.abs(mu - y).mean() < y.std()          # fits training data
        data = gp._data
        K = gp._kernel(gp.hp, data, data).numpy()
        assert np.linalg.eigvalsh((K + K.T) / 2).min() > -1e-6, name


def test_same_seed_same_init_across_methods():
    a = build_loop(ExperimentConfig(surrogate="GP(O)", optimizer="GA", n_init=10, budget=15), 7)
    b = build_loop(ExperimentConfig(surrogate="GP(TO)", optimizer="SA", n_init=10, budget=15), 7)
    assert np.array_equal(a.X_init, b.X_init)
    assert np.array_equal(a.problem.perms, b.problem.perms)


def _small(**kw):
    base = dict(n_init=8, budget=14, acq_evals=150, seeds=[0],
                surrogate_kwargs=dict(n_steps=20, n_restarts=1))
    base.update(kw)
    return ExperimentConfig(**base)


def test_all_combinations_run_and_resume():
    with tempfile.TemporaryDirectory() as d:
        cfgs = [_small(surrogate=s, optimizer=o) for s in ("GP(O)", "GP(TO)", "GP(Dict)") for o in ("HC", "GA", "SA")]
        cfgs += [_small(preset="CoCaBO"), _small(preset="Casmo"), _small(surrogate="GP(O)", optimizer="HC", trust_region=False)]
        for cfg in cfgs:
            paths = run(cfg, results_dir=d, verbose=False)
            r = json.load(open(paths[0]))
            assert len(r["y"]) == 14 and len(r["steps"]) == 6
            assert all(s["acq_evals"] <= 150 for s in r["steps"])
            assert r["best_so_far"][-1] <= min(r["y"][:8]) + 1e-12
        mtime = paths[0].stat().st_mtime
        run(cfgs[-1], results_dir=d, verbose=False)            # resume -> skipped
        assert paths[0].stat().st_mtime == mtime
        try:
            run(_small(surrogate="GP(O)", optimizer="HC", trust_region=False, budget=30), results_dir=d, verbose=False)
            assert False, "config mismatch must raise"
        except RuntimeError:
            pass


def test_restart_path():
    with tempfile.TemporaryDirectory() as d:
        cfg = _small(budget=40, n_init=6, tr_kwargs=dict(fail_tol=1), seeds=[1])
        r = json.load(open(run(cfg, results_dir=d, verbose=False)[0]))
        assert len(r["y"]) == 40 and r["n_restarts"] >= 1 and "restart" in r["phase"]


if __name__ == "__main__":
    import traceback
    ok = True
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try:
                f(); print("PASS", n)
            except Exception:
                ok = False; print("FAIL", n); traceback.print_exc()
    sys.exit(0 if ok else 1)
