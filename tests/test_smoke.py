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


def test_ackley_scale_symmetric_and_odd_levels():
    for scale in (1.0, 2.0, 32.768):
        p = Ackley(3, 5, 11, scale=scale, perm="none")
        assert abs(p(p.optimum_x()[None])[0]) < 1e-12
        assert np.array_equal(p.optimum_x()[3:], np.full(5, 5.0))          # centre label under identity map
        # two-sided symmetry: flipping a level m -> L-1-m (u -> -u) leaves f unchanged
        X = p.space.sample(50, np.random.default_rng(0)); Y = X.copy(); Y[:, 3:] = 10 - Y[:, 3:]; Y[:, :3] = 1 - Y[:, :3]
        assert np.allclose(p(X), p(Y))
    p = Ackley(3, 5, 11, perm="none")
    f0 = p(p.space.sample(100000, np.random.default_rng(1)))
    assert 20.5 < f0.mean() < 21.9                                          # standard-domain start ~ 21
    try:
        Ackley(3, 5, 10, perm="none"); assert False, "even levels must be rejected"
    except AssertionError as e:
        assert "odd" in str(e)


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


def _bar_cls():
    try:
        from tabpfn.architectures.shared.bar_distribution import FullSupportBarDistribution
        return FullSupportBarDistribution
    except Exception:
        return None


def test_tabpfn_bar_ei_matches_analytic_gaussian():
    """Fake regressor whose predictive dist of -y is N(m(x), s) on a fine grid; checks sign handling
    (fit on -y, best_f = -y_best) against closed-form Gaussian EI, for both ei_mode settings."""
    from scipy.stats import norm
    from mixbo.acquisition import ExpectedImprovement
    from mixbo.surrogates.tabpfn import TabPFNSurrogate
    Bar = _bar_cls()
    if Bar is None:
        print("  (skipped: tabpfn bar_distribution not importable)")
        return
    borders = torch.linspace(-30, 30, 3001, dtype=torch.float64)
    crit = Bar(borders)
    centers = (borders[1:] + borders[:-1]) / 2
    width = borders[1] - borders[0]
    S = 1.5

    def mfun(X):
        return -(2.0 * X[:, 0] - 0.5 * X[:, 3])      # mean of -y

    class FakeReg:
        def __init__(self, **kw): pass
        def fit(self, X, y): self.y = y; return self
        def predict(self, X, output_type="full"):
            m = torch.as_tensor(mfun(np.asarray(X)))[:, None]
            logits = (torch.distributions.Normal(m, S).log_prob(centers[None, :]) + torch.log(width)).float()
            return {"logits": logits, "criterion": crit}

    import tabpfn
    tabpfn.TabPFNRegressor = FakeReg
    sp = SearchSpace(3, [7] * 5)
    rng = np.random.default_rng(0)
    X = sp.sample(30, rng)
    for mode in ("bar", "gaussian"):
        sur = TabPFNSurrogate(sp, np.random.default_rng(1), ei_mode=mode, cat_encoding="native")
        sur.fit(X, rng.random(30))
        Xt = sp.sample(25, rng)
        mu, sd = sur.predict(Xt)
        assert np.allclose(mu, -mfun(Xt), atol=1e-3) and np.allclose(sd, S, atol=2e-2)
        acq = ExpectedImprovement(); acq.update(sur, 0.7)
        z = (0.7 - mu) / S
        ref = S * (z * norm.cdf(z) + norm.pdf(z))
        assert np.allclose(acq(Xt), ref, rtol=2e-2, atol=1e-4), mode
        assert (sur.expected_improvement(Xt, 0.7) is None) == (mode == "gaussian")


# ------------------------------------------------------------------ new problems
FUNCS = [("Ackley", 3, 5), ("Levy", 3, 5), ("Rosenbrock", 3, 5), ("Branin", 1, 1), ("Hartmann", 3, 3), ("Hartmann", 1, 2),
         ("Rastrigin", 3, 5), ("Powell", 3, 5), ("DixonPrice", 3, 5), ("Michalewicz", 3, 5), ("StyblinskiTang", 3, 5)]


def _mk(name, cont, cat, levels=11, **kw):
    kw.setdefault("rng", np.random.default_rng(0))
    return build("problem", name, cont=cont, cat=cat, levels=levels, **kw)


def test_functions_optimum_reachable_and_not_beaten():
    rng = np.random.default_rng(3)
    for name, c, k in FUNCS:
        for perm in ("none", "fixed", "seed"):
            for layout in ("cat_first", "cont_first", "interleaved"):
                for transform in (None, "log1p"):
                    p = _mk(name, c, k, perm=perm, layout=layout, transform=transform)
                    v = p(p.optimum_x()[None])[0]
                    assert abs(v - p.f_opt) < 1e-9, (name, perm, layout, transform, v, p.f_opt)
                    X = p.space.sample(2000, rng)
                    assert (p(X) >= p.f_opt - 1e-9).all(), (name, perm, layout, transform)
        # optimum is a (numerically) local minimum of the underlying function
        p = _mk(name, c, k, perm="none")
        U = p.u_star + 1e-3 * rng.normal(size=(500, len(p.u_star)))
        assert (p._f(U) >= p.f_raw_opt - 1e-12).all(), name


def test_known_optimal_values():
    assert abs(_mk("Levy", 3, 5).f_opt) < 1e-12
    assert abs(_mk("Rosenbrock", 3, 5, transform="none").f_opt) < 1e-12
    assert _mk("Rosenbrock", 3, 5).f_opt == 0.0 and _mk("Rosenbrock", 3, 5).transform == "log1p"
    assert abs(_mk("Branin", 1, 1).f_opt - 0.39788735772973816) < 1e-12
    assert abs(_mk("Hartmann", 3, 3).f_opt - (-3.32237)) < 1e-4       # literature value, 6-D
    assert abs(_mk("Hartmann", 1, 2).f_opt - (-3.86278)) < 1e-4       # literature value, 3-D
    # second global minimum of Branin is reproduced by the function itself
    b = _mk("Branin", 2, 0, perm="none"); assert abs(b._f(np.array([[9.42478, 2.475]]))[0] - 0.397887) < 1e-5


def test_known_optimal_values_extra_functions():
    assert abs(_mk("Rastrigin", 3, 5).f_opt) < 1e-12 and abs(_mk("Powell", 3, 5, transform="none").f_opt) < 1e-12
    assert abs(_mk("DixonPrice", 3, 5, transform="none").f_opt) < 1e-12
    st = _mk("StyblinskiTang", 3, 5)
    assert abs(st.f_opt / 8 + 39.1661657) < 1e-6                          # per-dimension minimum -39.16616570
    assert abs(_mk("Michalewicz", 3, 2).f_opt - (-4.687658)) < 1e-5        # literature value, d = 5
    assert abs(_mk("Michalewicz", 5, 5).f_opt - (-9.66015)) < 1e-4         # literature value, d = 10
    # Styblinski-Tang: default window (h = 6.5) keeps the second minimum x = 2.7468, h = 5 would cut it off
    assert st.u_star[0] - st.scale < 2.7468 < st.u_star[0] + st.scale
    st5 = _mk("StyblinskiTang", 3, 5, scale=5.0)
    assert not (st5.u_star[0] - st5.scale < 2.7468 < st5.u_star[0] + st5.scale)
    assert _mk("Powell", 3, 5).transform == "log1p" and _mk("DixonPrice", 3, 5).transform == "log1p"
    assert _mk("Rastrigin", 3, 5).transform == "none" and _mk("Michalewicz", 3, 5).transform == "none"


def test_ackley_refactor_matches_original_formula():
    rng = np.random.default_rng(5)
    for scale in (2.0, 32.768):
        p = _mk("Ackley", 3, 5, scale=scale, perm="none")
        X = p.space.sample(300, rng)
        u = np.hstack([2 * scale * (X[:, :3] - 0.5), -scale + 2 * scale * X[:, 3:] / 10])
        ref = -20 * np.exp(-0.2 * np.sqrt((u ** 2).mean(1))) - np.exp(np.cos(2 * np.pi * u).mean(1)) + 20 + np.e
        assert np.allclose(p(X), ref, atol=1e-9)


def test_dimension_and_level_validation():
    for name, c, k in (("Branin", 2, 1), ("Hartmann", 2, 2), ("Levy", 1, 0), ("Powell", 3, 4), ("DixonPrice", 1, 0)):
        try:
            _mk(name, c, k); assert False, (name, c, k)
        except ValueError:
            pass
    try:
        _mk("Levy", 3, 5, levels=10); assert False
    except AssertionError as e:
        assert "odd" in str(e)


def test_layout_changes_asymmetric_functions_but_not_ackley():
    rng = np.random.default_rng(7)
    X = _mk("Hartmann", 3, 3).space.sample(200, rng)
    a, b = _mk("Hartmann", 3, 3, perm="none")(X), _mk("Hartmann", 3, 3, perm="none", layout="cont_first")(X)
    assert not np.allclose(a, b)
    X = _mk("Ackley", 3, 5).space.sample(200, rng)
    assert np.allclose(_mk("Ackley", 3, 5, perm="none")(X), _mk("Ackley", 3, 5, perm="none", layout="interleaved")(X))


def test_config_tags_and_defaults():
    t = lambda **kw: ExperimentConfig(problem=dict(kw)).resolve().problem_tag()
    assert t(name="Ackley", cont=3, cat=5, levels=11) == "Ackley_cont3_cat5_levels11_scale32.768"   # unchanged -> old results stay valid
    assert t(name="Rosenbrock", cont=3, cat=5, levels=11) == "Rosenbrock_cont3_cat5_levels11_scale7.5_transformlog1p"
    assert t(name="Levy", cont=3, cat=5, levels=11, layout="interleaved").endswith("_layout-interleaved")
    assert t(name="Hartmann", cont=3, cat=3, levels=11, perm="none").endswith("_perm-none")
    assert t(name="Powell", cont=3, cat=5, levels=11) == "Powell_cont3_cat5_levels11_scale4.5_transformlog1p"
    assert t(name="StyblinskiTang", cont=3, cat=5, levels=11) == "StyblinskiTang_cont3_cat5_levels11_scale6.5"


def test_every_function_runs_end_to_end():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        for name, c, k in FUNCS:
            cfg = _small(problem=dict(name=name, cont=c, cat=k, levels=11), budget=12, n_init=8)
            r = json.load(open(run(cfg, results_dir=d, verbose=False)[0]))
            assert len(r["y"]) == 12 and np.isfinite(r["y"]).all()
            assert r["problem"]["function"] == name and r["f_opt"] == r["problem"]["f_opt"]
            assert (np.array(r["best_so_far"]) >= r["f_opt"] - 1e-9).all()


def test_tr_kwargs_tags_and_validation():
    from mixbo import ConfigError, validate
    base = ExperimentConfig(surrogate="GP(O)", optimizer="SA")
    assert base.method_tag() == "GP(O)__EI__SA__tr1" and base.display_name() == "GP(O)+EI+SA+TR"     # unchanged
    c = ExperimentConfig(surrogate="GP(O)", optimizer="SA", tr_kwargs=dict(succ_tol=3, fail_tol=8))
    assert c.method_tag() == "GP(O)__EI__SA__tr1-fail_tol8_succ_tol3"
    assert c.display_name() == "GP(O)+EI+SA+TR[fail_tol=8,succ_tol=3]"
    o = ExperimentConfig(surrogate="GP(O)", optimizer="HC", optimizer_kwargs=dict(parallel=True, n_starts=5))
    assert o.method_tag() == "GP(O)__EI__HC-n_starts5_parallelTrue__tr1"
    assert o.display_name() == "GP(O)+EI+HC{n_starts=5,parallel=True}+TR"
    assert ExperimentConfig(preset="CoCaBO", optimizer_kwargs=dict(parallel=True)).method_tag() == "CoCaBO__tr1"   # unused -> ignored
    off = ExperimentConfig(surrogate="GP(O)", optimizer="SA", trust_region=False, tr_kwargs=dict(fail_tol=8))
    assert off.method_tag() == "GP(O)__EI__SA__tr0" and off.display_name() == "GP(O)+EI+SA"           # ignored when TR is off
    for bad in (ExperimentConfig(tr_kwargs=dict(bogus=1)),
                ExperimentConfig(problem=dict(name="Branin", cont=3, cat=5, levels=11)),
                ExperimentConfig(problem=dict(name="Levy", cont=3, cat=5, levels=10))):
        try:
            validate(bad); assert False
        except ConfigError:
            pass


def test_compare_reports_tr_activity():
    import subprocess, tempfile
    with tempfile.TemporaryDirectory() as d:
        common = dict(n_init=8, budget=30, acq_evals=100, seeds=[0, 1, 2], surrogate_kwargs=dict(n_steps=10, n_restarts=1),
                      problem=dict(name="Ackley", cont=3, cat=5, levels=11))
        for kw in (dict(), dict(tr_kwargs=dict(fail_tol=2)), dict(trust_region=False)):
            run(ExperimentConfig(surrogate="GP(O)", optimizer="SA", **common, **kw), results_dir=d, verbose=False)
        prob = next(Path(d).iterdir())
        out = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "scripts" / "compare.py"), str(prob),
                              "--checkpoints", "20", "--n-boot", "100"], capture_output=True, text=True, check=True).stdout
        assert "trust region activity" in out and "(TR off)" in out
        sec = out[out.index("trust region activity"):].splitlines()[2:5]
        act = {l.split()[0]: l for l in sec}
        either = lambda l: float(l.split()[3].rstrip("%"))              # share of steps with a restricted TR
        # initial sizes (L_h=4<5, L_x=0.8<1) count as restricted, so the default is >0 but clearly lower
        assert either(act["GP(O)+EI+SA+TR"]) < 50 < either(act["GP(O)+EI+SA+TR[fail_tol=2]"]) or \
            either(act["GP(O)+EI+SA+TR"]) < either(act["GP(O)+EI+SA+TR[fail_tol=2]"])
        assert (prob.parent / f"{prob.name}_regret.png").exists()


def test_srs_and_parallel_hc_budget_calls_and_trust_region():
    from mixbo.acquisition import ExpectedImprovement
    sp = SearchSpace(3, [7] * 5); rng = np.random.default_rng(0)
    p = Ackley(3, 5, 7, perm="none"); X = sp.sample(60, rng); y = p(X)
    gp = build("surrogate", "GP(O)", sp, np.random.default_rng(1), n_steps=10, n_restarts=1).fit(X, y, n_ref=20)
    acq = ExpectedImprovement(); acq.update(gp, y.min())
    for enabled in (True, False):
        tr = TrustRegion(sp, np.random.default_rng(2), enabled=enabled); tr.begin_window(X, y)
        if enabled:
            tr.L_h, tr.L_x = 2, 0.5                              # a clearly restricted region
        for name, kw, max_calls in (("SRS", {}, 4), ("HC", dict(parallel=True, n_starts=3), 14), ("HC", dict(parallel=False), 40)):
            opt = build("optimizer", name, sp, np.random.default_rng(3), max_evals=500, **kw)
            x = opt.optimize(acq, X, tr)
            assert x.shape == (1, sp.dim) and tr.contains(x).all()
            assert opt.n_evals <= 500 and 1 <= opt.n_calls <= max_calls, (name, kw, opt.n_calls, opt.n_evals)
            assert not (np.all(X == x, axis=1)).any()               # never proposes an already observed point
    # budget split of SRS: 40% stage 1, the rest over (top_k+1) survivors x rounds
    o = build("optimizer", "SRS", sp, np.random.default_rng(0), max_evals=1000)
    assert (o.n_candidates, o.n_local) == (400, 39)


def test_srs_end_to_end_logs_few_calls():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        cfg = _small(optimizer="SRS", budget=16, n_init=8)
        r = json.load(open(run(cfg, results_dir=d, verbose=False)[0]))
        assert all(st["surrogate_calls"] <= 4 and st["acq_evals"] <= 150 for st in r["steps"])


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
