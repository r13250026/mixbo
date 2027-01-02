import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mixbo import ExperimentConfig, ConfigError, run, build_loop, build, validate, parse_seeds  # noqa: E402
from mixbo.acquisition import ExpectedImprovement  # noqa: E402
from mixbo.problems import Ackley  # noqa: E402
from mixbo.space import SearchSpace  # noqa: E402
from mixbo.trust_region import TrustRegion  # noqa: E402


def _small(**kw):
    base = dict(n_init=8, budget=14, acq_evals=150, seeds=[0], surrogate_kwargs=dict(n_steps=20, n_restarts=1))
    base.update(kw)
    return ExperimentConfig(**base)


def _mk(name, cont, cat, levels=11, **kw):
    kw.setdefault("rng", np.random.default_rng(0))
    return build("problem", name, cont=cont, cat=cat, levels=levels, **kw)


def _fitted_gp(sp, n=60, seed=0, problem=None, steps=10):
    rng = np.random.default_rng(seed)
    p = problem or Ackley(sp.n_cont, sp.n_cat, 7, perm="none")
    X = sp.sample(n, rng); y = p(X)
    gp = build("surrogate", "GP-Over", sp, np.random.default_rng(1), n_steps=steps, n_restarts=1).fit(X, y, n_ref=20)
    acq = ExpectedImprovement(); acq.update(gp, y.min())
    return X, y, acq


# ------------------------------------------------------------------ problems
def test_ackley_optimum_all_modes():
    for perm in ("none", "fixed", "seed"):
        p = Ackley(3, 5, 7, perm=perm, rng=np.random.default_rng(0))
        assert abs(p(p.optimum_x()[None])[0]) < 1e-12
        assert (p(p.space.sample(200, np.random.default_rng(1))) >= -1e-12).all()


def test_ackley_scale_symmetric_and_odd_levels():
    for scale in (1.0, 2.0, 32.768):
        p = Ackley(3, 5, 11, scale=scale, perm="none")
        assert abs(p(p.optimum_x()[None])[0]) < 1e-12
        assert np.array_equal(p.optimum_x()[3:], np.full(5, 5.0))
        X = p.space.sample(50, np.random.default_rng(0)); Y = X.copy(); Y[:, 3:] = 10 - Y[:, 3:]; Y[:, :3] = 1 - Y[:, :3]
        assert np.allclose(p(X), p(Y))
    f0 = Ackley(3, 5, 11, perm="none")(Ackley(3, 5, 11, perm="none").space.sample(100000, np.random.default_rng(1)))
    assert 20.5 < f0.mean() < 21.9
    try:
        Ackley(3, 5, 10, perm="none"); assert False
    except AssertionError as e:
        assert "odd" in str(e)


FUNCS = [("Ackley", 3, 5), ("Levy", 3, 5), ("Rosenbrock", 3, 5), ("Branin", 1, 1), ("Hartmann", 3, 3), ("Hartmann", 1, 2),
         ("Rastrigin", 3, 5), ("Powell", 3, 5), ("DixonPrice", 3, 5), ("Michalewicz", 3, 5), ("StyblinskiTang", 3, 5)]


def test_functions_optimum_reachable_and_not_beaten():
    rng = np.random.default_rng(3)
    for name, c, k in FUNCS:
        for perm in ("none", "fixed", "seed"):
            for layout in ("cat_first", "cont_first", "interleaved"):
                for transform in (None, "log1p"):
                    p = _mk(name, c, k, perm=perm, layout=layout, transform=transform)
                    assert abs(p(p.optimum_x()[None])[0] - p.f_opt) < 1e-9, (name, perm, layout, transform)
                    assert (p(p.space.sample(1000, rng)) >= p.f_opt - 1e-9).all(), (name, perm, layout, transform)
        p = _mk(name, c, k, perm="none")
        assert (p._f(p.u_star + 1e-3 * rng.normal(size=(500, len(p.u_star)))) >= p.f_raw_opt - 1e-12).all(), name


def test_known_optimal_values():
    assert abs(_mk("Levy", 3, 5).f_opt) < 1e-12 and abs(_mk("Rosenbrock", 3, 5, transform="none").f_opt) < 1e-12
    assert _mk("Rosenbrock", 3, 5).f_opt == 0.0 and _mk("Rosenbrock", 3, 5).transform == "log1p"
    assert abs(_mk("Branin", 1, 1).f_opt - 0.39788735772973816) < 1e-12
    assert abs(_mk("Hartmann", 3, 3).f_opt + 3.32237) < 1e-4 and abs(_mk("Hartmann", 1, 2).f_opt + 3.86278) < 1e-4
    assert abs(_mk("Rastrigin", 3, 5).f_opt) < 1e-12 and abs(_mk("Powell", 3, 5, transform="none").f_opt) < 1e-12
    assert abs(_mk("StyblinskiTang", 3, 5).f_opt / 8 + 39.1661657) < 1e-6
    assert abs(_mk("Michalewicz", 3, 2).f_opt + 4.687658) < 1e-5 and abs(_mk("Michalewicz", 5, 5).f_opt + 9.66015) < 1e-4
    st = _mk("StyblinskiTang", 3, 5); st5 = _mk("StyblinskiTang", 3, 5, scale=5.0)
    assert st.u_star[0] - st.scale < 2.7468 < st.u_star[0] + st.scale
    assert not (st5.u_star[0] - st5.scale < 2.7468 < st5.u_star[0] + st5.scale)


def test_dimension_level_validation_and_layout():
    for name, c, k in (("Branin", 2, 1), ("Hartmann", 2, 2), ("Levy", 1, 0), ("Powell", 3, 4), ("DixonPrice", 1, 0)):
        try:
            _mk(name, c, k); assert False, (name, c, k)
        except ValueError:
            pass
    try:
        _mk("Levy", 3, 5, levels=10); assert False
    except AssertionError as e:
        assert "odd" in str(e)
    X = _mk("Hartmann", 3, 3).space.sample(200, np.random.default_rng(7))
    assert not np.allclose(_mk("Hartmann", 3, 3, perm="none")(X), _mk("Hartmann", 3, 3, perm="none", layout="cont_first")(X))
    X = _mk("Ackley", 3, 5).space.sample(200, np.random.default_rng(7))
    assert np.allclose(_mk("Ackley", 3, 5, perm="none")(X), _mk("Ackley", 3, 5, perm="none", layout="interleaved")(X))


# ------------------------------------------------------------------ trust region, surrogates, acquisition
def test_tr_project_and_contains():
    sp = SearchSpace(3, [7] * 5); rng = np.random.default_rng(0)
    tr = TrustRegion(sp, rng); X0 = sp.sample(20, rng); tr.begin_window(X0, rng.random(20))
    assert tr.L_h == 5 and TrustRegion(SearchSpace(1, [3] * 25), rng).L_h0 == 20     # min(20, n_cat)
    for _ in range(50):
        P = tr.project(sp.sample(100, rng))
        assert tr.contains(P).all() and (sp.hamming(P, tr.center()) <= tr.L_h).all() and tr.contains(tr.sample(100)).all()
    flag = False
    for _ in range(4 * 40):                                                          # 5 -> 3 -> 2 -> 1 -> 0
        flag = tr.update(X0[0], 1e9)
    assert flag and tr.L_h == 0
    assert len(tr.restart(20)) == 20 and tr.L_h == 5 and tr.n_restarts == 1


def test_kernels_psd_and_predict():
    sp = SearchSpace(3, [7] * 5); rng = np.random.default_rng(0)
    p = Ackley(3, 5, 7, perm="none"); X = sp.sample(40, rng); y = p(X)
    for name in ("GP-Over", "GP-Trans", "GP-Dict", "GP(O)", "GP(TO)", "GP(Dict)"):                # old names stay valid
        gp = build("surrogate", name, sp, np.random.default_rng(1), n_steps=30, n_restarts=2).fit(X, y, n_ref=20)
        mu, sd = gp.predict(X)
        assert np.isfinite(mu).all() and (sd > 0).all() and np.abs(mu - y).mean() < y.std()
        K = gp._kernel(gp.hp, gp._data, gp._data).numpy()
        assert np.linalg.eigvalsh((K + K.T) / 2).min() > -1e-6, name


def test_tabpfn_bar_ei_matches_analytic_gaussian():
    from scipy.stats import norm
    from mixbo.surrogates.tabpfn import TabPFNSurrogate
    try:
        from tabpfn.architectures.shared.bar_distribution import FullSupportBarDistribution as Bar
    except Exception:
        print("  (skipped: tabpfn bar_distribution not importable)"); return
    borders = torch.linspace(-30, 30, 3001, dtype=torch.float64); crit = Bar(borders)
    centers = (borders[1:] + borders[:-1]) / 2; width = borders[1] - borders[0]; S = 1.5
    mfun = lambda X: -(2.0 * X[:, 0] - 0.5 * X[:, 3])

    seen = []

    class FakeReg:
        def __init__(self, **kw): self.kw = kw; seen.append(kw)
        def fit(self, X, y): return self
        def predict(self, X, output_type="full"):
            m = torch.as_tensor(mfun(np.asarray(X)))[:, None]
            return {"logits": (torch.distributions.Normal(m, S).log_prob(centers[None, :]) + torch.log(width)).float(), "criterion": crit}
    import tabpfn
    tabpfn.TabPFNRegressor = FakeReg
    sp = SearchSpace(3, [7] * 5); rng = np.random.default_rng(0); X = sp.sample(30, rng)
    assert TabPFNSurrogate(sp, rng).cat_encoding == "native"                                     # native is the default
    TabPFNSurrogate(sp, np.random.default_rng(1)).fit(X, rng.random(30)); kw = seen[-1]
    assert (kw["fit_mode"], kw["kv_cache_precision"], kw["n_estimators"]) == ("fit_with_cache", "auto", 8)
    assert kw["inference_precision"] is torch.float32                                            # same precision on every machine
    assert kw["device"] == ("cuda" if torch.cuda.is_available() else "cpu")                      # never MPS by default
    TabPFNSurrogate(sp, np.random.default_rng(1), device="mps", kv_cache_precision=None).fit(X, rng.random(30))
    assert seen[-1]["device"] == "mps" and "kv_cache_precision" not in seen[-1]
    for mode in ("bar", "gaussian"):
        sur = TabPFNSurrogate(sp, np.random.default_rng(1), ei_mode=mode); sur.fit(X, rng.random(30))
        Xt = sp.sample(25, rng); mu, sd = sur.predict(Xt)
        assert np.allclose(mu, -mfun(Xt), atol=1e-3) and np.allclose(sd, S, atol=2e-2)
        acq = ExpectedImprovement(); acq.update(sur, 0.7); z = (0.7 - mu) / S
        assert np.allclose(acq(Xt), S * (z * norm.cdf(z) + norm.pdf(z)), rtol=2e-2, atol=1e-4), mode
        assert (sur.expected_improvement(Xt, 0.7) is None) == (mode == "gaussian")


# ------------------------------------------------------------------ optimisers
def test_hc_defaults_and_variants():
    sp = SearchSpace(3, [7] * 5); r = np.random.default_rng(0)
    h = build("optimizer", "HC", sp, r); s = build("optimizer", "HC-seq", sp, r)
    assert (h.parallel, h.adaptive_sigma, h.n_starts, h.perturb_frac, h.n_halvings) == (True, True, 5, 0.1, 4)
    assert (s.parallel, s.adaptive_sigma, s.n_starts) == (False, True, 5)
    c = ExperimentConfig()
    assert (c.n_init, c.total_budget, c.acq_evals, h.max_evals, h.n_pool) == (20, 220, 2000, 2000, 100)
    m = json.load(open(ROOT / "examples" / "main.json"))["shared"]
    assert (m["n_init"], m["budget"], m["acq_evals"]) == (20, 220, 2000)


def test_cocabo_gamma_and_shared_continuous_climb():
    import math
    from mixbo.optimizers import ContinuousSearch
    loop = build_loop(ExperimentConfig(algorithm="CoCaBO"), 1); alg = loop.algorithm
    g = 200 * 2 / 3                                                                              # 2/3 of the BO steps
    assert np.allclose(alg.gamma, [math.sqrt(11 * math.log(11) / ((math.e - 1) * g))] * 5)
    assert (alg.search.max_evals, alg.search.n_pool, alg.search.n_starts) == (2000, 500, 5)
    for sp in (SearchSpace(3, [7] * 5), SearchSpace(2, [3, 5])):
        X, y, acq = _fitted_gp(sp, problem=lambda Z: ((Z[:, :sp.n_cont] - 0.37) ** 2).sum(1) + (Z[:, sp.n_cont:] != 1).sum(1))
        for enabled in (True, False):
            tr = TrustRegion(sp, np.random.default_rng(2), enabled=enabled); tr.begin_window(X, y)
            cat = tr.project(sp.sample(1, np.random.default_rng(5)))[0, sp.n_cont:]
            o = ContinuousSearch(sp, np.random.default_rng(3)); x = o.optimize(acq, X, tr, cat_row=cat)
            Z = np.vstack(o._cx)
            assert (Z[:, sp.n_cont:] == cat).all() and (x[0, sp.n_cont:] == cat).all() and tr.contains(x).all()   # categories stay fixed
            assert 500 < o.n_evals <= 2000 and float(acq(x)[0]) >= np.concatenate(o._cs)[:500].max() - 1e-12


def test_optimizers_budget_calls_and_trust_region():
    sp = SearchSpace(3, [7] * 5); X, y, acq = _fitted_gp(sp)
    for enabled in (True, False):
        tr = TrustRegion(sp, np.random.default_rng(2), enabled=enabled); tr.begin_window(X, y)
        if enabled:
            tr.L_h, tr.L_x = 2, 0.5
        for name, kw, max_calls in (("SRS", {}, 4), ("HC", {}, 40), ("HC-seq", {}, 120),
                                    ("HC", dict(adaptive_sigma=False, n_starts=3), 14), ("HC-seq", dict(adaptive_sigma=False), 40),
                                    ("GA", {}, 30), ("SA", {}, 60)):
            opt = build("optimizer", name, sp, np.random.default_rng(3), max_evals=500, **kw)
            x = opt.optimize(acq, X, tr)
            assert x.shape == (1, sp.dim) and tr.contains(x).all() and not np.all(X == x, axis=1).any()
            assert opt.n_evals <= 500 and 1 <= opt.n_calls <= max_calls, (name, kw, opt.n_calls, opt.n_evals)
    o = build("optimizer", "SRS", sp, np.random.default_rng(0), max_evals=1000)
    assert (o.n_candidates, o.n_local) == (400, 39)


def test_hc_adaptive_sigma_beats_fixed_sigma_on_continuous_space():
    rng = np.random.default_rng(0)
    sc = SearchSpace(4, []); Xc = sc.sample(80, rng); pc = Ackley(4, 0, 7, perm="none"); yc = pc(Xc)
    gp = build("surrogate", "GP-Over", sc, np.random.default_rng(1), n_steps=15, n_restarts=1).fit(Xc, yc, n_ref=20)
    ac = ExpectedImprovement(); ac.update(gp, yc.min()); trc = TrustRegion(sc, np.random.default_rng(2), enabled=False); trc.begin_window(Xc, yc)
    gain = []
    for r in range(8):
        v = {}
        for k, kw in (("fixed", dict(adaptive_sigma=False, perturb_frac=0.2, n_starts=3)), ("adaptive", {})):
            o = build("optimizer", "HC", sc, np.random.default_rng(10 + r), max_evals=600, **kw); v[k] = float(ac(o.optimize(ac, Xc, trc))[0])
        gain.append(v["adaptive"] >= v["fixed"])
    assert np.mean(gain) >= 0.75


# ------------------------------------------------------------------ config, names, seeds
def test_parse_seeds():
    assert parse_seeds("1-20") == list(range(1, 21)) and parse_seeds("42-51")[-1] == 51 and parse_seeds("1-3,7") == [1, 2, 3, 7]
    assert parse_seeds({"start": 5, "count": 2}) == [5, 6] and parse_seeds([3, 4]) == [3, 4] and parse_seeds(9) == [9]
    assert ExperimentConfig(seeds="2-4").seeds == [2, 3, 4]
    try:
        parse_seeds("5-3"); assert False
    except ValueError:
        pass


def test_names_defaults_and_validation():
    t = lambda **kw: ExperimentConfig(problem=dict(kw)).resolve().problem_tag()
    assert t(name="Ackley", cont=3, cat=5, levels=11) == "Ackley_cont3_cat5_levels11"
    assert t(name="Rosenbrock", cont=3, cat=5, levels=11) == "Rosenbrock_cont3_cat5_levels11"
    assert t(name="Rosenbrock", cont=3, cat=5, levels=11, transform="none") == "Rosenbrock_cont3_cat5_levels11_transformnone"
    assert t(name="Ackley", cont=3, cat=5, levels=11, scale=2.0) == "Ackley_cont3_cat5_levels11_scale2"
    assert t(name="Ackley", cont=3, cat=5, levels=11, scale=32.768) == "Ackley_cont3_cat5_levels11"
    assert t(name="StyblinskiTang", cont=3, cat=5, levels=11) == "StyblinskiTang_cont3_cat5_levels11"
    assert t(name="Levy", cont=3, cat=5, levels=11, layout="interleaved").endswith("_layout-interleaved")
    assert t(name="Hartmann", cont=3, cat=3, levels=11, perm="none").endswith("_perm-none")
    mk = lambda **kw: ExperimentConfig(**kw).resolve()
    c = mk(surrogate="GP(TO)", optimizer="HC")
    assert (c.method_tag(), c.display_name()) == ("GP-Trans__EI__HC", "GP-Trans+HC+EI")
    c = mk(surrogate="GP-Dict", optimizer="HC-seq", trust_region=True)
    assert (c.method_tag(), c.display_name()) == ("GP-Dict__EI__HC-seq__tr", "GP-Dict+HC-seq+EI+TR")
    c = mk(surrogate="GP-Over", optimizer="SA", trust_region=True, tr_kwargs=dict(succ_tol=3, fail_tol=8))
    assert c.method_tag() == "GP-Over__EI__SA__tr-fail_tol8_succ_tol3"
    assert c.display_name() == "GP-Over+SA+EI+TR[fail_tol=8,succ_tol=3]"
    assert mk(surrogate="GP-Over", optimizer="SA", tr_kwargs=dict(fail_tol=8)).method_tag() == "GP-Over__EI__SA"        # TR off -> ignored
    assert mk(trust_region=True, tr_kwargs=dict(fail_tol=40)).method_tag().endswith("__tr")                             # default value -> no suffix
    assert mk(optimizer="HC", optimizer_kwargs=dict(n_starts=8)).method_tag() == "GP-Trans__EI__HC-n_starts8"
    assert mk(optimizer="HC", optimizer_kwargs=dict(parallel=True, n_starts=5)).method_tag() == "GP-Trans__EI__HC"      # defaults vanish
    assert mk(surrogate="TabPFN").method_tag() == "TabPFN__EI__HC"
    assert mk(surrogate="TabPFN", surrogate_kwargs=dict(cat_encoding="onehot")).method_tag() == "TabPFN-onehot__EI__HC"
    assert mk(surrogate="TabPFN", surrogate_kwargs=dict(ei_mode="gaussian")).display_name() == "TabPFN-gauss+HC+EI"
    assert (mk(algorithm="CoCaBO", optimizer_kwargs=dict(parallel=False)).method_tag(), mk(algorithm="CoCaBO").display_name()) == ("CoCaBO", "CoCaBO")
    assert (mk(algorithm="Random", trust_region=True).method_tag(), mk(algorithm="Random").display_name()) == ("Random", "Random")
    assert mk(label="Casmo-style").display_name() == "Casmo-style" and mk(label="x").core_dict() == mk().core_dict()      # label is cosmetic
    for bad in (ExperimentConfig(tr_kwargs=dict(bogus=1)), ExperimentConfig(optimizer_kwargs=dict(n_start=3)),
                ExperimentConfig(surrogate="GP-Nope"), ExperimentConfig(problem=dict(name="Branin", cont=3, cat=5, levels=11)),
                ExperimentConfig(problem=dict(name="Levy", cont=3, cat=5, levels=10)), ExperimentConfig(algorithm="Magic")):
        try:
            validate(bad); assert False, bad
        except ConfigError:
            pass


# ------------------------------------------------------------------ running
def test_same_seed_same_init_across_methods():
    a = build_loop(_small(surrogate="GP-Over", optimizer="GA"), 7)
    b = build_loop(_small(surrogate="GP-Trans", optimizer="SA"), 7)
    c = build_loop(_small(algorithm="Random"), 7)
    assert np.array_equal(a.X_init, b.X_init) and np.array_equal(a.X_init, c.X_init)
    assert np.array_equal(a.problem.perms, b.problem.perms)


def test_all_combinations_run_and_resume():
    with tempfile.TemporaryDirectory() as d:
        cfgs = [_small(surrogate=s, optimizer=o) for s in ("GP-Over", "GP-Trans", "GP-Dict") for o in ("HC", "HC-seq", "GA", "SA", "SRS")]
        cfgs += [_small(algorithm="CoCaBO"), _small(algorithm="Random"), _small(surrogate="GP-Over", optimizer="HC", trust_region=True)]
        for cfg in cfgs:
            paths = run(cfg, results_dir=d, verbose=False)
            r = json.load(open(paths[0]))
            assert len(r["y"]) == 14 and len(r["steps"]) == 6 and all(st.get("acq_evals", 0) <= 150 for st in r["steps"])
            assert r["torch_threads"] >= 1 and r["env"]["torch"] and r["surrogate_info"] == ({} if cfg.algorithm == "Random" else {"standardize": "all"})
            assert r["best_so_far"][-1] <= min(r["y"][:8]) + 1e-12
        rnd = json.load(open(run(_small(algorithm="Random"), results_dir=d, verbose=False)[0]))
        assert rnd["phase"].count("bo") == 6 and "tr" in rnd["steps"][0]
        mtime = paths[0].stat().st_mtime
        run(cfgs[-1], results_dir=d, verbose=False)
        assert paths[0].stat().st_mtime == mtime                                                     # resume -> skipped
        try:
            run(_small(surrogate="GP-Over", optimizer="HC", budget=30), results_dir=d, verbose=False)
            assert False, "config mismatch must raise"
        except RuntimeError:
            pass


def test_restart_path():
    with tempfile.TemporaryDirectory() as d:
        r = json.load(open(run(_small(budget=40, n_init=6, trust_region=True, tr_kwargs=dict(fail_tol=1), seeds=[1]), results_dir=d, verbose=False)[0]))
        assert len(r["y"]) == 40 and r["n_restarts"] >= 1 and "restart" in r["phase"]


def test_every_function_runs_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        for name, c, k in FUNCS:
            r = json.load(open(run(_small(problem=dict(name=name, cont=c, cat=k, levels=11), budget=12, n_init=8), results_dir=d, verbose=False)[0]))
            assert len(r["y"]) == 12 and np.isfinite(r["y"]).all() and r["problem"]["function"] == name
            assert (np.array(r["best_so_far"]) >= r["f_opt"] - 1e-9).all()


def test_srs_end_to_end_logs_few_calls():
    with tempfile.TemporaryDirectory() as d:
        r = json.load(open(run(_small(optimizer="SRS", budget=16), results_dir=d, verbose=False)[0]))
        assert all(st["surrogate_calls"] <= 4 and st["acq_evals"] <= 150 for st in r["steps"])


def _cli(*args, cwd=None):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, cwd=cwd)


def test_run_cli_grid_flags_filters_parallel_resume():
    script = ROOT / "scripts" / "run.py"
    grid = {"shared": dict(n_init=6, budget=10, acq_evals=60, seeds="5-7", surrogate_kwargs=dict(n_steps=5, n_restarts=1)),
            "problems": [dict(name="Ackley", cont=3, cat=5, levels=7), dict(name="Branin", cont=1, cat=1, levels=7)],
            "methods": [dict(surrogate="GP-Trans", optimizer="HC"), dict(algorithm="CoCaBO"), dict(surrogate="GP-Over", optimizer="HC")]}
    with tempfile.TemporaryDirectory() as d:
        g = Path(d) / "grid.json"; g.write_text(json.dumps(grid)); res = str(Path(d) / "res")
        sh = lambda *a: _cli(script, g, "--results-dir", res, *a)
        r = sh("--dry-run"); assert r.returncode == 0 and "18 tasks left of 18" in r.stdout and "(6 experiments)" in r.stdout
        r = sh("--max-seeds", "2", "--problems", "Branin", "--methods", "GP-Trans", "GP-Over", "--jobs", "2")
        assert r.returncode == 0, r.stdout + r.stderr
        files = sorted(Path(res).glob("*/*/seed_*.json")); assert len(files) == 4 and all("Branin" in str(f) for f in files)
        assert {f.name for f in files} == {"seed_5.json", "seed_6.json"}
        assert "0 tasks left of 4" in sh("--max-seeds", "2", "--problems", "Branin", "--methods", "GP-Trans", "GP-Over").stdout
        assert "14 tasks left of 18" in sh("--dry-run").stdout
        assert "+TR" in sh("--dry-run", "--tr").stdout                                           # --tr enables the trust region
        assert "18 tasks left of 18" in sh("--dry-run", "--seeds", "1-3").stdout
        bad = dict(grid); bad["problems"] = [dict(name="Branin", cont=3, cat=5, levels=7)]
        g.write_text(json.dumps(bad)); r = sh("--dry-run"); assert r.returncode != 0 and "error in config" in (r.stderr + r.stdout)
        single = Path(d) / "single.json"
        single.write_text(json.dumps({"surrogate": "GP-Over", "optimizer": "SA", "problem": dict(name="Levy", cont=3, cat=5, levels=7),
                                      "seeds": "1-2", "n_init": 6, "budget": 10, "acq_evals": 60,
                                      "surrogate_kwargs": dict(n_steps=5, n_restarts=1)}))
        r = _cli(script, single, "--results-dir", res, "--seeds", "3-4", "--tr", "--print-every", "0")           # flags override the file
        assert r.returncode == 0, r.stdout + r.stderr
        assert (Path(res) / "Levy_cont3_cat5_levels7" / "GP-Over-n_restarts1_n_steps5__EI__SA__tr" / "seed_3.json").exists()


def _load_compare():
    spec = importlib.util.spec_from_file_location("compare_mod", ROOT / "scripts" / "compare.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_holm_and_wilcoxon_helpers():
    cm = _load_compare()
    assert np.allclose(cm.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]) and np.allclose(cm.holm([0.5]), [0.5])
    assert cm.wilcoxon_p([0, 0, 0]) == 1.0 and cm.wilcoxon_p([1, 2, 3, 4, 5, 6, 7, 8]) < 0.01
    assert cm.tfmt(90) == "90 s" and cm.tfmt(600) == "10.0 min" and cm.tfmt(9000) == "2.5 h"


def test_compare_report_figures_filters_and_across_problems():
    script = ROOT / "scripts" / "compare.py"
    with tempfile.TemporaryDirectory() as d:
        common = dict(n_init=8, budget=20, acq_evals=100, seeds="1-5", surrogate_kwargs=dict(n_steps=5, n_restarts=1))
        for prob in ("Levy", "Ackley"):
            for kw in (dict(surrogate="GP-Over", optimizer="HC"), dict(surrogate="GP-Over", optimizer="HC", trust_region=True, tr_kwargs=dict(fail_tol=2)),
                       dict(algorithm="Random")):
                run(_small(**{**common, **kw}, problem=dict(name=prob, cont=3, cat=5, levels=11)), results_dir=Path(d) / "results", verbose=False)
        res = Path(d) / "results"
        r = _cli(script, res, "--checkpoints", "10", "--baseline", "Random", "--ci", "--n-boot", "200", "--tr-report", "--thresholds", "30", "20")
        out = r.stdout; assert r.returncode == 0, out + r.stderr
        for needle in ("problem      Levy", "scale        10 (default)", "== overview", "== regret at checkpoints", "Friedman over 3 methods",
                       "Holm p", "95% CI of mean diff", "trust region activity", "(TR off)", "share of runs", "== across 2 problems"):
            assert needle in out, needle
        assert (Path(d) / "figures" / "Levy_cont3_cat5_levels11.png").exists() and (Path(d) / "figures" / "Levy_cont3_cat5_levels11.txt").exists()
        assert (Path(d) / "figures" / "across_problems.txt").exists() and not (res / "Levy_cont3_cat5_levels11.png").exists()
        out2 = _cli(script, res / "Levy_cont3_cat5_levels11", "--exclude", "fail_tol").stdout
        assert "fail_tol" not in out2 and "trust region activity" not in out2 and "share of runs" not in out2          # hidden by default
        assert "Friedman" not in _cli(script, res / "Levy_cont3_cat5_levels11", "--methods", "Random", "GP-Over+HC+EI", "--exclude", "TR").stdout   # only 2 methods
        assert "tests on AUC, secondary metric" in out and "Q1" in out and "initial regret" in out and "seeds differ" not in out
        row = next(l for l in out.split("== overview: AUC")[1].splitlines() if l.startswith("Random")).split()
        R = [np.array(json.load(open(f))["best_so_far"]) for f in sorted((res / "Ackley_cont3_cat5_levels11" / "Random").glob("seed_*.json"))]
        auc = np.array([r.mean() for r in R]); q = np.percentile(auc, [50, 25, 75])
        assert np.allclose([float(v) for v in row[2:]], [auc.mean(), auc.std(ddof=1) / 5 ** .5, auc.std(ddof=1), *q], rtol=1e-3), row
        for s in (4, 5):
            (res / "Levy_cont3_cat5_levels11" / "Random" / f"seed_{s}.json").unlink()
        o1, o2 = (_cli(script, res / "Levy_cont3_cat5_levels11", *x).stdout for x in ((), ("--shared-seeds", "--markers")))
        assert "seeds differ" in o1 and "varies" in o1 and "seeds differ" not in o2 and "seeds per method: 3" in o2
        assert _cli(script, res, "--methods", "nonexistent").returncode != 0 and _cli(script, res, "--baseline", "nonexistent").returncode != 0


def _write_many(path):
    from mixbo.runner import _atomic_write_json
    for _ in range(300):
        _atomic_write_json(Path(path), dict(a=list(range(200))))


def test_parallel_writers_do_not_collide():
    import multiprocessing as mp
    with tempfile.TemporaryDirectory() as d:
        ps = [mp.get_context("spawn").Process(target=_write_many, args=(d + "/config.json",)) for _ in range(4)]
        [p.start() for p in ps]; [p.join() for p in ps]
        assert all(p.exitcode == 0 for p in ps) and [f.name for f in Path(d).iterdir()] == ["config.json"]


def test_func2c_func3c_values_optimum_and_names():
    from itertools import product
    # reference values of the authors' code (CoCaBO_code/testFunctions/syntheticFunctions.py), x = (0.3, -0.7), noise removed
    U = np.array([0.6, -1.4]); a, b = U
    ros = (100 * (b - a ** 2) ** 2 + (a - 1) ** 2) / 300
    cam = ((4 - 2.1 * a ** 2 + a ** 4 / 3) * a ** 2 + a * b + (-4 + 4 * b ** 2) * b ** 2) / 10
    bea = ((1.5 - a + a * b) ** 2 + (2.25 - a + a * b ** 2) ** 2 + (2.625 - a + a * b ** 3) ** 2) / 50
    h1, h2, h3 = [ros, cam, bea], [ros, cam, bea, bea, bea], [5 * cam, 2 * ros, 2 * bea, 3 * bea]
    p2, p3 = (build("problem", n, perm="none") for n in ("Func2C", "Func3C"))
    for i, j in product(range(3), range(5)):
        assert abs(p2([[0.65, 0.15, i, j]])[0] - h1[i] - h2[j]) < 1e-12
        for k in range(4):
            assert abs(p3([[0.65, 0.15, i, j, k]])[0] - h1[i] - h2[j] - h3[k]) < 1e-12
    assert abs(p2.f_opt + 2 * 0.10316285) < 1e-7 and abs(p3.f_opt + 7 * 0.10316285) < 1e-7       # all terms = camel
    rng = np.random.default_rng(0)
    for name in ("Func2C", "Func3C"):
        for perm in ("none", "fixed", "seed"):
            p = build("problem", name, perm=perm, rng=rng)
            assert abs(p(p.optimum_x())[0] - p.f_opt) < 1e-12 and (p(p.space.sample(20000, rng)) >= p.f_opt - 1e-12).all()
    c = _small(problem=dict(name="Func3C")); c.resolve()
    assert c.problem_tag() == "Func3C" and c.problem_title() == "Func-3C (5D: 2 cont. + 3 cat.)" and c.problem_title("short") == "Func-3C (c2k3)"
    try:
        validate(_small(problem=dict(name="Func2C", cont=3, cat=5, levels=11))); assert False
    except ConfigError as e:
        assert "fixed variables" in str(e)
    with tempfile.TemporaryDirectory() as d:
        ms = [dict(surrogate=s, optimizer=o) for s in ("GP-Over", "GP-Trans", "GP-Dict") for o in ("HC", "HC-seq", "GA", "SA", "SRS")]
        for kw in ms + [dict(trust_region=True), dict(algorithm="CoCaBO"), dict(algorithm="Random")]:
            r = json.load(open(run(_small(problem=dict(name="Func3C"), **kw), results_dir=d, verbose=False)[0]))
            H = np.array(r["X"])[:, 2:]
            assert (H >= 0).all() and (H < [3, 5, 4]).all() and np.min(r["y"]) >= r["f_opt"] - 1e-12
        out = _cli(ROOT / "scripts" / "run.py", "--problem", "Func2C", "--surrogate", "GP-Over", "--budget", "24", "--acq-evals", "60",
                   "--seeds", "1-2", "--results-dir", d + "/results").stdout
        assert "Func-2C (c2k2)" in out, out
        rep = _cli(ROOT / "scripts" / "compare.py", d + "/results/Func2C").stdout
        assert "levels [3, 5]" in rep, rep


def test_titles_legend_styles_and_progress():
    cm = _load_compare()
    c = _small(surrogate="GP-Trans", optimizer="HC", problem=dict(name="Ackley", cont=3, cat=5, levels=11)); c.resolve()
    assert c.problem_title() == "Ackley (8D: 3 cont. + 5 cat.)" and c.problem_title("short") == "Ackley (c3k5)"
    c2 = _small(problem=dict(name="Levy", cont=0, cat=5, levels=11, scale=5.0)); c2.resolve()
    assert c2.problem_title() == "Levy (5D: 5 cat., scale 5)"
    methods = [dict(surrogate="GP-Trans"), dict(surrogate="GP-Over"), dict(surrogate="GP-Over", optimizer="SA"),
               dict(surrogate="GP-Over", trust_region=True), dict(algorithm="CoCaBO"), dict(algorithm="Random")]
    fast = dict(n_init=6, budget=10, acq_evals=60)
    with tempfile.TemporaryDirectory() as d:
        for kw in methods:
            sk = {} if kw.get("algorithm") == "Random" else dict(surrogate_kwargs=dict(n_steps=5, n_restarts=1))
            run(_small(**{**fast, "seeds": "1", **sk, **kw}), results_dir=d, verbose=False)
        prob = next(p for p in Path(d).iterdir() if p.is_dir())
        dirs = sorted(p for p in prob.iterdir())
        sty = cm.assign_styles(prob, dirs)
        assert len(set(sty.values())) == len(methods)                                   # all distinguishable
        assert all(cm.assign_styles(prob, [q])[q.name] == sty[q.name] for q in dirs)    # filters keep the colours
        assert sty["Random"] == ("#555555", "X", "-")
        load = lambda f: [cm.load_method(q) for q in dirs if f(q.name)]
        names, title = cm.legend_names(load(lambda n: "SA" not in n and "__tr" not in n))
        assert any(n.startswith("GP-Trans") and "+HC" not in n for n in names) and title.startswith("HC + EI  (except")
        names, title = cm.legend_names(load(lambda n: True))                            # ablation -> full names
        assert title is None and any("+SA+EI" in n for n in names)
        assert json.load(open(next(dirs[0].glob("seed_*.json"))))["device"] == "cpu"
        cfgp = Path(d) / "one.json"; cfgp.write_text(json.dumps({"surrogate": "GP-Over", **fast, "seeds": "3", "surrogate_kwargs": dict(n_steps=5, n_restarts=1)}))
        out = _cli(ROOT / "scripts" / "run.py", cfgp, "--results-dir", d + "/x", "--print-every", "2").stdout
        assert "[1/1] seed 3 | Ackley (c3k5) | GP-Over" in out and "| cpu" in out and "    3      8/10" in out and "seed 3 done" in out, out


def test_ctrl_c_stops_parallel_runs_and_filter_comes_before_validation():
    import os
    import signal
    import time
    if os.name != "posix":
        print("  (skipped: posix only)"); return
    with tempfile.TemporaryDirectory() as d:
        cmd = [sys.executable, str(ROOT / "scripts" / "run.py"), str(ROOT / "examples" / "main.json"), "--problems", "Func2C", "--methods", "GP-Over",
               "--n-init", "5", "--budget", "15", "--jobs", "2", "--results-dir", d]
        done = lambda: len(list(Path(d).glob("*/*/seed_*.json")))
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            t0 = time.time()
            while done() < 1 and time.time() - t0 < 120:
                time.sleep(0.2)
            os.killpg(p.pid, signal.SIGINT)                                             # what the terminal does on Ctrl-C
            out, _ = p.communicate(timeout=20)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
        assert p.returncode == 130 and "interrupted" in out, out
        n = done(); time.sleep(3)
        assert 1 <= n == done() < 20
        r = _cli(ROOT / "scripts" / "run.py", ROOT / "examples" / "main.json", "--methods", "TabPFN", "--surrogate-kwargs",
                 '{"device": "cpu"}', "--dry-run", "--results-dir", d)                  # the GPs have no "device" option
        assert "TabPFN" in r.stdout and "error" not in r.stdout + r.stderr, r.stdout + r.stderr


def test_gp_standardises_y_with_all_points_by_default():
    sp = SearchSpace(3, [7] * 5); rng = np.random.default_rng(0)
    X = sp.sample(40, rng); y = np.r_[rng.normal(100, 1, 20), rng.normal(0, 1, 20)]
    for name in ("GP-Over", "GP-Trans", "GP-Dict"):
        mk = lambda **k: build("surrogate", name, sp, np.random.default_rng(1), n_steps=2, n_restarts=1, **k).fit(X, y, n_ref=20)
        a, b = mk(), mk(standardize="init")
        assert (a.ymean, a.ystd) == (y.mean(), y.std()) and (b.ymean, b.ystd) == (y[:20].mean(), y[:20].std())
        assert a.info() == {"standardize": "all"} and b.info() == {"standardize": "init"}
    try:
        build("surrogate", "GP-Over", sp, rng, standardize="first"); assert False
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as d:
        for kw in (dict(surrogate="GP-Over"), dict(algorithm="CoCaBO")):
            assert json.load(open(run(_small(**kw, seeds="1"), results_dir=d, verbose=False)[0]))["surrogate_info"]["standardize"] == "all"


def test_optimizer_settings_are_stored():
    hc = dict(max_evals=150, n_pool=100, n_starts=5, n_cont_perturb=10, perturb_frac=0.1, parallel=True, adaptive_sigma=True, n_halvings=4)
    with tempfile.TemporaryDirectory() as d:
        get = lambda **kw: json.load(open(run(_small(**kw, seeds="1"), results_dir=d, verbose=False)[0]))["optimizer_info"]
        assert get(surrogate="GP-Over") == hc and get(algorithm="Random") == {}
        assert get(surrogate="GP-Over", optimizer="HC-seq")["parallel"] is False
        assert get(surrogate="GP-Over", optimizer_kwargs=dict(n_starts=3)) == {**hc, "n_starts": 3}
        assert all(get(surrogate="GP-Over", optimizer=o)["max_evals"] == 150 and len(get(surrogate="GP-Over", optimizer=o)) > 1 for o in ("GA", "SA", "SRS"))
        assert get(algorithm="CoCaBO") == {**hc, "n_pool": 37}                          # 500, but at most max_evals // 4
    L = build_loop(ExperimentConfig(algorithm="CoCaBO"), 1)
    assert L.optimizer.info()["n_pool"] == 500 and L.optimizer.info()["max_evals"] == 2000


def test_gp_hyperparameters_are_stored_and_compare_warns_about_mixed_runs():
    spec = importlib.util.spec_from_file_location("cmp2", ROOT / "scripts" / "compare.py")
    cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)
    with tempfile.TemporaryDirectory() as d:
        for kw, keys in ((dict(surrogate="GP-Trans"), {"ls_x", "outputscale", "noise", "ell"}), (dict(surrogate="GP-Dict"), {"ls_x", "outputscale", "noise", "ls_d"}),
                         (dict(algorithm="CoCaBO"), {"ls_x", "outputscale", "noise"})):
            fs = run(_small(**kw, seeds="1-3"), results_dir=d, verbose=False)
            hp = json.load(open(fs[0]))["steps"][-1]["hp"]
            assert set(hp) == keys and len(hp["ls_x"]) == 3 and len(hp.get("ls_d", [0] * 3)) == 3
        prob = next(p for p in Path(d).iterdir() if p.is_dir())
        load = lambda: [cm.load_method(q) for q in sorted(prob.iterdir())]
        assert cm.consistency_warnings(load(), 14) == []
        r = json.load(open(fs[2])); r["best_so_far"] = r["best_so_far"][:10]; r["device"] = "mps"; r["env"]["torch"] = "0.0"
        fs[2].write_text(json.dumps(r))
        w = cm.consistency_warnings(load(), 10)
        assert len(w) == 3 and "cut to 10 of up to 14" in w[0] and "CoCaBO seed 3" in w[0] and "device" in w[1] and "torch" in w[2], w
        r.pop("env"); r.pop("torch_threads"); r["device"] = "cpu"; fs[2].write_text(json.dumps(r))         # files of older versions
        r["surrogate_info"] = {}; fs[2].write_text(json.dumps(r))                                          # GP files from before "standardize" existed
        w = cm.consistency_warnings(load(), 10); assert len(w) == 2 and "y standardisation" in w[1] and "init (seed 3)" in w[1], w
        fs[2].unlink()
        w = cm.consistency_warnings(load(), 14); assert len(w) == 1 and "seeds differ" in w[0] and "1-2 (CoCaBO" in w[0], w
    assert cm.seed_ranges([21, 22, 23, 30]) == "21-23,30"


if __name__ == "__main__":
    import time
    import traceback
    only = sys.argv[1:]
    ok = True
    for n, f in list(globals().items()):
        if n.startswith("test_") and (not only or any(k in n for k in only)):
            t0 = time.time()
            try:
                f(); print(f"PASS {n}  ({time.time() - t0:.0f}s)", flush=True)
            except Exception:
                ok = False; print("FAIL", n, flush=True); traceback.print_exc()
    sys.exit(0 if ok else 1)
