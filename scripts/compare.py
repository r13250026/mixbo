"""Compare finished runs.  All quantities are *regret* = best so far - f_opt (lower is better).

    python scripts/compare.py results/Levy_cont3_cat5_levels11                      # one problem, all its methods
    python scripts/compare.py results                                                # every problem + across-problem summary
    python scripts/compare.py results/Levy_cont3_cat5_levels11 --methods GP- --baseline "GP-Over+HC+EI"

Per problem: header, overview of the final regret and the AUC (mean/SE/SD/median/Q1/Q3; every method with ALL its seeds,
or only the common ones with --shared-seeds), regret at checkpoints (mean (median)), and tests on the final regret and,
as a secondary metric, the AUC, using the seeds shared by all methods (Friedman over methods with seeds as blocks;
Wilcoxon signed-rank of every method against the reference, Holm-corrected within each metric).
With several problems: across-problem summary (blocks = problems; median final regret per method; for the Wilcoxon test
divided by the problem's initial regret, so that problems with large values do not dominate).
Optional tables: --thresholds (share of runs below regret thresholds), --tr-report (trust-region activity), --ci (bootstrap CI).
Figures and the text report go to <project>/figures/ (next to the results folder).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mixbo.config import ExperimentConfig  # noqa: E402
from mixbo.problems import problem_defaults  # noqa: E402


# ----------------------------------------------------------------------------- helpers
class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, s=""):
        print(s)
        self.lines.append(s)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("\n".join(self.lines) + "\n")


def g4(v):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4g}"


def pfmt(p):
    return "-" if p is None or np.isnan(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def tfmt(t):
    return "-" if np.isnan(t) else (f"{t:.0f} s" if t < 120 else f"{t / 60:.1f} min" if t < 7200 else f"{t / 3600:.1f} h")


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj, prev = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        prev = max(prev, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, prev)
    return adj


def wilcoxon_p(d):
    d = np.asarray(d, float)
    if np.allclose(d, 0):
        return 1.0
    try:
        return float(stats.wilcoxon(d, zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def boot_ci(d, n_boot, rng):
    d = np.asarray(d, float)
    m = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def is_method_dir(p):
    return (p / "config.json").exists()


def discover(paths):
    """-> {problem_dir: [method_dirs]} from method folders, problem folders and/or the results root."""
    out = {}
    for p in map(Path, paths):
        if is_method_dir(p):
            out.setdefault(p.parent, []).append(p)
            continue
        subs = [d for d in sorted(p.iterdir()) if d.is_dir()]
        m = [d for d in subs if is_method_dir(d)]
        if m:
            out.setdefault(p, []).extend(m)
        else:
            for pr in subs:
                m = [d for d in sorted(pr.iterdir()) if d.is_dir() and is_method_dir(d)]
                if m:
                    out.setdefault(pr, []).extend(m)
    return {k: list(dict.fromkeys(v)) for k, v in out.items()}


def read_json(path):
    return json.loads(Path(path).read_text())


def is_gp(cfg):
    return cfg.get("algorithm") == "CoCaBO" or (cfg.get("algorithm", "ModularBO") == "ModularBO" and str(cfg.get("surrogate", "")).startswith("GP"))


def run_setup(r, gp=False):
    """What has to be the same for all seeds of a method; None = not recorded (older files)."""
    env, info = r.get("env", {}), r.get("surrogate_info", {})
    out = {"device": r.get("device"), "torch threads": r.get("torch_threads"), "TabPFN weights": info.get("weights"),
           "TabPFN precision": info.get("precision")}
    if gp:                                                           # files without this entry are from before it existed
        out["y standardisation"] = info.get("standardize", "init")
    out.update({k: env.get(k) for k in ("platform", "python", "numpy", "scipy", "torch")})
    if r.get("optimizer_info"):
        out["optimizer settings"] = json.dumps(r["optimizer_info"], sort_keys=True)
    if info.get("n_estimators"):                                     # only TabPFN depends on this package
        out["tabpfn"] = env.get("tabpfn")
    return {k: (", ".join(v) if isinstance(v, list) else v) for k, v in out.items()}


def seed_ranges(seeds):
    """[1, 2, 3, 7] -> '1-3,7'"""
    out = []
    for s in sorted(seeds):
        if out and s == out[-1][1] + 1:
            out[-1][1] = s
        else:
            out.append([s, s])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def consistency_warnings(M, H):
    """Different numbers of evaluations (any method); different device / threads / versions within one method; different
    numpy / scipy / torch / y standardisation of the GPs between methods; different seeds.  Devices and threads may differ between methods (TabPFN on a GPU)."""
    out, longest = [], max(len(r["regret"]) for m in M for r in m["runs"].values())
    if H < longest:
        short = [f"{m['name']} seed {seed_ranges([s for s, r in m['runs'].items() if len(r['regret']) < longest])}"
                 for m in M if any(len(r["regret"]) < longest for r in m["runs"].values())]
        out.append(f"runs have different lengths: everything is cut to {H} of up to {longest} evaluations (shorter: {'; '.join(short)})")

    def groups(items):
        g = {}
        for who, v in items:
            if v is not None:
                g.setdefault(v, []).append(who)
        return g
    for m in M:
        for k in dict.fromkeys(k for r in m["runs"].values() for k in r["setup"]):
            g = groups((s, r["setup"].get(k)) for s, r in m["runs"].items())
            if len(g) > 1:
                out.append(f"{m['name']}: {k} differs between seeds: " + "; ".join(f"{v} (seed {seed_ranges(w)})" for v, w in g.items()))
    for k in ("numpy", "scipy", "torch", "y standardisation"):
        per = [(m["name"], {r["setup"].get(k) for r in m["runs"].values()} - {None}) for m in M]
        g = groups((n, next(iter(v))) for n, v in per if len(v) == 1)
        if len(g) > 1:
            out.append(f"{k} differs between methods: " + "; ".join(f"{v} ({', '.join(w)})" for v, w in g.items()))
    g = groups((m["name"], seed_ranges(m["runs"])) for m in M)
    if len(g) > 1:
        out.append("seeds differ between methods (--shared-seeds uses only the common ones everywhere): "
                   + "; ".join(f"{v} ({', '.join(w)})" for v, w in g.items()))
    return out


def load_method(d):
    meta = read_json(d / "config.json")
    cfg = meta.get("config", {})
    runs = {}
    for f in sorted(d.glob("seed_*.json")):
        r = read_json(f)
        st = r.get("steps", [])
        runs[int(r.get("seed", f.stem.split("_")[1]))] = dict(
            regret=np.asarray(r["best_so_far"], float) - float(r.get("f_opt", 0.0)),
            time=float(r.get("total_time", np.nan)),
            L_h=np.array([s["tr"]["L_h"] for s in st if "tr" in s], float),
            L_x=np.array([s["tr"]["L_x"] for s in st if "tr" in s], float),
            restarts=int(r.get("n_restarts", 0)), setup=run_setup(r, is_gp(cfg)))
    return dict(name=meta.get("display_name", d.name), dir=d, runs=runs, cfg=cfg,
                tr=bool(cfg.get("trust_region", False)), n_cat=int(cfg.get("problem", {}).get("cat", 0)))


def pick(names, key):
    if key is None:
        return 0
    exact = [i for i, n in enumerate(names) if n == key]
    part = [i for i, n in enumerate(names) if key.lower() in n.lower()]
    hit = exact or part
    if len(hit) != 1:
        sys.exit(f"error: --baseline '{key}' matches {len(hit)} methods; available: {names}")
    return hit[0]


def fig_stem(prob_dir, dirs):
    all_dirs = {d for d in prob_dir.iterdir() if d.is_dir() and is_method_dir(d)}
    if set(dirs) == all_dirs:
        return prob_dir.name
    tags = "+".join(d.name for d in dirs)
    stem = f"{prob_dir.name}__{tags}"
    return stem if len(stem) <= 110 else f"{prob_dir.name}__{len(dirs)}methods-{hashlib.md5(tags.encode()).hexdigest()[:8]}"


def header(rep, M, H, prob_dir):
    pr = M[0]["cfg"].get("problem", {})
    name = pr.get("name", prob_dir.name)
    try:
        dflt = problem_defaults(name)
    except KeyError:
        dflt = {}
    mark = lambda k, v: f"{format(v, 'g') if isinstance(v, float) else v}" + (" (default)" if dflt.get(k, "none" if k == "transform" else None) == v else "")
    rep(f"problem      {name}")
    rep(f"variables    cont {pr.get('cont', '?')} | cat {pr.get('cat', '?')} | levels {pr.get('levels', '?')}")
    if "scale" in pr:
        rep(f"scale        {mark('scale', pr['scale'])}")
    if "transform" in pr:
        rep(f"transform    {mark('transform', pr['transform'])}")
    for k in ("perm", "layout"):
        if k in pr:
            rep(f"{k:12s} {pr[k]}")
    ns = sorted({len(m["runs"]) for m in M})
    rep(f"evaluations  {H}   |   methods {len(M)}   |   seeds per method: {ns[0] if len(ns) == 1 else 'varies (see n)'}")
    rep("metric       regret = best so far - f_opt  (lower is better)")
    std = sorted({r["setup"]["y standardisation"] for m in M for r in m["runs"].values() if r["setup"].get("y standardisation")})
    if std:
        rep(f"GP targets   standardised with {' and '.join({'all': 'all observed points', 'init': 'the initial points only'}[s] for s in std)}")


# ----------------------------------------------------------------------------- one problem
# Okabe-Ito colours (colour-blind safe): every method keeps its colour whatever is filtered out
STYLE = {"TabPFN": ("#D55E00", "o"), "GP-Trans": ("#0072B2", "s"), "GP-Dict": ("#009E73", "^"),
         "GP-Over": ("#E69F00", "D"), "CoCaBO": ("#CC79A7", "v"), "Random": ("#555555", "X")}     # Random also gets a thinner line
SPARE = [("#56B4E9", "P")]


def load_cfg(d):
    return ExperimentConfig(**read_json(d / "config.json")["config"])


def assign_styles(prob_dir, dirs):
    """{method folder name: (colour, marker, linestyle)}.  Based on all methods of the problem, so that filters do not
    change colours.  Variants of a surrogate (ablations) take spare colours, then unused ones, then dashed lines."""
    names = {d.name for d in prob_dir.iterdir() if d.is_dir() and is_method_dir(d)} | {d.name for d in dirs}
    out, rest = {}, []
    for n in sorted(names, key=lambda n: (len(n), n)):
        key = next((k for k in STYLE if n.startswith(k)), None)
        if key and STYLE[key] not in [v[:2] for v in out.values()]:
            out[n] = (*STYLE[key], "-")
        else:
            rest.append(n)
    used = [v[:2] for v in out.values()]
    every = list(STYLE.values()) + SPARE
    free = SPARE + [s for s in STYLE.values() if s not in used]
    pool = [(*s, "-") for s in free] + [(*s, ls) for ls in ("--", ":", "-.") for s in every]
    out.update({n: pool[i % len(pool)] for i, n in enumerate(rest)})
    return out


def legend_names(M):
    """-> (names, legend title).  'GP-Trans' instead of 'GP-Trans+HC+EI' if all surrogates share the same search."""
    cfgs = [load_cfg(m["dir"]) for m in M]
    custom = any(m["name"] != c.display_name() for m, c in zip(M, cfgs))
    search = {c.search_name() for c in cfgs if c.algorithm == "ModularBO"}
    short = [c.short_name() for c in cfgs]
    if custom or len(search) != 1 or len(set(short)) < len(short):
        return [m["name"] for m in M], None
    others = [c.short_name() for c in cfgs if c.algorithm != "ModularBO"]
    return short, search.pop().replace("+", " + ") + (f"  (except {', '.join(others)})" if others else "")


def report_tests(rep, F, names, a, what, w):
    """F: one row per shared seed, one column per method."""
    n, k = len(F), len(names)
    rep(f"\n== tests on {what} (seeds shared by all methods: n = {n}; blocks = seeds) ==")
    if n < 2:
        rep("   fewer than 2 shared seeds: no tests")
        return
    ranks = stats.rankdata(F, axis=1).mean(0)
    if k >= 3:
        try:
            chi, p = stats.friedmanchisquare(*[F[:, j] for j in range(k)])
            rep(f"Friedman over {k} methods: chi2 = {chi:.2f}, p = {pfmt(p)}")
        except ValueError:
            rep("Friedman: not computable (identical values)")
    bi = pick(names, a.baseline)
    rep(f"reference: {names[bi]}   (diff = method - reference; negative = method is better; wins = seeds where it is better)")
    if n < 6:
        rep("   note: with n < 6 the Wilcoxon test cannot reach p < 0.05")
    others = [j for j in range(k) if j != bi]
    ps = [wilcoxon_p(F[:, j] - F[:, bi]) for j in others]
    adj = holm(ps) if ps else []
    rng = np.random.default_rng(a.boot_seed)
    rep(f"{'method'.ljust(w)}{'avg rank':>10s}{'median diff':>13s}{'wins':>8s}{'Wilcoxon p':>12s}{'Holm p':>9s}" + ("   95% CI of mean diff" if a.ci else ""))
    rep(f"{names[bi].ljust(w)}{ranks[bi]:10.2f}{'(reference)':>13s}")
    for j, p, ap in zip(others, ps, adj):
        d = F[:, j] - F[:, bi]
        line = f"{names[j].ljust(w)}{ranks[j]:10.2f}{g4(np.median(d)):>13s}{f'{int((d < 0).sum())}/{n}':>8s}{pfmt(p):>12s}{pfmt(ap):>9s}"
        if a.ci:
            lo, hi = boot_ci(d, a.n_boot, rng)
            line += f"   [{g4(lo)}, {g4(hi)}]"
        rep(line)


def report_problem(prob_dir, dirs, a, fig_dir):
    rep = Report()
    M = [load_method(d) for d in dirs]
    M = [m for m in M if m["runs"]]
    if not M:
        return None
    if a.shared_seeds:
        shared = set.intersection(*[set(m["runs"]) for m in M])
        if not shared:
            print(f"{prob_dir.name}: no seed is shared by all methods, skipped")
            return None
        for m in M:
            m["runs"] = {s: r for s, r in m["runs"].items() if s in shared}
    n_init = min(int(m["cfg"].get("n_init", 20)) for m in M)
    H = min(len(r["regret"]) for m in M for r in m["runs"].values())
    for m in M:
        seeds = sorted(m["runs"])
        m["seeds"] = seeds
        m["R"] = np.array([m["runs"][s]["regret"][:H] for s in seeds])
        m["final"], m["auc"] = m["R"][:, -1], m["R"].mean(1)
        m["time"] = np.array([m["runs"][s]["time"] for s in seeds])
    names = [m["name"] for m in M]
    header(rep, M, H, prob_dir)
    warn = consistency_warnings(M, H)
    if warn:
        rep("\n!! WARNING: the runs were not made under the same conditions")
        for t in warn:
            rep(f"   - {t}")

    def ms(x):
        sd = np.std(x, ddof=1) if len(x) > 1 else np.nan
        return [np.mean(x), sd / np.sqrt(len(x)), sd, *np.percentile(x, [50, 25, 75])]
    w = max(len(n) for n in names) + 2
    used = "only the seeds shared by all methods" if a.shared_seeds else "every method uses all of its seeds"
    for key, title in (("final", "overview: final regret"), ("auc", "overview: AUC = mean regret over all evaluations (secondary)")):
        rep(f"\n== {title}; IQR = Q1 to Q3; {used} ==")
        rep(f"{'method'.ljust(w)}{'n':>4s}" + "".join(f"{c:>11s}" for c in ("mean", "SE", "SD", "median", "Q1", "Q3")) + (f"{'time/run':>11s}" if key == "final" else ""))
        for m in M:
            rep(f"{m['name'].ljust(w)}{len(m['seeds']):4d}" + "".join(f"{g4(float(v)):>11s}" for v in ms(m[key]))
                + (f"{tfmt(np.nanmean(m['time'])):>11s}" if key == "final" else ""))

    cps = [c for c in a.checkpoints if c < H] + [H]
    rep("\n== regret at checkpoints: mean (median) ==")
    rep(f"{'method'.ljust(w)}" + "".join(f"{('@' + str(c) + ('' if c < H else ' final')):>26s}" for c in cps))
    for m in M:
        rep(f"{m['name'].ljust(w)}" + "".join(f"{g4(m['R'][:, c - 1].mean()) + ' (' + g4(np.median(m['R'][:, c - 1])) + ')':>26s}" for c in cps))

    # ---- tests, common seeds only
    common = sorted(set.intersection(*[set(m["seeds"]) for m in M]))
    stat = dict(medians={m["name"]: float(np.median(m["final"])) for m in M})
    report_tests(rep, np.array([[m["runs"][s]["regret"][H - 1] for m in M] for s in common]), names, a, "final regret", w)
    report_tests(rep, np.array([[m["runs"][s]["regret"][:H].mean() for m in M] for s in common]), names, a, "AUC, secondary metric", w)

    if a.thresholds:
        rep("\n== share of runs with final regret below a threshold ==")
        rep(f"{'method'.ljust(w)}" + "".join(f"{'< ' + format(t, 'g'):>16s}" for t in a.thresholds))
        for m in M:
            fin = m["final"]
            cells = [f"{int((fin < t).sum())}/{len(fin)} ({100 * (fin < t).mean():.0f}%)" for t in a.thresholds]
            rep(f"{m['name'].ljust(w)}" + "".join(f"{c:>16s}" for c in cells))
    if a.tr_report:
        rep("\n== trust region activity (BO steps; averaged over seeds) ==")
        rep(f"{'method'.ljust(w)}{'L_h<n_cat':>11s}{'L_x<1':>9s}{'either':>9s}{'mean L_h':>10s}{'mean L_x':>10s}{'restarts/run':>14s}")
        for m in M:
            if not m["tr"]:
                rep(f"{m['name'].ljust(w)}{'(TR off)':>11s}")
                continue
            rs = list(m["runs"].values())
            fh = np.mean([np.mean(r["L_h"] < m["n_cat"]) for r in rs]); fx = np.mean([np.mean(r["L_x"] < 1.0) for r in rs])
            fe = np.mean([np.mean((r["L_h"] < m["n_cat"]) | (r["L_x"] < 1.0)) for r in rs])
            rep(f"{m['name'].ljust(w)}{100 * fh:10.0f}%{100 * fx:8.0f}%{100 * fe:8.0f}%{np.mean([r['L_h'].mean() for r in rs]):10.2f}"
                f"{np.mean([r['L_x'].mean() for r in rs]):10.2f}{np.mean([r['restarts'] for r in rs]):9.1f}")

    # ---- regret plot (mean +- SE, log axis)
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    x = np.arange(1, H + 1)
    styles = assign_styles(prob_dir, dirs)
    labels, legend_title = legend_names(M)
    for i, m in enumerate(M):
        mean = np.maximum(m["R"].mean(0), 1e-12)
        se = m["R"].std(0, ddof=1) / np.sqrt(len(m["R"])) if len(m["R"]) > 1 else np.zeros(H)
        col, mk, ls = styles[m["dir"].name]
        gap = max(1, H // 10)
        marks = dict(marker=mk, ms=5, markevery=(i * gap // max(1, len(M)), gap)) if a.markers else {}
        ax.plot(x, mean, color=col, lw=1.0 if m["cfg"].get("algorithm") == "Random" else 1.8, ls=ls, **marks,
                label=f"{labels[i]} (n={len(m['seeds'])})")
        ax.fill_between(x, np.maximum(mean - se, 1e-3 * mean), mean + se, color=col, alpha=0.18, lw=0)
    if n_init < H:
        ax.axvline(n_init, color="#BBBBBB", lw=1.0, ls="--", zorder=0)       # end of the initial design
    ax.set_yscale("log")
    ax.set_xlabel("evaluations (incl. initial design)")
    ax.set_ylabel("regret  (best so far − f*)")
    ax.set_title(load_cfg(M[0]["dir"]).problem_title(a.title), fontsize=11)
    ax.grid(alpha=0.3, which="both")
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_formatter(plain)
    lo, hi = ax.get_ylim()
    ax.yaxis.set_minor_formatter(plain if hi / lo < 10 else NullFormatter())
    ax.legend(fontsize=8, title=legend_title, title_fontsize=8)
    fig.tight_layout()
    stem = fig_stem(prob_dir, dirs)
    png = Path(a.out) if (a.out and not a.multi) else fig_dir / f"{stem}.png"
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=a.dpi)
    plt.close(fig)
    rep.save(fig_dir / f"{stem}.txt")
    rep(f"\nsaved {png}  (+ {stem}.txt)")
    stat["names"] = names
    first = {s: float(r["regret"][min(n_init, H) - 1]) for m in M for s, r in m["runs"].items()}        # same design -> same value for all methods
    stat["initial"] = float(np.median(list(first.values())))
    return stat


# ----------------------------------------------------------------------------- across problems
def report_across(results, a, fig_dir):
    rep = Report()
    common = [n for n in results[0][1]["names"] if all(n in r[1]["medians"] for r in results)]
    P = len(results)
    rep(f"== across {P} problems (blocks = problems; value = median final regret over seeds; methods present in every problem: {len(common)}) ==")
    if len(common) < 2:
        rep("   fewer than 2 methods are present in every problem")
        rep.save(fig_dir / "across_problems.txt")
        return
    w = max(len(n) for n in common) + 2
    V = np.array([[r[1]["medians"][n] for n in common] for r in results])
    cw = min(max(len(n) for n in common), 22) + 2
    rep(f"{'problem'.ljust(46)}" + "".join(f"{n[:cw - 2]:>{cw}s}" for n in common))
    for (name, _), row in zip(results, V):
        rep(f"{name[:44].ljust(46)}" + "".join(f"{g4(v):>{cw}s}" for v in row))
    ranks = stats.rankdata(V, axis=1)
    rep(f"{'average rank'.ljust(46)}" + "".join(f"{v:{cw}.2f}" for v in ranks.mean(0)))
    if len(common) >= 3 and P >= 2:
        try:
            chi, p = stats.friedmanchisquare(*[V[:, j] for j in range(len(common))])
            rep(f"\nFriedman over {len(common)} methods across {P} problems: chi2 = {chi:.2f}, p = {pfmt(p)}")
        except ValueError:
            pass
    if P < 10:
        rep(f"   note: {P} problems give little power (roughly 10 or more are needed for the across-problem tests to be informative)")
    bi = pick(common, a.baseline)
    scale = np.array([r[1]["initial"] for r in results])
    N = V / np.where(scale > 0, scale, 1.0)[:, None]                  # the Wilcoxon test compares sizes of differences across problems
    ps = [wilcoxon_p(N[:, j] - N[:, bi]) for j in range(len(common)) if j != bi]
    adj = holm(ps) if ps else []
    rep(f"reference: {common[bi]}   (differences in units of the problem's initial regret = median over seeds after the initial design)")
    rep(f"{'method'.ljust(w)}{'median diff':>13s}{'wins':>8s}{'Wilcoxon p':>12s}{'Holm p':>9s}")
    k = 0
    for j, n in enumerate(common):
        if j == bi:
            continue
        d = N[:, j] - N[:, bi]
        rep(f"{n.ljust(w)}{g4(np.median(d)):>13s}{f'{int((d < 0).sum())}/{P}':>8s}{pfmt(ps[k]):>12s}{pfmt(adj[k]):>9s}")
        k += 1
    rep.save(fig_dir / "across_problems.txt")
    rep(f"\nsaved {fig_dir / 'across_problems.txt'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="results root, problem folder(s) or method folder(s)")
    ap.add_argument("--methods", nargs="+", help="keep methods whose label / folder contains one of these (case-insensitive)")
    ap.add_argument("--exclude", nargs="+", help="drop methods whose label / folder contains one of these")
    ap.add_argument("--baseline", help="reference method for the tests (default: the first method)")
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[50, 100, 150, 200])
    ap.add_argument("--thresholds", type=float, nargs="+", help="also print the share of runs with final regret below these values")
    ap.add_argument("--shared-seeds", action="store_true", help="use only the seeds that all methods have, in tables, tests and figures")
    ap.add_argument("--markers", action="store_true", help="draw markers on the curves")
    ap.add_argument("--tr-report", action="store_true", help="also print trust-region activity")
    ap.add_argument("--ci", action="store_true", help="add a bootstrap 95%% CI of the mean difference to the tests")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--figures-dir", help="default: <project>/figures (next to the results folder)")
    ap.add_argument("--out", help="figure path (single problem only)")
    ap.add_argument("--title", choices=["long", "short"], default="long",
                    help="figure title: long = 'Ackley (8D: 3 cont. + 5 cat.)', short = 'Ackley (c3k5)'")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()

    found = discover(a.paths)
    if not found:
        sys.exit("error: no method folders (with config.json) found")

    def keep(d):
        label = (read_json(d / "config.json").get("display_name", "") + " " + d.name).lower()
        return (not a.methods or any(k.lower() in label for k in a.methods)) and \
               not (a.exclude and any(k.lower() in label for k in a.exclude))
    found = {p: [d for d in ds if keep(d)] for p, ds in found.items()}
    found = {p: ds for p, ds in found.items() if ds}
    if not found:
        sys.exit("error: --methods / --exclude left no method")
    a.multi = len(found) > 1
    results = []
    for prob_dir, dirs in sorted(found.items()):
        fig_dir = Path(a.figures_dir) if a.figures_dir else prob_dir.parent.parent / "figures"
        st = report_problem(prob_dir, dirs, a, fig_dir)
        if st:
            results.append((prob_dir.name, st))
        print()
    if len(results) > 1:
        report_across(results, a, fig_dir)


if __name__ == "__main__":
    main()
