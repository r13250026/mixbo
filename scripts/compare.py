"""Compare finished runs of ONE problem (all quantities are *regret* = best_so_far - f_opt, lower is better).

    python scripts/compare.py results/Ackley_cont3_cat5_levels11_scale32.768
    python scripts/compare.py "results/<problem>/GP(O)__EI__GA__tr1" "results/<problem>/Casmo__tr1" --baseline Casmo

Prints: overview, checkpoint tables (mean / SE / SD / median), AUC (= mean regret over all evaluations),
share of runs whose final regret is below thresholds, how active the trust region was, and paired differences vs a baseline method
(mean difference with bootstrap 95% CI over seeds, median difference, #seeds where the method wins).
The regret plot (mean +- SE, log axis) is saved in the results folder, named after the problem folder.
By default every method is restricted to the seeds that ALL methods have finished (paired design).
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


# ----------------------------------------------------------------------------- loading
def method_dirs(paths):
    out = []
    for p in map(Path, paths):
        if (p / "config.json").exists():
            out.append(p)
        else:
            out += sorted(d for d in p.iterdir() if d.is_dir() and (d / "config.json").exists())
    return list(dict.fromkeys(out))


def load_method(d):
    meta = json.load(open(d / "config.json"))
    c = meta.get("config", {})
    name = meta.get("display_name", d.name)
    info = dict(tr=bool(c.get("trust_region", False)), n_cat=int(c.get("problem", {}).get("cat", 0)),
                L_x_max=float(c.get("tr_kwargs", {}).get("L_x_max", 1.6)))
    runs = {}
    for f in sorted(d.glob("seed_*.json")):
        r = json.load(open(f))
        st = r.get("steps", [])
        runs[int(r.get("seed", f.stem.split("_")[1]))] = dict(
            regret=np.asarray(r["best_so_far"], float) - float(r.get("f_opt", 0.0)),
            time=float(r.get("total_time", np.nan)),
            L_h=np.array([s["tr"]["L_h"] for s in st if "tr" in s], float),
            L_x=np.array([s["tr"]["L_x"] for s in st if "tr" in s], float),
            restarts=int(r.get("n_restarts", 0)))
    return dict(name=name, dir=d, runs=runs, info=info)


def auto_out(dirs):
    probs = {d.parent for d in dirs}
    if len(probs) > 1:
        sys.exit("error: compare methods of ONE problem at a time (regret scales differ between problems)")
    prob = probs.pop()
    all_dirs = {d for d in prob.iterdir() if d.is_dir() and (d / "config.json").exists()}
    if set(dirs) == all_dirs:
        name = f"{prob.name}_regret.png"
    else:
        tags = "+".join(d.name for d in dirs)
        name = f"{prob.name}__{tags}_regret.png"
        if len(name) > 120:
            name = f"{prob.name}__{len(dirs)}methods-{hashlib.md5(tags.encode()).hexdigest()[:8]}_regret.png"
    return prob.parent / name


def pick_baseline(M, key):
    if key is None:
        return 0
    exact = [i for i, m in enumerate(M) if key in (m["name"], m["dir"].name)]
    part = [i for i, m in enumerate(M) if key.lower() in m["name"].lower() or key.lower() in m["dir"].name.lower()]
    hit = exact or part
    if len(hit) != 1:
        sys.exit(f"error: --baseline '{key}' matches {len(hit)} methods; available: {[m['name'] for m in M]}")
    return hit[0]


# ----------------------------------------------------------------------------- statistics
def mean_se_sd_med(x):
    x = np.asarray(x, float)
    n = len(x)
    sd = x.std(ddof=1) if n > 1 else np.nan
    return x.mean(), (sd / np.sqrt(n) if n > 1 else np.nan), sd, np.median(x)


def boot_ci(d, n_boot, rng, alpha=0.05):
    d = np.asarray(d, float)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    m = d[idx].mean(1)
    return np.percentile(m, [100 * alpha / 2, 100 * (1 - alpha / 2)])


def f(v, w=9):
    return f"{v:{w}.4g}"


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="problem folder, or method folders of one problem")
    ap.add_argument("--baseline", help="method (display name / folder name / unique substring) for paired "
                                       "comparisons; default: the first method")
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[50, 100, 150, 200])
    ap.add_argument("--thresholds", type=float, nargs="+", default=[10.0, 5.0, 1.0],
                    help="regret thresholds for the 'final regret < thr' share")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--all-seeds", action="store_true", help="do not restrict to the common seeds")
    ap.add_argument("--out", help="figure path (default: <results>/<problem folder name>_regret.png)")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--regret", action="store_true", help=argparse.SUPPRESS)  # old flag, now always on
    a = ap.parse_args()

    dirs = method_dirs(a.paths)
    if not dirs:
        sys.exit("error: no method folders (with config.json) found")
    out_path = Path(a.out) if a.out else auto_out(dirs)
    M = [load_method(d) for d in dirs]
    M = [m for m in M if m["runs"]]
    if not M:
        sys.exit("error: no finished seeds found")

    # ---- seeds: common set (paired design)
    if not a.all_seeds:
        common = set.intersection(*[set(m["runs"]) for m in M])
        if not common:
            sys.exit("error: the methods share no seed; use --all-seeds")
        for m in M:
            dropped = sorted(set(m["runs"]) - common)
            if dropped:
                print(f"[note] {m['name']}: ignoring seeds not finished by every method: {dropped}")
            m["runs"] = {s: m["runs"][s] for s in sorted(common)}
    seeds = {m["name"]: sorted(m["runs"]) for m in M}
    H = min(len(r["regret"]) for m in M for r in m["runs"].values())
    if len({len(r["regret"]) for m in M for r in m["runs"].values()}) > 1:
        print(f"[note] runs have different lengths; everything is truncated to the shortest ({H} evaluations)")
    for m in M:
        m["R"] = np.array([m["runs"][s]["regret"][:H] for s in sorted(m["runs"])])   # (n_seeds, H)
        m["auc"] = m["R"].mean(1)                                                    # per-seed mean regret
        m["time"] = np.array([m["runs"][s]["time"] for s in sorted(m["runs"])])
    cps = [c for c in a.checkpoints if c <= H]
    skipped = [c for c in a.checkpoints if c > H]
    if skipped:
        print(f"[note] checkpoints {skipped} exceed the run length ({H}) and are skipped")
    if H not in cps:
        cps.append(H)
    w = max(len(m["name"]) for m in M) + 2
    prob = dirs[0].parent.name
    print(f"\nproblem: {prob}   |   methods: {len(M)}   |   evaluations per run: {H}   |   regret = best so far - f_opt\n")

    # ---- overview
    print("== overview ==")
    print(f"{'method'.ljust(w)}{'#seeds':>7s}{'final mean':>12s}{'± SE':>10s}{'time/run [s]':>16s}")
    for m in M:
        mu, se, _, _ = mean_se_sd_med(m["R"][:, -1])
        t = mean_se_sd_med(m["time"])
        print(f"{m['name'].ljust(w)}{len(m['R']):7d}{f(mu, 12)}{f(se, 10)}{f(t[0], 10)} ± {t[1]:.1f}")

    # ---- checkpoint tables
    for c in cps:
        print(f"\n== regret after {c} evaluations{' (final)' if c == H else ''} ==")
        print(f"{'method'.ljust(w)}{'mean':>10s}{'SE':>10s}{'SD':>10s}{'median':>10s}")
        for m in M:
            mu, se, sd, med = mean_se_sd_med(m["R"][:, c - 1])
            print(f"{m['name'].ljust(w)}{f(mu, 10)}{f(se, 10)}{f(sd, 10)}{f(med, 10)}")
    print(f"\n== AUC = mean regret over all {H} evaluations (per seed; lower is better) ==")
    print(f"{'method'.ljust(w)}{'mean':>10s}{'SE':>10s}{'SD':>10s}{'median':>10s}")
    for m in M:
        mu, se, sd, med = mean_se_sd_med(m["auc"])
        print(f"{m['name'].ljust(w)}{f(mu, 10)}{f(se, 10)}{f(sd, 10)}{f(med, 10)}")

    # ---- trust-region activity (is the TR actually restricting the search?)
    print("\n== trust region activity (BO steps; averaged over seeds) ==")
    print(f"{'method'.ljust(w)}{'L_h<n_cat':>11s}{'L_x<1':>9s}{'either':>9s}{'mean L_h':>10s}{'mean L_x':>10s}{'restarts/run':>14s}")
    for m in M:
        if not m["info"]["tr"]:
            print(f"{m['name'].ljust(w)}{'(TR off)':>11s}")
            continue
        nc, runs = m["info"]["n_cat"], list(m["runs"].values())
        fh = np.mean([np.mean(r["L_h"] < nc) for r in runs]) if nc else np.nan
        fx = np.mean([np.mean(r["L_x"] < 1.0) for r in runs])
        fe = np.mean([np.mean((r["L_h"] < nc) | (r["L_x"] < 1.0)) for r in runs])
        rs = [r["restarts"] for r in runs]
        print(f"{m['name'].ljust(w)}{100 * fh:10.0f}%{100 * fx:8.0f}%{100 * fe:8.0f}%"
              f"{np.mean([r['L_h'].mean() for r in runs]):10.2f}{np.mean([r['L_x'].mean() for r in runs]):10.2f}"
              f"{np.mean(rs):9.1f} (max {max(rs)})")
    print("   (L_h<n_cat: Hamming ball excludes part of the categorical space; L_x<1: box side below the full range;"
          " ~0% = the TR is effectively inactive)")

    # ---- success rates
    print(f"\n== share of runs with final regret < threshold ==")
    print(f"{'method'.ljust(w)}" + "".join(f"{'< ' + format(t, 'g'):>16s}" for t in a.thresholds))
    for m in M:
        fin = m["R"][:, -1]
        print(f"{m['name'].ljust(w)}" + "".join(f"{f'{(fin < t).sum()}/{len(fin)} ({100 * (fin < t).mean():.0f}%)':>16s}"
                                                 for t in a.thresholds))

    # ---- paired comparison vs baseline
    bi = pick_baseline(M, a.baseline)
    base = M[bi]
    print(f"\n== paired difference vs baseline '{base['name']}'"
          f"{'' if a.baseline else '  (default: first method; change with --baseline)'} ==")
    print(f"   diff = regret(method) - regret(baseline), same seeds; negative = method is better; "
          f"CI = bootstrap {100 * 0.95:.0f}% over seeds ({a.n_boot} resamples)")
    if a.all_seeds and any(seeds[m["name"]] != seeds[base["name"]] for m in M):
        print("   (--all-seeds: only the seeds shared with the baseline are paired)")
    rng = np.random.default_rng(a.boot_seed)
    print(f"{'method'.ljust(w)}{'measure':>12s}{'mean diff':>11s}{'95% CI':>24s}{'median diff':>13s}{'wins':>9s}")
    for k, m in enumerate(M):
        if k == bi:
            continue
        sh = sorted(set(m["runs"]) & set(base["runs"]))
        if len(sh) < 2:
            print(f"{m['name'].ljust(w)}  (fewer than 2 shared seeds with the baseline)")
            continue
        im = [sorted(m["runs"]).index(s) for s in sh]
        ib = [sorted(base["runs"]).index(s) for s in sh]
        measures = [(f"@{c}" if c != H else f"final@{H}", m["R"][im, c - 1] - base["R"][ib, c - 1]) for c in cps]
        measures.append(("AUC", m["auc"][im] - base["auc"][ib]))
        for lab, d in measures:
            lo, hi = boot_ci(d, a.n_boot, rng)
            print(f"{m['name'].ljust(w)}{lab:>12s}{f(d.mean(), 11)}{'[' + format(lo, '.4g') + ', ' + format(hi, '.4g') + ']':>24s}"
                  f"{f(np.median(d), 13)}{f'{(d < 0).sum()}/{len(d)}':>9s}")

    # ---- regret plot (mean +- SE, log axis)
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    x = np.arange(1, H + 1)
    for i, m in enumerate(M):
        mean = np.maximum(m["R"].mean(0), 1e-12)
        se = m["R"].std(0, ddof=1) / np.sqrt(len(m["R"])) if len(m["R"]) > 1 else np.zeros(H)
        col = plt.get_cmap("tab10")(i % 10)
        ax.plot(x, mean, color=col, lw=1.8, label=f"{m['name']} (n={len(m['R'])})")
        ax.fill_between(x, np.maximum(mean - se, 1e-3 * mean), mean + se, color=col, alpha=0.18, lw=0)
    ax.set_yscale("log")
    ax.set_xlabel("evaluations (incl. initial design)")
    ax.set_ylabel("regret  (best so far − f*)")
    ax.set_title(prob, fontsize=10)
    ax.grid(alpha=0.3, which="both")
    plain = FuncFormatter(lambda v, _: f"{v:g}")           # 20 instead of 2x10^1
    ax.yaxis.set_major_formatter(plain)
    lo, hi = ax.get_ylim()
    ax.yaxis.set_minor_formatter(plain if hi / lo < 10 else NullFormatter())
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=a.dpi)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
