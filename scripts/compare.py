"""Compare finished runs.  Usage:
    python scripts/compare.py results/Ackley_cont3_cat5_levels7            # every method in that folder
    python scripts/compare.py results/.../GP(O)__EI__GA__tr1 results/.../Casmo__tr1 --out cmp.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def method_dirs(paths):
    out = []
    for p in map(Path, paths):
        if (p / "config.json").exists():
            out.append(p)
        else:
            out += sorted(d for d in p.iterdir() if (d / "config.json").exists())
    return out


def load(d):
    name = json.load(open(d / "config.json")).get("display_name", d.name)
    runs = [json.load(open(f)) for f in sorted(d.glob("seed_*.json"))]
    return name, runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default="compare.png")
    ap.add_argument("--regret", action="store_true", help="plot best_so_far - f_opt on a log axis")
    a = ap.parse_args()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    print(f"{'method':32s} {'#seeds':>6s} {'final best (mean±se)':>24s} {'time/run [s]':>14s}")
    for d in method_dirs(a.paths):
        name, runs = load(d)
        if not runs:
            continue
        n = min(len(r["best_so_far"]) for r in runs)
        B = np.array([r["best_so_far"][:n] for r in runs]) - (runs[0]["f_opt"] if a.regret else 0)
        m = B.mean(0)
        se = B.std(0, ddof=1) / np.sqrt(len(B)) if len(B) > 1 else np.zeros(n)
        x = np.arange(1, n + 1)
        ax[0].plot(x, m, label=name)
        ax[0].fill_between(x, m - se, m + se, alpha=0.2)
        t = np.array([r["total_time"] for r in runs])
        ax[1].bar(name, t.mean(), yerr=t.std(ddof=1) / np.sqrt(len(t)) if len(t) > 1 else 0)
        print(f"{name:32s} {len(runs):6d} {m[-1]:14.4f} ± {se[-1]:.4f} {t.mean():14.1f}")
    ax[0].set_xlabel("evaluations (incl. init)")
    ax[0].set_ylabel("regret" if a.regret else "best so far")
    if a.regret:
        ax[0].set_yscale("log")
    ax[0].legend(fontsize=8)
    ax[1].set_ylabel("wall time per run [s]")
    ax[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print("saved", a.out)


if __name__ == "__main__":
    main()
