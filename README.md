# mixbo — modular mixed-variable Bayesian optimisation

Compare CoCaBO / Casmopolitan / BODi / TabPFN-based methods under one shared protocol (minimisation everywhere).

## Quick start
```bash
pip install numpy scipy torch matplotlib            # tabpfn only for the TabPFN surrogate
python tests/test_smoke.py                          # ~1 min
python scripts/run.py --surrogate "GP(O)" --optimizer GA --cont 3 --cat 5 --levels 7 --seeds 42 43
python scripts/run.py --preset Casmo --seeds 42 43   # also: BODi, CoCaBO
python scripts/compare.py results/Ackley_cont3_cat5_levels11_scale32.768 --baseline Casmo
```
Python API:
```python
from mixbo import ExperimentConfig, run
run(ExperimentConfig(surrogate="GP(O)", acq="EI", optimizer="GA", trust_region=True, seeds=[42, 43],
                     problem=dict(name="Ackley", cont=3, cat=5, levels=7)))
```
Results: `results/<problem>/<method>/{config.json, seed_<s>.json}`; existing seeds are skipped (resume);
a folder whose config.json differs from the new config raises (use `tag=`). Files are written atomically.

`compare.py` prints checkpoint tables (mean/SE/SD/median), AUC (= mean regret over all evaluations), the share of
runs below regret thresholds, and paired differences vs a baseline (bootstrap 95% CI over seeds); all methods are
restricted to their common seeds by default. It also reports how active the trust region was (share of BO steps with L_h < n_cat or L_x < 1, mean sizes, restarts per run) — with the paper's parameters (fail_tol=40) the TR is almost inactive within 200 evaluations. The regret plot (mean ± SE, log axis, 300 dpi) is written to
`results/<problem folder name>_regret.png` (override with `--out`, `--dpi`).

## Acquisition optimisers
`HC` (batched steepest ascent over all 1-flip neighbours; `--optimizer-kwargs '{"parallel": true}'` advances the starts in
lock-step: ~5 predict() calls per BO step instead of ~10-15), `GA` (21 calls), `SA` (50 calls), `SRS` (sampled refinement
search ported from the user's MCBO optimiser: 4 calls, lower EI quality).  All get the same budget `--acq-evals` of
acquisition evaluations.  This matters for TabPFN, whose cost is dominated by the number of predict() calls (the whole
training set is re-processed on each call), not by the number of points.  `python scripts/bench_acq.py` compares
optimisers on identical fitted surrogates (use `--surrogate TabPFN` to measure real time per call).

## Trust-region parameters
`--tr-kwargs '{"fail_tol": 8, "succ_tol": 3}'` (any `TrustRegion` argument). Non-default values are appended to the method
folder (`GP(O)__EI__SA__tr1-fail_tol8_succ_tol3`) and to the display name (`...+TR[fail_tol=8,succ_tol=3]`), so they never
mix with default-parameter results. Unknown keys / invalid problem settings fail before any folder is created.

## Test problems
`--problem Ackley | Levy | Rosenbrock | Branin | Hartmann`. All share one construction: the function is evaluated on a window
centred at its global optimum (continuous x in [0,1] -> u* + 2h(x-0.5); categorical level m -> u* + 2h(m/(L-1)-0.5), two-sided
symmetric grid, `levels` must be odd), h = `--scale` (default = half the standard domain width). Label permutation `--perm`,
coordinate assignment `--layout` (matters for non-symmetric functions), `--transform none|log1p`.

| problem | variables (cont+cat) | default h | optimum | notes |
|---|---|---|---|---|
| Ackley | any | 32.768 | 0 | standard domain (= MCBO) |
| Levy | >= 2 | 10 | 0 | window [-9, 11] |
| Rosenbrock | >= 2 | 7.5 | 0 | log1p by default (raw range ~1e3..1e6) |
| Branin | exactly 2 | 7.5 | 0.397887 | window excludes one of the three global minima |
| Hartmann | 3 or 6 | 0.5 | -3.86278 / -3.32237 | |
| Rastrigin | any | 5.12 | 0 | identical to the standard domain; L=11 spacing ~ one cosine period |
| Powell | multiple of 4 | 4.5 | 0 | log1p by default |
| DixonPrice | >= 2 | 10 | 0 | optimum differs per coordinate; log1p by default |
| Michalewicz | any | pi/2 | -7.6638 (d=8) | separable, exact optimum per coordinate; coordinate i has frequency i |
| StyblinskiTang | any | 6.5 | -39.1662 d | h=6.5 (not 5) so that the second minimum stays inside the window |

## Layout
`space.py` (data layout, neighbours/mutation/crossover) · `problems.py` (Ackley) · `surrogates/` (GP(O), GP(TO), GP(Dict), TabPFN)
· `acquisition.py` (EI) · `optimizers/` (HC, GA, SA, +continuous-only search for CoCaBO) · `trust_region.py`
· `algorithms.py` (ModularBO, CoCaBO) · `loop.py` · `config.py` · `presets.py` · `runner.py`

## Shared protocol (fixed by ExperimentConfig, never by presets)
n_init=20 (same points for every method given a seed), budget=200 *total* evaluations incl. init and TR-restart points,
q=1, TR on, 1000 acquisition evaluations per round for every optimiser, GP refit every round.
Presets: `Casmo`=GP(TO)+EI+HC+TR, `BODi`=GP(Dict)+EI+HC (+TR added by us), `CoCaBO`=EXP3+GP(O)+EI (+TR added by us).

## Credits
TabPFN-as-BO-surrogate follows PFNs4BO (Mueller et al., 2023) and `tabpfn_extensions.bayesian_optimization` (Prior Labs, Apache-2.0). If you copy code from there, keep its license header.

## Known deviations / TODO (please read before reporting results)
* CoCaBO: EXP3 reward and gamma are **provisional** (not in the paper text); check the official code. UCB->EI, lambda fixed 0.5.
* TabPFN surrogate: default `ei_mode="bar"` = exact EI from the predicted bar distribution (fit on -y, `best_f=-y_best`); `ei_mode="gaussian"` (results tagged `TabPFN-gauss`) is the ablation baseline. API checked against the tabpfn 10.4.0 source and the numerics against the real `FullSupportBarDistribution`, but **never run with real model weights** (needs full `tabpfn`, not tabpfn-client). Categorical encoding: onehot (default) | ordinal | native.
* HC: batched steepest ascent with gradient-free continuous perturbation (papers: first-improvement / gradient step).
* TR: random restart only (UCB restart TODO); L_h0 = 0.8*n_cat is inferred; success threshold 1e-3 relative (TuRBO).
* Bounds for GP(TO) ell [0.01,20] and GP(Dict) lengthscales [0.05,100] are our choice (not in the papers).
* Ackley: window [-scale, scale]^d, default `scale=32.768` (standard domain, = MCBO); continuous x in [0,1] -> u = 2*scale*(x-0.5) (optimum at the centre); categorical level m -> u = -scale + 2*scale*m/(L-1) (two-sided symmetric), so **levels must be odd**. `perm="seed"` (default) permutes labels per seed so ordinal structure is hidden. Smaller `--scale` (e.g. 2) gives a more funnel-dominated, easier landscape. Results of earlier versions (cat values k/(L-1), continuous in [-1,1]) are a different benchmark and live in folders without `_scale...`.
* Dictionary of GP(Dict) is not saved in result files (surrogate.dictionary holds the last one).
