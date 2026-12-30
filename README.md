# mixbo — modular mixed-variable Bayesian optimisation

Compare GP-based (Trans / Over / Dict kernels), CoCaBO-style and TabPFN surrogates under one protocol (minimisation everywhere;
all methods share the problem instance and the initial design of a seed).

## Quick start
```bash
pip install numpy scipy torch matplotlib            # tabpfn only for the TabPFN surrogate
python tests/test_smoke.py                          # a few minutes
python scripts/run.py examples/main.json --dry-run  # what is done / what is left
python scripts/run.py examples/main.json --jobs 2   # run everything that is missing (Ctrl-C and re-run to resume)
python scripts/compare.py results                   # report + figures/ + across-problem summary
```
One experiment from flags: `python scripts/run.py --surrogate GP-Trans --optimizer HC --problem Levy --cont 3 --cat 5 --levels 11 --seeds 1-20`.
Flags override a config file: `python scripts/run.py examples/single.json --seeds 1-5 --tr`.

## Methods (a method = surrogate x acquisition x optimiser, or an algorithm)
| surrogate | meaning |
|---|---|
| `GP-Trans` | transformed-overlap categorical kernel, CoCaBO mix (lambda=0.5) — Casmopolitan's kernel |
| `GP-Over`  | overlap kernel, CoCaBO mix (lambda=0.5) — CoCaBO's kernel |
| `GP-Dict`  | Hamming embedding via dictionary kernel, product with the continuous kernel — BODi |
| `TabPFN`   | TabPFN, categorical columns passed natively (`TabPFN-onehot`, `TabPFN-gauss` are variants); exact EI from the bar distribution |

Optimisers (same budget `acq_evals`, default 1500): `HC` (lock-step starts, adaptive sigma, 4 starts), `HC-seq` (same climb, starts one after the
other), `GA`, `SA`, `SRS`.  Algorithms: `CoCaBO` (EXP3 + GP-Over + EI; reward/gamma are provisional), `Random` (uniform sampling).
Trust region is **off** by default (`--tr` / `"trust_region": true`).

## Names
* result folder: `results/<problem>/<surrogate>__<acq>__<optimizer>[__tr]`, e.g. `Levy_cont3_cat5_levels11/GP-Trans__EI__HC__tr`;
  non-default options are appended (`HC-n_starts5`, `__tr-fail_tol8_succ_tol3`); defaults never appear.  Problem folders omit default
  scale / transform / perm / layout.
* label (legend, reports): `GP-Trans+HC+EI`, `GP-Trans+HC+EI+TR[fail_tol=8]`, `CoCaBO`, `Random`; override with `"label"` (cosmetic only).
* result file: `seed_<n>.json` (not zero-padded; nothing depends on file order).

## Config files
One experiment or a grid, JSON or YAML (`examples/`).  Seeds: `"1-20"` (both ends), `"1-5,10"`, `[1,2]`, `{"start":1,"count":20}`.
A grid gives `shared`, `problems`, `methods`; every (problem, method, seed) is one resumable task; failures go to `results/failures.log`.

## Reports (`scripts/compare.py`)
Per problem: header, overview (n, final regret mean / median / SE / SD, AUC, time per run; every method with all its seeds), regret at checkpoints
(mean (median)), tests on the final regret with the seeds shared by all methods (Friedman over methods, Wilcoxon signed-rank against the reference,
Holm-corrected; `--ci` adds a bootstrap CI).  Several problems: across-problem Friedman / Wilcoxon / Holm on the median final regret (blocks = problems;
about 10 problems are needed for useful power).  Hidden unless asked: `--thresholds`, `--tr-report`.  Figures and the text report: `figures/`.

Figures use Okabe-Ito colours (colour-blind safe); every method keeps its colour and marker when others are filtered out.  If all
surrogates share optimizer, acquisition and TR setting, the legend shows only the surrogate (`GP-Trans`) and names the shared part in
its title; otherwise full names.  `--title short` gives `Ackley (c3k5)` instead of `Ackley (8D: 3 cont. + 5 cat.)`.

`run.py` prints the device of every method (also stored as `device` in each seed file): the GPs run on CPU in float64, TabPFN picks
CUDA, then MPS, then CPU (`--surrogate-kwargs '{"device": "cpu"}'` to force it).  Do not compare run times across devices.
Filters: `--methods`, `--exclude`, `--baseline`.

## Test problems
`--problem Ackley | Levy | Rosenbrock | Branin | Hartmann | Rastrigin | Powell | DixonPrice | Michalewicz | StyblinskiTang | Func2C | Func3C`.  Except for Func2C / Func3C the function is evaluated on a
window centred at its optimum (continuous x in [0,1] -> u* + 2h(x-0.5); categorical level m -> u* + 2h(m/(L-1)-0.5), `levels` odd), h = `--scale`
(default: half the standard domain width, StyblinskiTang 6.5).  `--perm`, `--layout`, `--transform none|log1p` (log1p default for Rosenbrock, Powell, DixonPrice).
Branin needs cont+cat = 2, Hartmann 3 or 6, Powell a multiple of 4.

`Func2C` (2 continuous + 2 categorical with 3 and 5 options) and `Func3C` (+ a third one with 4 options) are CoCaBO's Func-2C / Func-3C: every category
selects a function (Rosenbrock, six-hump camel, Beale) that is added to the sum, so the categories have no order.  Formulas and constants follow the
authors' code, without its 1e-6 noise.  The variables are fixed: leave `cont` / `cat` / `levels` out (`--problem Func2C`, `{"name": "Func2C"}`).

## Optimiser notes
* TabPFN cost is dominated by the number of `predict()` calls (the training set is re-processed on every call): about 2.6 s per call + 5.5 ms per point
  (measured, one-hot).  `python scripts/bench_acq.py --surrogate TabPFN --trials 15` measures it on your machine and compares optimisers on identical surrogates.
* `HC` adaptive sigma: after a failed step the continuous Gaussian sigma is halved (`perturb_frac=0.1`, `n_halvings=4`).  Choose `n_starts` with `acq_evals`:
  each start needs about 500 evaluations to converge (3 -> ~1500, 4 -> 1500, 5 -> 2000).

## Known deviations from the papers (read before reporting)
* CoCaBO: EXP3 reward and gamma are provisional; EI instead of UCB; continuous part by gradient-free search; lambda fixed 0.5.
* HC: batched steepest ascent over all one-flip neighbours with gradient-free continuous steps (papers: first-improvement / gradient step).
* Trust region: random restart only (no UCB restart); L_h0 = 0.8 * n_cat is inferred; success threshold 1e-3 relative.
* GP-Trans ell in [0.01, 20] and GP-Dict lengthscales in [0.05, 100] are our choice.  Kernel mixing differs between the papers (mix vs product).
* TabPFN: API checked against the tabpfn 10.5.0 source, optimiser choice benchmarked with one-hot columns; re-check with native columns.
* The Dict dictionary is not saved in the result files.

## Credits
TabPFN-as-BO-surrogate follows PFNs4BO (Mueller et al., 2023) and `tabpfn_extensions.bayesian_optimization` (Prior Labs, Apache-2.0); keep its licence
header if you copy code from there.
