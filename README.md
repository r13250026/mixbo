# mixbo — modular mixed-variable Bayesian optimisation

Compare GP-based (Trans / Over / Dict kernels), CoCaBO-style and TabPFN surrogates under one protocol (minimisation everywhere;
all methods share the problem instance and the initial design of a seed).

## Quick start
```bash
pip install -r requirements.txt                     # tabpfn is only needed for the TabPFN surrogate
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

Protocol: 20 initial points + 200 BO steps = 220 evaluations for every method (`budget` counts the initial points).
`examples/main.json` uses seeds 21-40: seeds 1-20 were used while choosing the settings.
Optimisers (same cap `acq_evals`, default 2000 per BO step): `HC` (lock-step starts, adaptive sigma, 5 starts), `HC-seq` (same climb, starts one
after the other), `GA`, `SA`, `SRS`.  Algorithms: `CoCaBO` (EXP3 + GP-Over + EI, continuous part climbed like HC), `Random` (uniform sampling).
Trust region is **off** by default (`--tr` / `"trust_region": true`).

## Names
* result folder: `results/<problem>/<surrogate>__<acq>__<optimizer>[__tr]`, e.g. `Levy_cont3_cat5_levels11/GP-Trans__EI__HC__tr`;
  non-default options are appended (`HC-n_starts8`, `__tr-fail_tol8_succ_tol3`); defaults never appear.  Problem folders omit default
  scale / transform / perm / layout.
* label (legend, reports): `GP-Trans+HC+EI`, `GP-Trans+HC+EI+TR[fail_tol=8]`, `CoCaBO`, `Random`; override with `"label"` (cosmetic only).
* result file: `seed_<n>.json` (not zero-padded; nothing depends on file order).

## Config files
One experiment or a grid, JSON or YAML (`examples/`).  Seeds: `"1-20"` (both ends), `"1-5,10"`, `[1,2]`, `{"start":1,"count":20}`.
A grid gives `shared`, `problems`, `methods`; every (problem, method, seed) is one resumable task; failures go to `results/failures.log`.

## Reports (`scripts/compare.py`)
Per problem: header, overview of the final regret and of the AUC (mean / SE / SD / median / Q1 / Q3; every method with all its seeds, or only the common
ones with `--shared-seeds`), regret at checkpoints (mean (median)), tests on the final regret (primary) and the AUC (secondary) with the seeds shared by all
methods (Friedman over methods, Wilcoxon signed-rank against the reference, Holm-corrected within each metric; `--ci` adds a bootstrap CI).  The reference is
the first method unless `--baseline TabPFN` is given.  Several problems: across-problem Friedman / Wilcoxon / Holm on the median final regret (blocks =
problems; about 10 problems are needed for useful power).  For that Wilcoxon test the regret is divided by the problem's initial regret (median after the
initial design, the same for all methods), otherwise problems with large values dominate.  Hidden unless asked: `--thresholds`, `--tr-report`.
Figures (mean +- SE; dashed line = end of the initial design; `--markers` adds markers) and the text report: `figures/`.

Figures use Okabe-Ito colours (colour-blind safe); every method keeps its colour and marker when others are filtered out.  If all
surrogates share optimizer, acquisition and TR setting, the legend shows only the surrogate (`GP-Trans`) and names the shared part in
its title; otherwise full names.  `--title short` gives `Ackley (c3k5)` instead of `Ackley (8D: 3 cont. + 5 cat.)`.

`run.py` prints the device of every method: the GPs run on CPU in float64, TabPFN picks CUDA if available, else CPU
(`--methods TabPFN --surrogate-kwargs '{"device": "mps"}'` forces Apple's GPU, which was slower).  Do not compare run times across devices.
Each seed file stores `device`, `env` (package versions), `torch_threads` and `surrogate_info` (for GPs: `standardize`; for TabPFN: weights file, precision, architecture
and number of parameters of the network that was really loaded, cache settings).  `optimizer_info` holds all search settings in use, defaults
included (pool size, number of starts, perturbations, sigma; for CoCaBO those of its continuous search).  Every BO step of a GP stores the fitted hyper-parameters in `hp` (`ls_x`,
`outputscale`, `noise`, `ell`; `ls_d` as min / median / max).
**Reproducibility:** the same seed gives the same run only with the same machine, device, package versions, thread count and cache settings.  Tiny numerical
differences can change one chosen point and then the rest of the path.  `--jobs N` divides the threads among the workers, so keep it fixed.
`compare.py` prints a warning if runs differ in length, seeds, device, threads, package versions, TabPFN weights / precision or the y standardisation of the GPs
(GP files without that entry were made by older versions, which used the initial points).  Filters: `--methods`, `--exclude`, `--baseline`, `--shared-seeds`.

## Test problems
`--problem Ackley | Levy | Rosenbrock | Branin | Hartmann | Rastrigin | Powell | DixonPrice | Michalewicz | StyblinskiTang | Func2C | Func3C`.  Except for Func2C / Func3C the function is evaluated on a
window centred at its optimum (continuous x in [0,1] -> u* + 2h(x-0.5); categorical level m -> u* + 2h(m/(L-1)-0.5), `levels` odd), h = `--scale`
(default: half the standard domain width, StyblinskiTang 6.5).  `--perm`, `--layout`, `--transform none|log1p` (log1p default for Rosenbrock, Powell, DixonPrice).
Branin needs cont+cat = 2, Hartmann 3 or 6, Powell a multiple of 4.

`Func2C` (2 continuous + 2 categorical with 3 and 5 options) and `Func3C` (+ a third one with 4 options) are CoCaBO's Func-2C / Func-3C: every category
selects a function (Rosenbrock, six-hump camel, Beale) that is added to the sum, so the categories have no order.  Formulas and constants follow the
authors' code, without its 1e-6 noise.  The variables are fixed: leave `cont` / `cat` / `levels` out (`--problem Func2C`, `{"name": "Func2C"}`).

## Optimiser notes
* `HC` in one BO step: (1) score a pool of 100 points: the best point so far, up to 25 of its one-category neighbours, uniform random points; (2) start from the
  best 5; (3) every start repeatedly scores all one-category changes plus 10 Gaussian perturbations of the continuous part and takes the best move; if nothing
  improves, its sigma is halved (0.1 -> 0.00625 of the region width, `perturb_frac`, `n_halvings=4`), and it stops when the smallest sigma fails.  Raise
  `n_starts` and `acq_evals` together (about 400 evaluations per start).
* `CoCaBO`: EXP3 picks the categories, then the same climb runs on the continuous part only.  Its pool has 500 points, all continuous (the climb
  converges well before the cap).
* TabPFN: the training set is processed once per BO step and cached (`fit_mode="fit_with_cache"`, uncompressed), about 11 s per BO step on an Apple M-series CPU
  (100 training points), 24 s before on MPS without the cache.  `python scripts/bench_acq.py --surrogate TabPFN --trials 15` compares optimisers on identical
  surrogates (its time column excludes fitting, i.e. building the cache).

## Differences from the papers and the official code (read before reporting)
Rule: follow the paper; where it is silent, follow the official code; what is unified for fairness (EI, search, budget, refitting) is the same for all methods.
The methods here are *the papers' kernels in one framework*, not the authors' complete systems (e.g. `GP-Trans+HC+EI` is not Casmopolitan: no trust region).

| item | paper | official code | here |
|---|---|---|---|
| **All methods** | | | |
| acquisition | CoCaBO: UCB; others: EI | same | EI |
| acquisition search | Casmopolitan: gradient step / random neighbour, alternating; BODi: local search / gradient | BODi: CMA-ES for the continuous part | joint hill climbing without gradients, cap 2000 |
| GP refit | CoCaBO: every 10 steps | Casmopolitan, BODi: every step | every step |
| y standardisation of the GPs | Casmopolitan: initial points | Casmopolitan: ranks -> normal (copula); BODi, CoCaBO: all points | mean / SD of all points seen so far, new at every step (TabPFN does the same internally); `--methods GP- CoCaBO --surrogate-kwargs '{"standardize": "init"}'` with another `--results-dir` uses the initial points only |
| continuous lengthscales | - | CoCaBO, Casmopolitan: one shared by default; BODi: one per dimension | one per dimension |
| continuous lengthscale range | Casmopolitan: [0.01, 0.5] | Casmopolitan (ARD): same; BODi: no upper bound; CoCaBO: [1e-4, 3] | [0.01, 0.5]; it binds on Levy |
| noise range | Casmopolitan: [1e-5, 0.1] | Casmopolitan: [1e-6, 0.1]; BODi: >= 1e-4; CoCaBO: [1e-6, 1] | [1e-5, 0.1] |
| outputscale range | Casmopolitan: [0.5, 5] | Casmopolitan: same; BODi: no upper bound | [0.5, 5] |
| **CoCaBO** | | | |
| EXP3 reward | value just observed, scaled to [0, 1] | best value so far of the category, not scaled | paper (min-max over the values seen) |
| EXP3 gamma | not given | g = 2/3 of the BO steps | official code (200 steps: g = 133) |
| kernel mix | lambda in [0, 1] | lambda = 0.5 option | lambda fixed at 0.5 |
| continuous search | not described in the main text | 5000 samples + L-BFGS-B | 500 points + the climb of `HC` |
| initial points | 24, plus the BO steps | same | 20, plus 200 BO steps |
| **GP-Trans** (Casmopolitan) | | | |
| categorical lengthscales | one per variable | one shared by default | one per variable, range [0.01, 20] (our choice) |
| trust region (`--tr` only): initial L_h | 20 of 25, 40 of 50; at most n_cat | 20 by default | min(20, n_cat) |
| trust region: restart | GP-UCB over the restarts | same | random |
| **GP-Dict** (BODi) | | | |
| categorical dictionary | algorithm given | binary version only | paper; not saved in the result files |
| categorical and continuous part | product of two kernels | one Matern on the joined features | product |
| dictionary lengthscales | - | no bounds, no prior | range [0.05, 100] (our choice) |
| **TabPFN** | | | |
| EI | - | `bardist.ei` of the package | the same function, fitted on -y |
| acquisition search (tabpfn-extensions) | - | 2048 samples + 3 rounds of local samples, continuous variables only | `HC` |
| precision | - | half precision on GPUs and some server CPUs | float32 |
| cache | - | off by default; int8 when switched on | on, uncompressed; predictions changed by at most 0.04% of SD(y) |

The success threshold of the trust region (1e-3 relative) is also our choice.  Part of TabPFN's EI comes from the far tail of the predicted distribution
(improvements above 3 SD(y)), most on Func2C / Func3C; it is used as provided by the package.

## Credits
TabPFN-as-BO-surrogate follows PFNs4BO (Mueller et al., 2023) and `tabpfn_extensions.bayesian_optimization` (Prior Labs, Apache-2.0); keep its licence
header if you copy code from there.
