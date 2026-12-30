"""Synthetic test problems (minimisation).

Func2C / Func3C (CoCaBO) have genuinely categorical variables, see ``FuncC``.  All other problems share one construction (``MixedFunction``): a base function f(u) on R^d is evaluated on a
window that is centred at its global optimum u*,
    continuous x in [0,1]                -> u = u* + 2h (x - 0.5)                      (optimum at x = 0.5)
    categorical label -> level m (perm)  -> u = u* + 2h (m/(L-1) - 0.5)                (two-sided symmetric grid)
with half-width h = ``scale`` (default: half of the function's standard domain width).  ``levels`` must be odd so
that the optimum lies on the grid and f_opt is exactly reachable.

perm  : "seed" (default; label permutation drawn from the run's problem RNG) | "fixed" (perm_seed) | "none"
layout: which function coordinates are categorical (matters for functions that are not symmetric in their
        variables, i.e. everything except Ackley): "cat_first" (default) | "cont_first" | "interleaved"
transform: "none" | "log1p" (y = log(1 + f - f_raw_opt); optimum becomes exactly 0; default for Rosenbrock)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .registry import register, _REGISTRY
from .space import SearchSpace


class Problem(ABC):
    name: str
    space: SearchSpace
    f_opt: float = 0.0

    @abstractmethod
    def __call__(self, X: np.ndarray) -> np.ndarray: ...

    def info(self) -> dict:
        return {}


def _coordinate_layout(layout: str, n_cont: int, n_cat: int):
    """Function-coordinate indices used by the continuous / categorical variables (each in variable order)."""
    if layout == "cat_first":
        return list(range(n_cat, n_cat + n_cont)), list(range(n_cat))
    if layout == "cont_first":
        return list(range(n_cont)), list(range(n_cont, n_cont + n_cat))
    if layout == "interleaved":
        order = []
        for i in range(max(n_cont, n_cat)):
            if i < n_cat:
                order.append("k")
            if i < n_cont:
                order.append("c")
        return ([p for p, t in enumerate(order) if t == "c"], [p for p, t in enumerate(order) if t == "k"])
    raise ValueError(f"unknown layout '{layout}' (cat_first | cont_first | interleaved)")


class MixedFunction(Problem):
    NAME = "?"
    DEFAULT_SCALE = 1.0          # window half-width = half of the standard domain width
    DEFAULT_TRANSFORM = "none"

    def __init__(self, cont=3, cat=5, levels=7, scale=None, perm="seed", perm_seed=0, rng=None,
                 layout="cat_first", transform=None):
        assert levels % 2 == 1 and levels >= 3, "levels must be odd (>= 3) so that the optimum is on the grid"
        d = cont + cat
        self._check_dim(d)
        self.name = self.NAME
        self.cont, self.cat, self.levels = cont, cat, levels
        self.scale = float(self.DEFAULT_SCALE if scale is None else scale)
        self.transform = self.DEFAULT_TRANSFORM if transform is None else transform
        assert self.transform in ("none", "log1p"), "transform must be 'none' or 'log1p'"
        self.layout, self.perm_mode = layout, perm
        self.space = SearchSpace(cont, [levels] * cat)
        if perm == "none":
            perms = [np.arange(levels) for _ in range(cat)]
        elif perm == "fixed":
            r = np.random.default_rng(perm_seed)
            perms = [r.permutation(levels) for _ in range(cat)]
        elif perm == "seed":
            if rng is None:
                raise ValueError("perm='seed' needs rng")
            perms = [rng.permutation(levels) for _ in range(cat)]
        else:
            raise ValueError(f"unknown perm mode {perm}")
        self.perms = np.array(perms, dtype=int).reshape(cat, levels)       # label -> level index
        self.center_level = (levels - 1) // 2
        self._cont_coord, self._cat_coord = _coordinate_layout(layout, cont, cat)
        self.u_star = np.asarray(self._optimum(d), dtype=float)
        self.f_raw_opt = float(self._f(self.u_star[None, :])[0])
        self.f_opt = 0.0 if self.transform == "log1p" else self.f_raw_opt

    # ---- to be provided by the concrete function -------------------------------------------------
    def _check_dim(self, d: int):
        pass

    @abstractmethod
    def _optimum(self, d: int) -> np.ndarray: ...

    @abstractmethod
    def _f(self, U: np.ndarray) -> np.ndarray: ...

    # ---- shared ----------------------------------------------------------------------------------
    def __call__(self, X):
        X = np.atleast_2d(X)
        n = len(X)
        lab = np.rint(X[:, self.cont:]).astype(int)
        lvl = self.perms[np.arange(self.cat)[None, :], lab]
        t = np.empty((n, self.cont + self.cat))
        t[:, self._cont_coord] = X[:, : self.cont]
        t[:, self._cat_coord] = lvl / (self.levels - 1)
        y = self._f(self.u_star + 2.0 * self.scale * (t - 0.5))
        if self.transform == "log1p":
            y = np.log1p(np.maximum(y - self.f_raw_opt, 0.0))
        return y

    def optimum_x(self) -> np.ndarray:
        labels = [int(np.where(p == self.center_level)[0][0]) for p in self.perms]
        return np.array([0.5] * self.cont + labels, dtype=float)

    def info(self):
        return dict(function=self.NAME, perm_mode=self.perm_mode, perms=self.perms.tolist(), scale=self.scale,
                    layout=self.layout, transform=self.transform, center_level=self.center_level,
                    optimum_x=self.optimum_x().tolist(), f_opt=self.f_opt, f_raw_opt=self.f_raw_opt)


@register("problem", "Ackley")
class Ackley(MixedFunction):
    """Ackley on [-scale, scale]^d, default scale 32.768 (standard domain; = MCBO), optimum 0 at u = 0."""
    NAME, DEFAULT_SCALE = "Ackley", 32.768

    def __init__(self, cont=3, cat=5, levels=7, scale=None, perm="seed", perm_seed=0, rng=None,
                 layout="cat_first", transform=None, a=20.0, b=0.2, c=2 * np.pi):
        self.a, self.b, self.c = a, b, c
        super().__init__(cont, cat, levels, scale, perm, perm_seed, rng, layout, transform)

    def _optimum(self, d):
        return np.zeros(d)

    def _f(self, U):
        d = U.shape[1]
        return (-self.a * np.exp(-self.b * np.sqrt((U ** 2).sum(1) / d))
                - np.exp(np.cos(self.c * U).sum(1) / d) + self.a + np.e)


@register("problem", "Levy")
class Levy(MixedFunction):
    """Levy (standard domain [-10,10]^d, optimum 0 at x = 1); any d >= 2."""
    NAME, DEFAULT_SCALE = "Levy", 10.0

    def _check_dim(self, d):
        if d < 2:
            raise ValueError(f"Levy needs cont + cat >= 2, got {d}")

    def _optimum(self, d):
        return np.ones(d)

    def _f(self, U):
        w = 1.0 + (U - 1.0) / 4.0
        return (np.sin(np.pi * w[:, 0]) ** 2
                + ((w[:, :-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:, :-1] + 1) ** 2)).sum(1)
                + (w[:, -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[:, -1]) ** 2))


@register("problem", "Rosenbrock")
class Rosenbrock(MixedFunction):
    """Rosenbrock (standard domain [-5,10]^d, optimum 0 at x = 1); any d >= 2.  Raw values span ~6 orders of
    magnitude, hence log1p by default."""
    NAME, DEFAULT_SCALE, DEFAULT_TRANSFORM = "Rosenbrock", 7.5, "log1p"

    def _check_dim(self, d):
        if d < 2:
            raise ValueError(f"Rosenbrock needs cont + cat >= 2, got {d}")

    def _optimum(self, d):
        return np.ones(d)

    def _f(self, U):
        return (100.0 * (U[:, 1:] - U[:, :-1] ** 2) ** 2 + (U[:, :-1] - 1.0) ** 2).sum(1)


@register("problem", "Branin")
class Branin(MixedFunction):
    """Branin, exactly 2 variables (standard domain x1 in [-5,10], x2 in [0,15]).  The window is centred at the
    global minimum (pi, 2.275), f* = 0.397887...; a second global minimum (9.425, 2.475) lies inside the window
    (but off the grid), the third one (-pi, 12.275) outside."""
    NAME, DEFAULT_SCALE = "Branin", 7.5

    def _check_dim(self, d):
        if d != 2:
            raise ValueError(f"Branin has exactly 2 variables (cont + cat = 2, e.g. --cont 1 --cat 1), got {d}")

    def _optimum(self, d):
        return np.array([np.pi, 2.275])

    def _f(self, U):
        x1, x2 = U[:, 0], U[:, 1]
        b, c, t = 5.1 / (4 * np.pi ** 2), 5 / np.pi, 1 / (8 * np.pi)
        return (x2 - b * x1 ** 2 + c * x1 - 6.0) ** 2 + 10 * (1 - t) * np.cos(x1) + 10.0


_HART_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
_HART = {
    3: dict(A=np.array([[3, 10, 30], [.1, 10, 35], [3, 10, 30], [.1, 10, 35]], float),
            P=1e-4 * np.array([[3689, 1170, 2673], [4699, 4387, 7470], [1091, 8732, 5547], [381, 5743, 8828]], float),
            opt=np.array([0.1145888779, 0.5556488864, 0.8525469769])),          # f* = -3.8627797873
    6: dict(A=np.array([[10, 3, 17, 3.5, 1.7, 8], [.05, 10, 17, .1, 8, 14],
                        [3, 3.5, 1.7, 10, 17, 8], [17, 8, .05, 10, .1, 14]], float),
            P=1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                               [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]], float),
            opt=np.array([0.2016895092, 0.1500106888, 0.4768739724, 0.2753324283, 0.3116516116, 0.6573005294])),
}                                                                                # f* = -3.3223680114


@register("problem", "Hartmann")
class Hartmann(MixedFunction):
    """Hartmann-3 or Hartmann-6 (cont + cat = 3 or 6; standard domain [0,1]^d, window width 1 centred at the
    optimum, which gives nearly the same value distribution as the unit cube)."""
    NAME, DEFAULT_SCALE = "Hartmann", 0.5

    def _check_dim(self, d):
        if d not in _HART:
            raise ValueError(f"Hartmann needs cont + cat = 3 or 6 (e.g. --cont 3 --cat 3), got {d}")

    def _optimum(self, d):
        return _HART[d]["opt"].copy()

    def _f(self, U):
        h = _HART[U.shape[1]]
        return -(_HART_ALPHA * np.exp(-(h["A"][None] * (U[:, None, :] - h["P"][None]) ** 2).sum(-1))).sum(1)


@register("problem", "Rastrigin")
class Rastrigin(MixedFunction):
    """Rastrigin (standard domain [-5.12, 5.12]^d, optimum 0 at the origin = window centre, so identical to the
    standard domain).  Note: with L = 11 the level spacing (1.024) is almost one period of the cosine, so the
    cosine term barely varies across the levels of a categorical variable."""
    NAME, DEFAULT_SCALE = "Rastrigin", 5.12

    def _optimum(self, d):
        return np.zeros(d)

    def _f(self, U):
        return 10.0 * U.shape[1] + (U ** 2 - 10.0 * np.cos(2 * np.pi * U)).sum(1)


@register("problem", "Powell")
class Powell(MixedFunction):
    """Powell singular function (standard domain [-4, 5]^d, optimum 0 at the origin); cont + cat must be a
    multiple of 4.  Ill-conditioned (quartic terms) with a wide value range, hence log1p by default."""
    NAME, DEFAULT_SCALE, DEFAULT_TRANSFORM = "Powell", 4.5, "log1p"

    def _check_dim(self, d):
        if d < 4 or d % 4:
            raise ValueError(f"Powell needs cont + cat to be a multiple of 4 (e.g. 3+5 = 8), got {d}")

    def _optimum(self, d):
        return np.zeros(d)

    def _f(self, U):
        a, b, c, e = U[:, 0::4], U[:, 1::4], U[:, 2::4], U[:, 3::4]
        return ((a + 10 * b) ** 2 + 5 * (c - e) ** 2 + (b - 2 * c) ** 4 + 10 * (a - e) ** 4).sum(1)


@register("problem", "DixonPrice")
class DixonPrice(MixedFunction):
    """Dixon-Price (standard domain [-10, 10]^d, optimum 0 at x_i = 2^(-(2^i - 2)/2^i), i.e. a different value in
    every coordinate).  Weights grow with the coordinate index, so ``layout`` matters.  Wide value range -> log1p."""
    NAME, DEFAULT_SCALE, DEFAULT_TRANSFORM = "DixonPrice", 10.0, "log1p"

    def _check_dim(self, d):
        if d < 2:
            raise ValueError(f"DixonPrice needs cont + cat >= 2, got {d}")

    def _optimum(self, d):
        return np.array([2.0 ** (-(2.0 ** i - 2.0) / 2.0 ** i) for i in range(1, d + 1)])

    def _f(self, U):
        i = np.arange(2, U.shape[1] + 1)
        return (U[:, 0] - 1.0) ** 2 + (i * (2.0 * U[:, 1:] ** 2 - U[:, :-1]) ** 2).sum(1)


@lru_cache(maxsize=None)
def _michalewicz_optimum(d: int, m: int = 10) -> tuple:
    """Michalewicz is separable: the global optimum is the per-coordinate 1-D minimum of
    g_i(x) = -sin(x) sin(i x^2 / pi)^(2m) on [0, pi] (grid search + bounded refinement)."""
    xs = np.linspace(0.0, np.pi, 20001)
    out = []
    for i in range(1, d + 1):
        g = lambda x, i=i: -(np.sin(x) * np.sin(i * x ** 2 / np.pi) ** (2 * m))
        j = int(np.argmin(g(xs)))
        r = minimize_scalar(g, bounds=(xs[max(j - 2, 0)], xs[min(j + 2, len(xs) - 1)]), method="bounded",
                            options=dict(xatol=1e-12))
        out.append(float(r.x))
    return tuple(out)


@register("problem", "Michalewicz")
class Michalewicz(MixedFunction):
    """Michalewicz, m = 10 (standard domain [0, pi]^d, window width pi centred at the optimum; parts of the window
    lie outside [0, pi], where the terms are >= 0).  The optimum has no closed form but is exact because the
    function is separable.  Separable => coordinate-wise search is favoured; coordinate i has frequency i, so
    ``layout`` matters."""
    NAME, DEFAULT_SCALE = "Michalewicz", float(np.pi / 2)

    def _check_dim(self, d):
        if d < 1:
            raise ValueError("Michalewicz needs cont + cat >= 1")

    def _optimum(self, d):
        return np.array(_michalewicz_optimum(d))

    def _f(self, U):
        i = np.arange(1, U.shape[1] + 1)
        return -(np.sin(U) * np.sin(i * U ** 2 / np.pi) ** 20).sum(1)


@register("problem", "StyblinskiTang")
class StyblinskiTang(MixedFunction):
    """Styblinski-Tang (standard domain [-5, 5]^d; per coordinate a global minimum at -2.9035 and a second minimum
    at +2.7468).  The optimum is 0.29 of the width off-centre, so a window of the standard width (h = 5) would cut
    the second minimum off; the default h = 6.5 (window [-9.40, 3.60]) keeps it.  Deviates from the standard
    domain by construction."""
    NAME, DEFAULT_SCALE = "StyblinskiTang", 6.5

    def _optimum(self, d):
        return np.full(d, -2.9035340278)

    def _f(self, U):
        return 0.5 * (U ** 4 - 16.0 * U ** 2 + 5.0 * U).sum(1)


# ---- CoCaBO's Func-2C / Func-3C: the categories select which functions are added up ----------------------------
def _ros(U):
    return (100.0 * (U[:, 1] - U[:, 0] ** 2) ** 2 + (U[:, 0] - 1.0) ** 2) / 300.0


def _cam(U):
    a, b = U[:, 0], U[:, 1]
    return ((4.0 - 2.1 * a ** 2 + a ** 4 / 3.0) * a ** 2 + a * b + (-4.0 + 4.0 * b ** 2) * b ** 2) / 10.0


def _bea(U):
    a, b = U[:, 0], U[:, 1]
    return ((1.5 - a + a * b) ** 2 + (2.25 - a + a * b ** 2) ** 2 + (2.625 - a + a * b ** 3) ** 2) / 50.0


# per categorical variable: the options, each a (weight, function) term
_FUNC_TERMS = [
    [(1, _ros), (1, _cam), (1, _bea)],
    [(1, _ros), (1, _cam), (1, _bea), (1, _bea), (1, _bea)],           # three identical options, as in the paper
    [(5, _cam), (2, _ros), (2, _bea), (3, _bea)],
]


def _func_c_value(options, U):
    return sum(w * f(U) for w, f in (_FUNC_TERMS[j][o] for j, o in enumerate(options)))


@lru_cache(maxsize=None)
def _func_c_optimum(n_cat: int):
    """(f*, options, u*): every combination of options is minimised over [-2,2]^2 (grid + local refinement)."""
    g = np.linspace(-2.0, 2.0, 201)
    G = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    best = (np.inf, None, None)
    for o in product(*[range(len(t)) for t in _FUNC_TERMS[:n_cat]]):
        for u0 in G[np.argsort(_func_c_value(o, G))[:3]]:
            r = minimize(lambda u: float(_func_c_value(o, u[None])[0]), u0, method="L-BFGS-B",
                         bounds=[(-2.0, 2.0)] * 2, options=dict(ftol=1e-15, gtol=1e-10))
            if r.fun < best[0] - 1e-12:
                best = (float(r.fun), o, tuple(float(v) for v in r.x))
    return best


class FuncC(Problem):
    """f(x, h) = sum_j term_j[h_j](u),  u = 4x - 2 in [-2,2]^2  (paper: x in [-1,1]^2, doubled inside the function).

    Same functions, scaling constants and options as the authors' code (github.com/rubinxin/CoCaBO_code), without its
    1e-6 observation noise.  Dimensions and levels are fixed; there is no window, scale, transform or layout.
    perm: "seed" (default) | "fixed" | "none" (authors' option order); shuffles the option labels only."""
    CONT, LEVELS, TITLE = 2, (), "?"

    def __init__(self, cont=None, cat=None, levels=None, perm="seed", perm_seed=0, rng=None):
        L = list(self.LEVELS)
        for key, got, want in (("cont", cont, self.CONT), ("cat", cat, len(L)), ("levels", levels, L)):
            if got is not None and (list(got) if isinstance(got, (list, tuple)) else got) != want:
                raise ValueError(f"{self.TITLE} has fixed variables (cont {self.CONT}, cat {len(L)}, levels {L}); "
                                 f"got {key}={got}. Leave cont / cat / levels out.")
        self.name, self.perm_mode = self.TITLE, perm
        self.space = SearchSpace(self.CONT, L)
        if perm == "none":
            self.perms = [np.arange(n) for n in L]
        elif perm in ("fixed", "seed"):
            r = np.random.default_rng(perm_seed) if perm == "fixed" else rng
            if r is None:
                raise ValueError("perm='seed' needs rng")
            self.perms = [r.permutation(n) for n in L]                     # label -> option
        else:
            raise ValueError(f"unknown perm mode {perm}")
        self.f_opt, self._opt_options, self._opt_u = _func_c_optimum(len(L))

    def __call__(self, X):
        C, H = self.space.split(X)
        U = 4.0 * C - 2.0
        y = np.zeros(len(U))
        for j, terms in enumerate(_FUNC_TERMS[: len(self.perms)]):
            opt = self.perms[j][H[:, j]]
            for o, (w, f) in enumerate(terms):
                m = opt == o
                if m.any():
                    y[m] += w * f(U[m])
        return y

    def optimum_x(self) -> np.ndarray:
        labels = [int(np.where(p == o)[0][0]) for p, o in zip(self.perms, self._opt_options)]
        return np.array([(u + 2.0) / 4.0 for u in self._opt_u] + labels, dtype=float)

    def info(self):
        return dict(function=self.name, perm_mode=self.perm_mode, perms=[p.tolist() for p in self.perms],
                    optimum_x=self.optimum_x().tolist(), f_opt=self.f_opt)


@register("problem", "Func2C")
class Func2C(FuncC):
    """2 continuous + 2 categorical variables with 3 and 5 options."""
    LEVELS, TITLE = (3, 5), "Func-2C"


@register("problem", "Func3C")
class Func3C(FuncC):
    """2 continuous + 3 categorical variables with 3, 5 and 4 options."""
    LEVELS, TITLE = (3, 5, 4), "Func-3C"


def fixed_dims(name: str) -> dict:
    """{cont, cat, levels} of problems whose variables cannot be chosen, else {}."""
    cls = _REGISTRY["problem"][name]
    return dict(cont=cls.CONT, cat=len(cls.LEVELS), levels=list(cls.LEVELS)) if issubclass(cls, FuncC) else {}


def problem_defaults(name: str) -> dict:
    """Defaults that are written into ExperimentConfig.problem (so config.json / folder name record them)."""
    if fixed_dims(name):
        return fixed_dims(name)
    cls = _REGISTRY["problem"][name]
    d = dict(scale=cls.DEFAULT_SCALE)
    if cls.DEFAULT_TRANSFORM != "none":
        d["transform"] = cls.DEFAULT_TRANSFORM
    return d
