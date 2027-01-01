from __future__ import annotations

import numbers
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

from .problems import fixed_dims, problem_defaults
from .registry import canonical, class_params, get_class
from .trust_region import TrustRegion


class ConfigError(ValueError):
    """Invalid experiment settings (raised before any result folder is created)."""


def parse_seeds(x) -> list:
    """list | int | "1-20" | "1-5,10" | {"start": 1, "count": 20}  ->  list of ints (ranges include both ends)."""
    if x is None:
        return list(range(1, 21))
    if isinstance(x, numbers.Integral) and not isinstance(x, bool):
        return [int(x)]
    if isinstance(x, dict):
        return list(range(int(x["start"]), int(x["start"]) + int(x["count"])))
    if isinstance(x, str):
        out = []
        for part in x.replace(" ", "").split(","):
            if not part:
                continue
            if "-" in part[1:]:
                a, b = part.split("-", 1)
                a, b = int(a), int(b)
                if b < a:
                    raise ValueError(f"bad seed range '{part}'")
                out += list(range(a, b + 1))
            else:
                out.append(int(part))
        return out
    return [int(v) for v in x]


def _fmt(v) -> str:
    return format(v, "g") if isinstance(v, float) else str(v)


def _non_default(kind: str, name: str, kwargs: dict) -> list:
    """kwargs that differ from the class defaults, sorted (so that defaults never show up in names)."""
    try:
        defaults = class_params(get_class(kind, name))
    except KeyError:
        defaults = {}
    return [(k, v) for k, v in sorted(kwargs.items()) if k not in defaults or defaults[k] != v]


def _folder(items) -> str:
    return "_".join(f"{k}{_fmt(v)}" for k, v in items)


def _label(items) -> str:
    return ",".join(f"{k}={_fmt(v)}" for k, v in items)


def problem_label(name: str) -> str:
    return getattr(get_class("problem", name), "TITLE", name)             # Func2C -> Func-2C


@dataclass
class ExperimentConfig:
    # --- method ---
    surrogate: str = "GP-Trans"          # "GP-Over" | "GP-Trans" | "GP-Dict" | "TabPFN"
    acq: str = "EI"
    optimizer: str = "HC"                # "HC" (lock-step, adaptive sigma) | "HC-seq" | "GA" | "SA" | "SRS"
    algorithm: str = "ModularBO"         # "ModularBO" (surrogate x acq x optimizer) | "CoCaBO" | "Random"
    trust_region: bool = False
    # --- problem ---
    problem: dict = field(default_factory=lambda: dict(name="Ackley", cont=3, cat=5, levels=11))
    # --- shared experiment settings ---
    seeds: Any = field(default_factory=lambda: list(range(1, 21)))      # also "1-20", "1-5,10", {"start":1,"count":20}
    n_init: int = 20
    budget: int = 220                    # total evaluations: 20 initial points + 200 BO steps
    budget_includes_init: bool = True    # False -> budget BO iterations *after* the n_init points
    acq_evals: int = 2000                # cap on acquisition evaluations per BO round (all methods)
    # --- overrides (non-default values appear in the folder name) ---
    surrogate_kwargs: dict = field(default_factory=dict)
    optimizer_kwargs: dict = field(default_factory=dict)
    tr_kwargs: dict = field(default_factory=dict)
    tag: str = ""                        # extra folder suffix
    label: Optional[str] = None          # legend / report name only (does not change folders)

    def __post_init__(self):
        self.seeds = parse_seeds(self.seeds)

    def resolve(self) -> "ExperimentConfig":
        self.problem = dict(self.problem)
        for k, v in problem_defaults(self.problem["name"]).items():       # recorded in config.json
            self.problem.setdefault(k, v)
        self.surrogate = canonical("surrogate", self.surrogate)
        if self.algorithm == "CoCaBO":
            self.surrogate = "GP-Over"
        if self.algorithm == "Random":
            self.trust_region = False
        return self

    @property
    def total_budget(self) -> int:
        return self.budget if self.budget_includes_init else self.budget + self.n_init

    # ---- names ----------------------------------------------------------------------------------
    def _surrogate_parts(self):
        name = canonical("surrogate", self.surrogate)
        kw = dict(self.surrogate_kwargs)
        label = name
        if name == "TabPFN":
            enc = kw.pop("cat_encoding", "native")
            gauss = kw.pop("ei_mode", "bar") == "gaussian"
            label = "TabPFN" + ("" if enc == "native" else f"-{enc}") + ("-gauss" if gauss else "")
        return label, _non_default("surrogate", name, kw)

    def _optimizer_parts(self):
        name = canonical("optimizer", self.optimizer)
        return name, _non_default("optimizer", name, self.optimizer_kwargs)

    def _tr_items(self):
        defaults = class_params(TrustRegion)
        return [(k, v) for k, v in sorted(self.tr_kwargs.items()) if k not in defaults or defaults[k] != v] \
            if self.trust_region else []

    def method_tag(self) -> str:
        if self.algorithm == "Random":
            return "Random" + (f"__{self.tag}" if self.tag else "")
        if self.algorithm == "CoCaBO":
            base = "CoCaBO"
        else:
            sl, sk = self._surrogate_parts()
            ol, ok = self._optimizer_parts()
            base = (f"{sl}{'-' + _folder(sk) if sk else ''}__{self.acq}__{ol}{'-' + _folder(ok) if ok else ''}")
        tr = ""
        if self.trust_region:
            items = self._tr_items()
            tr = "__tr" + (f"-{_folder(items)}" if items else "")
        return base + tr + (f"__{self.tag}" if self.tag else "")

    def display_name(self) -> str:
        """Legend / report label, e.g. 'GP-Trans+HC+EI', 'GP-Trans+HC+EI+TR[fail_tol=8]', 'CoCaBO', 'Random'."""
        if self.label:
            return self.label
        tr = ""
        if self.trust_region and self.algorithm != "Random":
            items = self._tr_items()
            tr = "+TR" + (f"[{_label(items)}]" if items else "")
        if self.algorithm == "Random":
            return "Random"
        if self.algorithm == "CoCaBO":
            return "CoCaBO" + tr
        sl, sk = self._surrogate_parts()
        ol, ok = self._optimizer_parts()
        return f"{sl}{'{' + _label(sk) + '}' if sk else ''}+{ol}{'{' + _label(ok) + '}' if ok else ''}+{self.acq}" + tr

    def problem_title(self, style="long") -> str:
        """For figures: 'Ackley (8D: 3 cont. + 5 cat.)'; short: 'Ackley (c3k5)'.  Non-default scale etc. are appended."""
        p = self.problem
        c, k = int(p.get("cont", 0)), int(p.get("cat", 0))
        dims = f"c{c}k{k}" if style == "short" else \
            f"{c + k}D: " + " + ".join(t for t in (f"{c} cont." if c else "", f"{k} cat." if k else "") if t)
        d = {"perm": "seed", "layout": "cat_first", "transform": "none", **problem_defaults(p["name"])}
        extra = [f"{q} {_fmt(p[q])}" for q in ("scale", "transform", "perm", "layout") if q in p and p[q] != d.get(q)]
        return f"{problem_label(p['name'])} ({', '.join([dims] + extra)})"

    def short_name(self) -> str:
        """Legend label when optimizer, acquisition and TR are the same for all methods: just the surrogate."""
        if self.label or self.algorithm != "ModularBO":
            return self.display_name()
        sl, sk = self._surrogate_parts()
        return sl + ("{" + _label(sk) + "}" if sk else "")

    def search_name(self) -> str:
        """The part that short_name() leaves out, e.g. 'HC+EI' or 'HC+EI+TR'."""
        return self.display_name()[len(self.short_name()) + 1:] if self.algorithm == "ModularBO" and not self.label else ""

    def problem_tag(self) -> str:
        """Problem folder; values equal to the defaults are omitted (Ackley_cont3_cat5_levels11)."""
        p = dict(self.problem)
        name = p.pop("name")
        d = problem_defaults(name)
        for k in fixed_dims(name):                                        # Func2C: nothing to choose -> folder "Func2C"
            p.pop(k, None)
        if "scale" in p and p["scale"] == d.get("scale"):
            p.pop("scale")
        if p.get("transform", d.get("transform", "none")) == d.get("transform", "none"):
            p.pop("transform", None)
        perm = p.pop("perm", "seed")
        layout = p.pop("layout", "cat_first")
        s = "_".join([name] + [f"{k}{_fmt(v)}" for k, v in p.items()])
        return s + ("" if perm == "seed" else f"_perm-{perm}") + ("" if layout == "cat_first" else f"_layout-{layout}")

    def core_dict(self) -> dict:
        d = asdict(self)
        d.pop("seeds")
        d.pop("label")
        return d
