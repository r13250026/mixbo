from __future__ import annotations

from dataclasses import dataclass, field, asdict

from .presets import PRESETS
from .problems import problem_defaults


class ConfigError(ValueError):
    """Invalid experiment settings (raised before any result folder is created)."""


@dataclass
class ExperimentConfig:
    # --- method (either a preset, or surrogate/acq/optimizer) ---
    preset: str | None = None            # "Casmo" | "BODi" | "CoCaBO"
    surrogate: str = "GP(O)"             # "GP(O)" | "GP(TO)" | "GP(Dict)" | "TabPFN"
    acq: str = "EI"
    optimizer: str = "HC"                # "HC" | "GA" | "SA"
    algorithm: str = "ModularBO"         # "ModularBO" | "CoCaBO"
    trust_region: bool = True
    # --- problem ---
    problem: dict = field(default_factory=lambda: dict(name="Ackley", cont=3, cat=5, levels=7))
    # --- shared experiment settings ---
    seeds: list = field(default_factory=lambda: [42, 43])
    n_init: int = 20
    budget: int = 200                    # total evaluations
    budget_includes_init: bool = True    # False -> budget BO iterations *after* the n_init points
    acq_evals: int = 1000                # acquisition evaluations per BO round (all optimisers)
    # --- overrides (use sparingly; they change the experiment) ---
    surrogate_kwargs: dict = field(default_factory=dict)
    optimizer_kwargs: dict = field(default_factory=dict)
    tr_kwargs: dict = field(default_factory=dict)
    tag: str = ""                        # extra folder suffix to separate otherwise-identical configs

    def resolve(self) -> "ExperimentConfig":
        self.problem = dict(self.problem)
        for k, v in problem_defaults(self.problem["name"]).items():   # recorded in config.json / folder name
            self.problem.setdefault(k, v)
        if self.preset:
            p = PRESETS[self.preset]
            for k in ("algorithm", "surrogate", "acq", "optimizer"):
                setattr(self, k, p[k] if p[k] is not None else getattr(self, k))
        return self

    @property
    def total_budget(self) -> int:
        return self.budget if self.budget_includes_init else self.budget + self.n_init

    def _surrogate_label(self) -> str:
        if self.surrogate != "TabPFN":
            return self.surrogate
        label = "TabPFN"
        if self.surrogate_kwargs.get("ei_mode", "bar") == "gaussian":
            label += "-gauss"
        enc = self.surrogate_kwargs.get("cat_encoding", "onehot")
        return label if enc == "onehot" else f"{label}-{enc}"

    def _tr_suffix(self) -> str:
        """Non-default TR hyper-parameters, e.g. 'fail_tol=8,succ_tol=3' ('' if none or TR is off)."""
        if not (self.trust_region and self.tr_kwargs):
            return ""
        return ",".join(f"{k}={v}" for k, v in sorted(self.tr_kwargs.items()))

    def _opt_suffix(self) -> str:
        """Non-default optimiser parameters, e.g. 'parallel=True' ('' if none or the optimiser is unused)."""
        algorithm = PRESETS[self.preset]["algorithm"] if self.preset else self.algorithm   # robust before resolve()
        if algorithm == "CoCaBO" or not self.optimizer_kwargs:
            return ""
        return ",".join(f"{k}={v}" for k, v in sorted(self.optimizer_kwargs.items()))

    def display_name(self) -> str:
        suf = f"[{self._tr_suffix()}]" if self._tr_suffix() else ""
        osuf = f"{{{self._opt_suffix()}}}" if self._opt_suffix() else ""
        if self.preset:
            native = PRESETS[self.preset]["tr_native"]
            if self.trust_region:
                return (self.preset if native else f"{self.preset}+TR") + osuf + suf
            return f"{self.preset}-noTR" + osuf
        return (f"{self._surrogate_label()}+{self.acq}+{self.optimizer}" + osuf
                + ("+TR" if self.trust_region else "") + suf)

    def method_tag(self) -> str:
        base = self.preset if self.preset else f"{self._surrogate_label()}__{self.acq}__{self.optimizer}"
        if self._opt_suffix():
            base += "-" + self._opt_suffix().replace("=", "").replace(",", "_")
        tr = f"tr{int(self.trust_region)}" + (f"-{self._tr_suffix().replace('=', '').replace(',', '_')}" if self._tr_suffix() else "")
        return f"{base}__{tr}" + (f"__{self.tag}" if self.tag else "")

    def problem_tag(self) -> str:
        p = dict(self.problem)
        name = p.pop("name")
        perm = p.pop("perm", "seed")
        layout = p.pop("layout", "cat_first")
        s = name + "_" + "_".join(f"{k}{v}" for k, v in p.items())
        return s + ("" if perm == "seed" else f"_perm-{perm}") + ("" if layout == "cat_first" else f"_layout-{layout}")

    def core_dict(self) -> dict:
        d = asdict(self)
        d.pop("seeds")
        return d
