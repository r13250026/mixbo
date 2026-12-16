from __future__ import annotations

from dataclasses import dataclass, field, asdict

from .presets import PRESETS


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
        if self.problem.get("name") == "Ackley":
            self.problem.setdefault("scale", 32.768)   # recorded in config.json and in the folder name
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

    def display_name(self) -> str:
        if self.preset:
            native = PRESETS[self.preset]["tr_native"]
            if self.trust_region:
                return self.preset if native else f"{self.preset}+TR"
            return f"{self.preset}-noTR"
        return f"{self._surrogate_label()}+{self.acq}+{self.optimizer}" + ("+TR" if self.trust_region else "")

    def method_tag(self) -> str:
        base = self.preset if self.preset else f"{self._surrogate_label()}__{self.acq}__{self.optimizer}"
        return f"{base}__tr{int(self.trust_region)}" + (f"__{self.tag}" if self.tag else "")

    def problem_tag(self) -> str:
        p = dict(self.problem)
        name = p.pop("name")
        perm = p.pop("perm", "seed")
        s = name + "_" + "_".join(f"{k}{v}" for k, v in p.items())
        return s + ("" if perm == "seed" else f"_perm-{perm}")

    def core_dict(self) -> dict:
        d = asdict(self)
        d.pop("seeds")
        return d
