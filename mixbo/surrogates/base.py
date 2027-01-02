from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Surrogate(ABC):
    """Takes raw X ([cont | cat idx]); all encoding/embedding lives inside the surrogate."""

    def __init__(self, space, rng: np.random.Generator, **kw):
        self.space, self.rng = space, rng

    @classmethod
    def resolve_device(cls, **kw) -> str:
        """Device this surrogate runs on for the given options ("cpu", "mps", "cuda:0")."""
        return "cpu"

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, n_ref: int | None = None):
        """n_ref: number of initial points of the current window; only used by GPs with standardize="init"."""

    @abstractmethod
    def predict(self, X: np.ndarray):
        """-> (mean, std) of the latent function, original y scale."""

    def expected_improvement(self, X, y_best: float):
        """Optional exact EI (minimisation). Return None to let the EI acquisition use the Gaussian
        formula on predict()'s (mean, std)."""
        return None

    def info(self) -> dict:
        """Facts about the fitted model that are stored in the seed file (e.g. which TabPFN weights were loaded)."""
        return {}

    def step_info(self) -> dict:
        """Facts about the latest fit that are stored with every BO step (GPs: the fitted hyper-parameters)."""
        return {}

    @staticmethod
    def _standardiser(y, n_ref):
        ref = y[:n_ref] if n_ref else y
        mu = float(np.mean(ref))
        sd = float(np.std(ref)) if len(ref) > 1 else 1.0
        return mu, (sd if sd > 1e-8 else 1.0)
