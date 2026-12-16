from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.stats import norm

from .registry import register


class Acquisition(ABC):
    @abstractmethod
    def update(self, surrogate, y_best: float): ...

    @abstractmethod
    def __call__(self, X: np.ndarray) -> np.ndarray:
        """Vectorised; larger is better."""


@register("acquisition", "EI")
class ExpectedImprovement(Acquisition):
    """EI for minimisation, from surrogate mean/std."""

    def update(self, surrogate, y_best):
        self.surrogate, self.y_best = surrogate, float(y_best)

    def __call__(self, X):
        mu, sd = self.surrogate.predict(X)
        sd = np.maximum(sd, 1e-9)
        z = (self.y_best - mu) / sd
        return sd * (z * norm.cdf(z) + norm.pdf(z))
