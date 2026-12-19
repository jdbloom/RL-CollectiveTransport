"""PROGRESS_SHAPING_COEF: potential-based progress shaping, Phi = -k * distance_to_goal.

Each step every robot's raw reward gains F = k * (d_prev - GAMMA * d_new), with d the
object-centre-to-goal distance in metres. Absent, None or 0.0 is off.
"""

from __future__ import annotations

import math

KEY = "PROGRESS_SHAPING_COEF"


def resolve_progress_shaping_coef(config) -> float:
    value = config.get(KEY)
    return 0.0 if value is None else float(value)


def validate_progress_shaping(k, gamma) -> None:
    if not math.isfinite(k):
        raise ValueError(f"{KEY} must be finite, got {k}.")
    if k < 0.0:
        raise ValueError(f"{KEY} must be >= 0, got {k}.")
    if k == 0.0:
        return
    if gamma is None:
        raise ValueError(f"{KEY}={k} requires GAMMA in the config.")
    if not math.isfinite(gamma):
        raise ValueError(f"{KEY}={k} requires a finite GAMMA, got {gamma}.")


def progress_shaping_engaged_line(k):
    if k == 0.0:
        return None
    return f"{KEY} = {k} (ENGAGED: reward += k*(d_prev - GAMMA*d_new), Phi=-k*distance_to_goal)"


class ProgressShaping:
    def __init__(self, k, gamma):
        self.k = k
        self.gamma = gamma
        self.enabled = k != 0.0
        self._d_prev = None

    def reset(self) -> None:
        self._d_prev = None

    def step(self, d_new) -> float:
        if not self.enabled:
            return 0.0
        d_new = float(d_new)
        d_prev = self._d_prev
        self._d_prev = d_new
        if d_prev is None:
            return 0.0
        return self.k * (d_prev - self.gamma * d_new)


def build_progress_shaping(config) -> ProgressShaping:
    k = resolve_progress_shaping_coef(config)
    gamma = config.get("GAMMA")
    validate_progress_shaping(k, None if gamma is None else float(gamma))
    return ProgressShaping(k, 0.0 if gamma is None else float(gamma))
