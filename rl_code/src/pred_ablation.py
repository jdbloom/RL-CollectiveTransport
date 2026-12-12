"""M2 — eval-time GSP prediction ablation (GSP_EVAL_ABLATE_PRED).

Main.py applies ``apply_pred_ablation`` once per step to the (R, K) array of
all robots' predictions, before it is spliced into each robot's actor state:

    none          identity (the SAME object; the default path stays bit-exact)
    zero          all zeros
    frozen_mean   mean of every EARLIER prediction this episode (``step_history``
                  pooled over steps and robots; the live step is excluded),
                  broadcast to every robot; with no earlier step it is zeros
                  (``applied_mode`` reports 'frozen_mean_empty')
    swap          a random derangement across robots: every robot receives
                  another robot's same-step prediction (needs R >= 2)
    time_shuffle  each robot receives its OWN prediction from a uniformly drawn
                  earlier step of this episode; with no earlier step it
                  receives zeros (``applied_mode`` reports 'time_shuffle_empty')

Only the actor's GSP input slot receives the ablated value; Main.py keeps the
un-ablated prediction for the head's prev-prediction input and neighbour
messages.
    noise         prediction + N(0, GSP_EVAL_ABLATE_NOISE_STD)

'shuffle' (a permutation of the K dims) was an identity no-op at K=1 and is
rejected; use 'swap' (across robots) or 'time_shuffle' (across steps).
"""

from __future__ import annotations

import numpy as np

MODES = ("none", "zero", "frozen_mean", "swap", "time_shuffle", "noise")
NOISE_STD_KEY = "GSP_EVAL_ABLATE_NOISE_STD"
HISTORY_MODES = ("frozen_mean", "time_shuffle")


def validate_ablation_config(mode: str, noise_std) -> None:
    if mode == "shuffle":
        raise ValueError(
            "GSP_EVAL_ABLATE_PRED='shuffle' permuted the K prediction dims and was "
            "an identity no-op at K=1; it is removed. Use 'swap' (derangement "
            "across robots) or 'time_shuffle' (earlier step, same robot).")
    if mode not in MODES:
        raise ValueError(
            f"Unknown GSP_EVAL_ABLATE_PRED mode {mode!r}; expected one of {MODES}.")
    if mode == "noise":
        if noise_std is None:
            raise ValueError(f"GSP_EVAL_ABLATE_PRED='noise' requires {NOISE_STD_KEY}.")
        if float(noise_std) < 0:
            raise ValueError(f"{NOISE_STD_KEY} must be >= 0, got {noise_std}.")


def applied_mode(mode: str, step_history) -> str:
    if mode in HISTORY_MODES and len(step_history) == 0:
        return f"{mode}_empty"
    return mode


def apply_pred_ablation(mode: str, preds: np.ndarray, rng, step_history,
                        noise_std=None) -> np.ndarray:
    if mode == "none":
        return preds
    validate_ablation_config(mode, noise_std)
    n_robots = preds.shape[0]
    if mode == "zero":
        return np.zeros_like(preds)
    if mode == "noise":
        return (preds + rng.normal(0.0, float(noise_std), size=preds.shape)).astype(preds.dtype)
    if mode == "swap":
        if n_robots < 2:
            raise ValueError(f"swap needs at least 2 robots, got {n_robots}.")
        perm = rng.permutation(n_robots)
        while (perm == np.arange(n_robots)).any():
            perm = rng.permutation(n_robots)
        return preds[perm].copy()
    if step_history is None:
        raise ValueError(f"mode {mode!r} requires step_history (T, R, K).")
    if len(step_history) == 0:
        return np.zeros_like(preds)
    if mode == "frozen_mean":
        mean = np.asarray(step_history, dtype=np.float64).mean(axis=(0, 1))
        return np.broadcast_to(mean, preds.shape).astype(preds.dtype)
    steps = rng.integers(0, len(step_history), size=n_robots)
    return np.asarray(step_history)[steps, np.arange(n_robots)].astype(preds.dtype)


class PredHistory:
    """Per-episode buffer of the un-ablated (R, K) predictions; ``array`` is (T, R, K)."""

    def __init__(self, n_robots: int, k: int) -> None:
        self._buf = np.empty((64, n_robots, k), dtype=np.float64)
        self._n = 0

    def append(self, preds: np.ndarray) -> None:
        if self._n == len(self._buf):
            self._buf = np.concatenate([self._buf, np.empty_like(self._buf)])
        self._buf[self._n] = preds
        self._n += 1

    @property
    def array(self) -> np.ndarray:
        return self._buf[:self._n]

    def __len__(self) -> int:
        return self._n
