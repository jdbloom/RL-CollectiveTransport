"""GSP_PREDICTION_SOURCE: which value the actor receives in its GSP column.

head            the GSP head's prediction (default, unchanged path).
previous_label  the previous step's realised label, clip(100*wrap_rad(
                theta_t - theta_{t-1}), -1, 1), no exploration noise. The head
                keeps training; its output is not consumed by the actor.
"""

from __future__ import annotations

import numpy as np

SOURCES = ("head", "previous_label")
KEY = "GSP_PREDICTION_SOURCE"


def resolve_prediction_source(config) -> str:
    value = config.get(KEY)
    source = "head" if value is None else value
    if source not in SOURCES:
        raise ValueError(f"Unknown {KEY} {source!r}; expected one of {SOURCES}.")
    return source


def validate_prediction_source(source, gsp_enabled, k, e2e=False, jepa=False,
                               actcond=False) -> None:
    if source != "previous_label":
        return
    if not gsp_enabled:
        raise ValueError(f"{KEY}=previous_label requires a GSP head, but this config has no GSP head.")
    if k != 1:
        raise ValueError(f"{KEY}=previous_label needs a scalar head output (K=1), got K={k}.")
    if e2e or jepa or actcond:
        raise ValueError(
            f"{KEY}=previous_label is incompatible with GSP_E2E_ENABLED, "
            "GSP_JEPA_ENABLED and GSP_ACTION_CONDITIONED.")


def engaged_line(source):
    if source != "previous_label":
        return None
    return f"{KEY} = previous_label (ENGAGED: actor column 31 is the previous realised label)"


def apply_prediction_source(source, preds, label):
    if source == "head":
        return preds
    return np.full(preds.shape, float(label), dtype=preds.dtype)
