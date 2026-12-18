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
                               actcond=False, config=None) -> None:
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
    cfg = {} if config is None else config

    def _get(key, default):
        value = cfg.get(key)
        return default if value is None else value

    target = _get("GSP_PREDICTION_TARGET", "delta_theta")
    kind = _get("GSP_OUTPUT_KIND", "delta_theta_1d")
    if target != "delta_theta" or kind != "delta_theta_1d":
        raise ValueError(
            f"{KEY}=previous_label is only defined for the delta_theta scalar head; got "
            f"GSP_PREDICTION_TARGET={target!r}, GSP_OUTPUT_KIND={kind!r}.")
    if _get("GSP_TARGET_SWITCH_TO", "") != "" and int(_get("GSP_TARGET_SWITCH_AT_EP", 0)) > 0:
        raise ValueError(
            f"{KEY}=previous_label is incompatible with a mid-run GSP target switch "
            "(GSP_TARGET_SWITCH_TO / GSP_TARGET_SWITCH_AT_EP).")
    if bool(_get("GSP_ZERO_OUT_SIGNAL", False)):
        raise ValueError(
            f"{KEY}=previous_label is incompatible with GSP_ZERO_OUT_SIGNAL "
            "(the actor's GSP slot is forced to zeros).")


def prediction_source_engaged_line(source):
    if source != "previous_label":
        return None
    return f"{KEY} = previous_label (ENGAGED: the actor's GSP column is the previous realised label)"


def apply_prediction_source(source, preds, label):
    if source == "head":
        return preds
    return np.full(preds.shape, float(label), dtype=preds.dtype)
