import pathlib
import re

import numpy as np
import pytest
import yaml

from src.env import calculate_gsp_reward
from src.pred_ablation import PredHistory, apply_pred_ablation
from src.pred_source import (
    apply_prediction_source,
    prediction_source_engaged_line,
    resolve_prediction_source,
    validate_prediction_source,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
MAIN_PY = ROOT / "rl_code" / "Main.py"
CERT = ROOT / "cert"
R = 4


def test_default_is_head_and_only_none_degrades():
    assert resolve_prediction_source({}) == "head"
    assert resolve_prediction_source({"GSP_PREDICTION_SOURCE": None}) == "head"
    assert resolve_prediction_source({"GSP_PREDICTION_SOURCE": "previous_label"}) == "previous_label"


@pytest.mark.parametrize("bad", ["", "label", "Head", 0, False])
def test_unknown_value_raises(bad):
    with pytest.raises(ValueError, match="GSP_PREDICTION_SOURCE"):
        resolve_prediction_source({"GSP_PREDICTION_SOURCE": bad})


def test_head_source_returns_same_object_unchanged():
    preds = np.array([[0.3], [-0.7], [1.1], [4.2]])
    assert apply_prediction_source("head", preds, 0.9) is preds


def test_previous_label_without_gsp_head_raises():
    with pytest.raises(ValueError, match="no GSP head"):
        validate_prediction_source("previous_label", gsp_enabled=False, k=1)


@pytest.mark.parametrize("kw", [{"k": 3}, {"e2e": True}, {"jepa": True}, {"actcond": True}])
def test_previous_label_incompatible_levers_raise(kw):
    args = dict(gsp_enabled=True, k=1, e2e=False, jepa=False, actcond=False)
    args.update(kw)
    with pytest.raises(ValueError, match="GSP_PREDICTION_SOURCE"):
        validate_prediction_source("previous_label", **args)


def test_head_source_never_raises_even_without_head():
    validate_prediction_source("head", gsp_enabled=False, k=1)


def test_engaged_line_text():
    assert prediction_source_engaged_line("previous_label") == (
        "GSP_PREDICTION_SOURCE = previous_label "
        "(ENGAGED: the actor's GSP column is the previous realised label)")
    assert prediction_source_engaged_line("head") is None


def _episode(thetas_deg, head_out, source):
    next_heading = np.zeros((R, 1))
    consumed = [next_heading.copy()]
    for t in range(1, len(thetas_deg)):
        _, label, _, _ = calculate_gsp_reward(
            True, thetas_deg[t - 1], thetas_deg[t], next_heading, R)
        raw = np.full((R, 1), head_out[t])
        next_heading = apply_prediction_source(source, raw, label)
        consumed.append(next_heading.copy())
    return consumed


THETAS = [10.0, 10.2, 10.1, 359.9, 0.3, 0.3]


def test_previous_label_equals_realised_label_and_zero_at_step0():
    out = _episode(THETAS, [9.0] * len(THETAS), "previous_label")
    assert (out[0] == 0).all()
    for t in range(1, len(THETAS)):
        d = (THETAS[t] - THETAS[t - 1] + 180.0) % 360.0 - 180.0
        expected = np.clip(100 * np.radians(d), -1, 1)
        np.testing.assert_allclose(out[t], np.full((R, 1), expected))


def test_head_source_episode_returns_head_values():
    head = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    out = _episode(THETAS, head, "head")
    for t in range(1, len(THETAS)):
        np.testing.assert_array_equal(out[t], np.full((R, 1), head[t]))


def test_substitution_adds_no_noise_and_ignores_head_output():
    a = _episode(THETAS, [0.0] * 6, "previous_label")
    b = _episode(THETAS, np.random.default_rng(1).normal(size=6) * 50, "previous_label")
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_ablation_applies_on_top_of_substituted_value():
    sub = apply_prediction_source("previous_label", np.full((R, 1), 7.0), 0.4)
    rng = np.random.default_rng(0)
    np.testing.assert_array_equal(apply_pred_ablation("zero", sub, rng, None), np.zeros((R, 1)))
    hist = PredHistory(R, 1)
    hist.append(sub)
    other = apply_prediction_source("previous_label", np.full((R, 1), 7.0), -0.2)
    out = apply_pred_ablation("time_shuffle", other, rng, hist.array)
    np.testing.assert_allclose(out, np.full((R, 1), 0.4))


def test_main_wiring_order_and_consumption_boundary():
    text = MAIN_PY.read_text()
    raw = text.index("_raw_heading_gsp[:] = next_heading_gsp")
    sub = text.index("next_heading_gsp[:] = apply_prediction_source(", raw)
    abl = text.index("next_heading_gsp[:], _pred_ablation_applied = _ablate_step(", raw)
    assert raw < sub < abl
    assert "validate_prediction_source(" in text and "prediction_source_engaged_line(" in text


def test_main_resets_prediction_to_zero_at_episode_start():
    text = MAIN_PY.read_text()
    assert "next_heading_gsp = np.zeros((Utility.params['num_robots'], _gsp_K))" in text


def test_cert_persist_config_differs_from_det_by_one_key():
    det = yaml.safe_load((CERT / "base_gate_full_obs_det.yml").read_text())
    persist = yaml.safe_load((CERT / "base_gate_full_obs_persist.yml").read_text())
    assert persist.pop("GSP_PREDICTION_SOURCE") == "previous_label"
    assert "GSP_PREDICTION_SOURCE" not in det
    assert persist == det


def _ok_args(**cfg):
    return dict(gsp_enabled=True, k=1, config=cfg)


@pytest.mark.parametrize("cfg", [
    {"GSP_PREDICTION_TARGET": "delta_theta_traj"},
    {"GSP_OUTPUT_KIND": "cyl_kinematics_3d"},
    {"GSP_TARGET_SWITCH_TO": "future_prox", "GSP_TARGET_SWITCH_AT_EP": 5},
    {"GSP_ZERO_OUT_SIGNAL": True},
])
def test_previous_label_rejects_non_delta_theta_switch_and_zero_out(cfg):
    with pytest.raises(ValueError, match="GSP_PREDICTION_SOURCE"):
        validate_prediction_source("previous_label", **_ok_args(**cfg))


def test_explicit_delta_theta_values_and_absent_switch_pass():
    validate_prediction_source("previous_label", **_ok_args(
        GSP_PREDICTION_TARGET="delta_theta", GSP_OUTPUT_KIND="delta_theta_1d",
        GSP_TARGET_SWITCH_TO=None, GSP_TARGET_SWITCH_AT_EP=None,
        GSP_ZERO_OUT_SIGNAL=False))


def test_cert_persist_config_passes_validation():
    persist = yaml.safe_load((CERT / "base_gate_full_obs_persist.yml").read_text())
    validate_prediction_source(
        resolve_prediction_source(persist), bool(persist.get("GSP")),
        int(persist["GSP_OUTPUT_SIZE"]), e2e=bool(persist.get("GSP_E2E_ENABLED")),
        jepa=bool(persist.get("GSP_JEPA_ENABLED", False)),
        actcond=bool(persist.get("GSP_ACTION_CONDITIONED", False)), config=persist)


def test_main_imports_bind_each_name_once():
    import ast
    from collections import Counter
    from pathlib import Path

    tree = ast.parse((Path(__file__).resolve().parents[2] / "rl_code" / "Main.py").read_text())
    names = Counter(
        (alias.asname or alias.name).split(".")[0]
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    )
    assert {n: c for n, c in names.items() if c > 1} == {}
