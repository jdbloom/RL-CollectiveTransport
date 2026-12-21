from pathlib import Path

import pytest
import yaml

CERT = Path(__file__).resolve().parents[2] / "cert"
LEARNER = {"LR": 3e-05, "REPLACE_TARGET_COUNTER": 20000}
MODES = ["zeros", "oracle", "shuffled"]


@pytest.mark.parametrize("mode", MODES)
def test_gap_config_is_zero_base_plus_learner_setting_plus_mode(mode):
    base = yaml.safe_load((CERT / "base_gate_full_obs_zero.yml").read_text())
    arm = yaml.safe_load((CERT / "gap" / f"gap_{mode}.yml").read_text())
    expected = dict(base)
    expected.update(LEARNER)
    expected["ORACLE_STATE_MODE"] = mode
    assert arm == expected
    assert arm["GSP_ZERO_OUT_SIGNAL"] is True
    assert arm["GSP_PREDICTION_DETERMINISTIC"] is True


def test_learner_setting_matches_screen_arm_f8():
    base = yaml.safe_load((CERT / "base_gate_full_obs.yml").read_text())
    f8 = yaml.safe_load((CERT / "screen" / "f8_lr3e5_sync20000.yml").read_text())
    assert {k: v for k, v in f8.items() if base.get(k) != v} == LEARNER


def test_every_gap_file_is_listed():
    assert sorted(p.stem for p in (CERT / "gap").glob("*.yml")) == sorted(f"gap_{m}" for m in MODES)


@pytest.mark.parametrize("mode", MODES)
def test_numeric_keys_are_numbers(mode):
    arm = yaml.safe_load((CERT / "gap" / f"gap_{mode}.yml").read_text())
    assert isinstance(arm["LR"], float)
    assert isinstance(arm["REPLACE_TARGET_COUNTER"], int)
