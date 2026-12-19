from pathlib import Path

import pytest
import yaml

CERT = Path(__file__).resolve().parents[2] / "cert"
ARMS = {
    "s1_gamma997": {"GAMMA": 0.997},
    "s2_gamma99": {"GAMMA": 0.99},
    "s3_shape100": {"PROGRESS_SHAPING_COEF": 100.0},
    "s4_shape100_gamma997": {"PROGRESS_SHAPING_COEF": 100.0, "GAMMA": 0.997},
    "s5_goalbonus": {"GOAL_BONUS": 10000.0},
    "s6_sync1000": {"REPLACE_TARGET_COUNTER": 1000},
    "s7_eps_slow": {"EPS_DEC": 0.000002, "EPS_MIN": 0.05},
    "s8_combo": {
        "GAMMA": 0.997,
        "PROGRESS_SHAPING_COEF": 100.0,
        "REPLACE_TARGET_COUNTER": 1000,
        "MEM_SIZE": 1000000,
        "EPS_DEC": 0.000002,
        "EPS_MIN": 0.05,
    },
}


@pytest.mark.parametrize("name", sorted(ARMS))
def test_screen_config_differs_from_base_only_by_its_overrides(name):
    base = yaml.safe_load((CERT / "base_gate_full_obs.yml").read_text())
    arm = yaml.safe_load((CERT / "screen" / f"{name}.yml").read_text())
    expected = dict(base)
    expected.update(ARMS[name])
    assert arm == expected


def test_every_screen_file_is_listed():
    assert sorted(p.stem for p in (CERT / "screen").glob("*.yml")) == sorted(ARMS)
