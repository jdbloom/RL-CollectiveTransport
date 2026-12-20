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
    "b1_term0": {"SUCCESS_TERMINAL_REWARD": 0.0},
    "b2_term100": {"SUCCESS_TERMINAL_REWARD": 100.0},
    "b3_nstep5": {"N_STEP": 5},
    "b4_nstep5_term100": {"N_STEP": 5, "SUCCESS_TERMINAL_REWARD": 100.0},
    "b5_nstep20_term100": {"N_STEP": 20, "SUCCESS_TERMINAL_REWARD": 100.0},
    "b6_shape_term0_nstep5": {"PROGRESS_SHAPING_COEF": 100.0, "SUCCESS_TERMINAL_REWARD": 0.0, "N_STEP": 5},
    "b7_shape_term0_nstep5_gamma997": {"PROGRESS_SHAPING_COEF": 100.0, "SUCCESS_TERMINAL_REWARD": 0.0, "N_STEP": 5, "GAMMA": 0.997},
    "b8_nstep5_term100_gamma997": {"N_STEP": 5, "SUCCESS_TERMINAL_REWARD": 100.0, "GAMMA": 0.997},
    "c1_mse_term0": {"CRITIC_LOSS": "mse", "SUCCESS_TERMINAL_REWARD": 0.0},
    "c2_mse_term100": {"CRITIC_LOSS": "mse", "SUCCESS_TERMINAL_REWARD": 100.0},
    "c3_mse": {"CRITIC_LOSS": "mse"},
    "c4_mse_term100_gamma997": {"CRITIC_LOSS": "mse", "SUCCESS_TERMINAL_REWARD": 100.0, "GAMMA": 0.997},
    "c5_mse_shape_term0_gamma997": {"CRITIC_LOSS": "mse", "PROGRESS_SHAPING_COEF": 100.0, "SUCCESS_TERMINAL_REWARD": 0.0, "GAMMA": 0.997},
    "c6_mse_nstep5_term100": {"CRITIC_LOSS": "mse", "N_STEP": 5, "SUCCESS_TERMINAL_REWARD": 100.0},
    "c7_huber_term1000": {"SUCCESS_TERMINAL_REWARD": 1000.0},
    "c8_mse_term100_gamma99": {"CRITIC_LOSS": "mse", "SUCCESS_TERMINAL_REWARD": 100.0, "GAMMA": 0.99},
    "d1_scale01": {"REWARD_SCALE": 0.01},
    "d2_scale001": {"REWARD_SCALE": 0.001},
    "d3_scale01_gamma99_term0": {"REWARD_SCALE": 0.01, "GAMMA": 0.99, "SUCCESS_TERMINAL_REWARD": 0.0},
    "d4_scale01_gamma99_term100": {"REWARD_SCALE": 0.01, "GAMMA": 0.99, "SUCCESS_TERMINAL_REWARD": 100.0},
    "d5_scale001_gamma99_term0": {"REWARD_SCALE": 0.001, "GAMMA": 0.99, "SUCCESS_TERMINAL_REWARD": 0.0},
    "d6_scale001_gamma99_term1000": {"REWARD_SCALE": 0.001, "GAMMA": 0.99, "SUCCESS_TERMINAL_REWARD": 1000.0},
    "d7_scale01_gamma997_term100": {"REWARD_SCALE": 0.01, "GAMMA": 0.997, "SUCCESS_TERMINAL_REWARD": 100.0},
    "d8_scale001_gamma997_term1000": {"REWARD_SCALE": 0.001, "GAMMA": 0.997, "SUCCESS_TERMINAL_REWARD": 1000.0},
    "e1_scale1": {"REWARD_SCALE": 1.0, "Q_TARGET_CLIP": 10000.0},
    "e2_scale3": {"REWARD_SCALE": 3.0, "Q_TARGET_CLIP": 30000.0},
    "e3_lr3e4": {"LR": 0.0003},
    "e4_lr1e3": {"LR": 0.001},
    "e5_scale1_lr3e4": {"REWARD_SCALE": 1.0, "Q_TARGET_CLIP": 10000.0, "LR": 0.0003},
    "e6_scale03": {"REWARD_SCALE": 0.3, "Q_TARGET_CLIP": 3000.0},
    "e7_scale03_lr3e4": {"REWARD_SCALE": 0.3, "Q_TARGET_CLIP": 3000.0, "LR": 0.0003},
    "e8_lr3e5": {"LR": 3e-05},
    "f1_base": {},
    "f2_lr3e5": {"LR": 3e-05},
    "f3_lr1e5": {"LR": 1e-05},
    "f4_lr3e5_mem1m": {"LR": 3e-05, "MEM_SIZE": 1000000},
    "f5_mem1m": {"MEM_SIZE": 1000000},
    "f6_lr3e5_scale3": {"LR": 3e-05, "REWARD_SCALE": 3.0, "Q_TARGET_CLIP": 30000.0},
    "f7_lr3e5_mse_term100_gamma99": {"LR": 3e-05, "CRITIC_LOSS": "mse", "SUCCESS_TERMINAL_REWARD": 100.0, "GAMMA": 0.99},
    "f8_lr3e5_sync20000": {"LR": 3e-05, "REPLACE_TARGET_COUNTER": 20000},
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
