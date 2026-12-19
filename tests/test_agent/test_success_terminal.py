import math
import pathlib

import pytest

from src.progress_shaping import build_progress_shaping
from src.success_terminal import (
    build_success_terminal,
    resolve_success_terminal_reward,
    success_terminal_startup_line,
    terminal_store_decision,
    validate_success_terminal,
)

MAIN_PY = pathlib.Path(__file__).resolve().parents[2] / "rl_code" / "Main.py"


@pytest.mark.parametrize("episode_done", [False, True])
@pytest.mark.parametrize("reached", [False, True])
@pytest.mark.parametrize("flag", [False, True])
def test_off_decision_equals_legacy(episode_done, reached, flag):
    assert terminal_store_decision(False, episode_done, reached, flag) == (not episode_done, flag)


def test_engaged_running_tick_is_legacy():
    assert terminal_store_decision(True, False, False, False) == (True, False)
    assert terminal_store_decision(True, False, False, True) == (True, True)


def test_engaged_success_stored_done():
    assert terminal_store_decision(True, True, True, True) == (True, True)
    assert terminal_store_decision(True, True, True, False) == (True, True)


def test_engaged_timeout_dropped_never_done():
    store, done = terminal_store_decision(True, True, False, False)
    assert store is False and done is False


@pytest.mark.parametrize("cfg,val", [({}, None), ({"SUCCESS_TERMINAL_REWARD": None}, None),
                                     ({"SUCCESS_TERMINAL_REWARD": 0.0}, 0.0),
                                     ({"SUCCESS_TERMINAL_REWARD": 5}, 5.0),
                                     ({"SUCCESS_TERMINAL_REWARD": -3.5}, -3.5)])
def test_resolve_only_none_is_off(cfg, val):
    assert resolve_success_terminal_reward(cfg) == val


def test_zero_engages_and_none_is_off():
    assert build_success_terminal({}).engaged is False
    t = build_success_terminal({"SUCCESS_TERMINAL_REWARD": 0.0})
    assert t.engaged is True and t.reward == 0.0


@pytest.mark.parametrize("bad", [True, False, float("nan"), float("inf"), -math.inf])
def test_bad_values_raise(bad):
    with pytest.raises(ValueError, match="SUCCESS_TERMINAL_REWARD"):
        build_success_terminal({"SUCCESS_TERMINAL_REWARD": bad})


@pytest.mark.parametrize("bonus", [10000.0, -1.0])
def test_goal_bonus_conflict_raises(bonus):
    with pytest.raises(ValueError, match="GOAL_BONUS"):
        build_success_terminal({"SUCCESS_TERMINAL_REWARD": 1.0, "GOAL_BONUS": bonus})


@pytest.mark.parametrize("bonus", [None, 0.0])
def test_zero_goal_bonus_ok(bonus):
    build_success_terminal({"SUCCESS_TERMINAL_REWARD": 1.0, "GOAL_BONUS": bonus})


def test_e2e_rejected_when_engaged_only():
    with pytest.raises(ValueError, match="GSP_E2E_ENABLED"):
        build_success_terminal({"SUCCESS_TERMINAL_REWARD": 1.0, "GSP_E2E_ENABLED": True})
    build_success_terminal({"GSP_E2E_ENABLED": True})


def test_shared_ddqn_with_separate_head_supported():
    t = build_success_terminal({"SUCCESS_TERMINAL_REWARD": 1.0, "GSP": True, "GSP_E2E_ENABLED": False,
                                "GSP_ACTION_CONDITIONED": False})
    assert t.engaged


def test_startup_lines():
    assert success_terminal_startup_line(None) == "SUCCESS_TERMINAL_REWARD: off"
    assert success_terminal_startup_line(2.5) == (
        "SUCCESS_TERMINAL_REWARD = 2.5 (ENGAGED: success tick stored with done=True)")
    assert "0.0" in success_terminal_startup_line(0.0)


def test_validate_direct():
    validate_success_terminal(None, {"GOAL_BONUS": 5.0})
    with pytest.raises(ValueError):
        validate_success_terminal(1.0, {"GOAL_BONUS": 5.0})


def shaper():
    return build_progress_shaping({"PROGRESS_SHAPING_COEF": 3.0, "GAMMA": 0.9})


def test_shaping_terminal_uses_zero_potential():
    s = shaper()
    s.step(10.0)
    assert s.step(2.0, terminal=True) == 3.0 * 10.0 - 0.0


def test_shaping_terminal_without_prev_is_zero():
    assert shaper().step(2.0, terminal=True) == 0.0


def test_shaping_normal_step_unchanged():
    s = shaper()
    s.step(10.0)
    assert s.step(9.0) == 3.0 * (10.0 - 0.9 * 9.0)
    assert s.step(8.0, terminal=False) == 3.0 * (9.0 - 0.9 * 8.0)


def test_shaping_off_terminal_zero():
    assert build_progress_shaping({}).step(1.0, terminal=True) == 0.0


def test_main_wires_guard():
    src = MAIN_PY.read_text()
    assert "terminal_store_decision(" in src
    assert "if _store_tick:" in src
    assert "terminal=_success_tick" in src


from src.success_terminal import drop_reasons, success_store_report


def test_report_full_store_info():
    level, text = success_store_report(3, 120, 4, 4, -1.5, {})
    assert level == "INFO"
    assert text == "SUCCESS_TERMINAL stored: episode=3 tick=120 robots_stored=4 of 4 raw_reward=-1.5"


def test_report_partial_store_warning_with_reasons():
    level, text = success_store_report(3, 120, 3, 4, 7.0, {"failed_robots": 1})
    assert level == "WARNING"
    assert text.startswith("SUCCESS_TERMINAL stored: episode=3 tick=120 robots_stored=3 of 4 raw_reward=7.0")
    assert "failed_robots=1" in text


def test_report_zero_store_warning():
    level, text = success_store_report(0, 2, 0, 4, 0.0, {"time_steps<=2": 4})
    assert level == "WARNING"
    assert "robots_stored=0 of 4" in text and "time_steps<=2=4" in text


def test_drop_reasons_counts():
    assert drop_reasons(10, False, False, True, "x", 0, 4) == {}
    assert drop_reasons(2, False, False, True, "x", 0, 4) == {"time_steps<=2": 4}
    assert drop_reasons(10, True, True, True, "x", 0, 4) == {"contact_logical_done": 4, "goal_logical_done": 4}
    assert drop_reasons(10, False, False, False, "None", 1, 4) == {
        "not_train_mode": 4, "learning_scheme_None": 4, "failed_robots": 1}


def test_main_wires_report():
    src = MAIN_PY.read_text()
    assert "success_store_report(" in src
    assert src.count("_succ_stored += 1") == 3
