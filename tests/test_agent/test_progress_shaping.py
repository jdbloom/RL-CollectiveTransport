import pathlib

import pytest

from src.progress_shaping import (
    build_progress_shaping,
    progress_shaping_startup_line,
    resolve_progress_shaping_coef,
    validate_progress_shaping,
)

MAIN_PY = pathlib.Path(__file__).resolve().parents[2] / "rl_code" / "Main.py"
DISTS = [10.0, 9.5, 9.1, 9.4, 8.0, 6.5]


def run(shaper, dists):
    return [shaper.step(d) for d in dists]


@pytest.mark.parametrize("cfg", [{}, {"PROGRESS_SHAPING_COEF": None}, {"PROGRESS_SHAPING_COEF": 0.0, "GAMMA": 0.99}])
def test_off_returns_exact_zero_and_reward_unchanged(cfg):
    s = build_progress_shaping(cfg)
    assert not s.enabled
    out = run(s, DISTS)
    assert out == [0.0] * len(DISTS)
    reward = -2.5
    for f in out:
        assert reward + f == reward
    assert progress_shaping_startup_line(s.k) == "PROGRESS_SHAPING_COEF: off"


def test_none_degrades_but_valid_values_do_not():
    assert resolve_progress_shaping_coef({}) == 0.0
    assert resolve_progress_shaping_coef({"PROGRESS_SHAPING_COEF": 2}) == 2.0
    assert resolve_progress_shaping_coef({"PROGRESS_SHAPING_COEF": 0.0}) == 0.0


def test_first_step_zero_then_exact_formula():
    s = build_progress_shaping({"PROGRESS_SHAPING_COEF": 3.0, "GAMMA": 0.9})
    out = run(s, DISTS)
    assert out[0] == 0.0
    for j in range(1, len(DISTS)):
        assert out[j] == pytest.approx(3.0 * (DISTS[j - 1] - 0.9 * DISTS[j]))


def test_telescoping_with_gamma_one():
    s = build_progress_shaping({"PROGRESS_SHAPING_COEF": 2.0, "GAMMA": 1.0})
    assert sum(run(s, DISTS)) == pytest.approx(2.0 * (DISTS[0] - DISTS[-1]))


def test_reset_between_episodes():
    s = build_progress_shaping({"PROGRESS_SHAPING_COEF": 1.0, "GAMMA": 0.99})
    run(s, DISTS)
    s.reset()
    assert s.step(50.0) == 0.0
    assert s.step(49.0) == pytest.approx(50.0 - 0.99 * 49.0)


def test_consecutive_steps_use_previous_distance():
    s = build_progress_shaping({"PROGRESS_SHAPING_COEF": 1.0, "GAMMA": 0.5})
    s.step(8.0)
    s.step(6.0)
    assert s.step(2.0) == pytest.approx(6.0 - 0.5 * 2.0)


def test_engaged_line():
    assert progress_shaping_startup_line(0.5) == (
        "PROGRESS_SHAPING_COEF = 0.5 (ENGAGED: reward += k*(d_prev - GAMMA*d_new), Phi=-k*distance_to_goal)")


@pytest.mark.parametrize("cfg", [
    {"PROGRESS_SHAPING_COEF": -1.0, "GAMMA": 0.99},
    {"PROGRESS_SHAPING_COEF": 1.0},
    {"PROGRESS_SHAPING_COEF": float("nan"), "GAMMA": 0.99},
    {"PROGRESS_SHAPING_COEF": float("inf"), "GAMMA": 0.99},
    {"PROGRESS_SHAPING_COEF": 1.0, "GAMMA": float("nan")},
])
def test_validation_raises(cfg):
    with pytest.raises(ValueError, match="PROGRESS_SHAPING_COEF"):
        build_progress_shaping(cfg)


@pytest.mark.parametrize("bad", [True, False])
def test_bool_coef_raises(bad):
    with pytest.raises(ValueError, match="PROGRESS_SHAPING_COEF"):
        build_progress_shaping({"PROGRESS_SHAPING_COEF": bad, "GAMMA": 0.99})


@pytest.mark.parametrize("bonus", [10000.0, -5.0])
def test_nonzero_goal_bonus_with_shaping_raises(bonus):
    with pytest.raises(ValueError, match="non-zero potential"):
        build_progress_shaping({"PROGRESS_SHAPING_COEF": 1.0, "GAMMA": 0.99, "GOAL_BONUS": bonus})


@pytest.mark.parametrize("cfg", [
    {"PROGRESS_SHAPING_COEF": 1.0, "GAMMA": 0.99},
    {"PROGRESS_SHAPING_COEF": 1.0, "GAMMA": 0.99, "GOAL_BONUS": None},
    {"PROGRESS_SHAPING_COEF": 1.0, "GAMMA": 0.99, "GOAL_BONUS": 0.0},
    {"GOAL_BONUS": 10000.0},
])
def test_goal_bonus_compatible_cases(cfg):
    build_progress_shaping(cfg)


def test_validate_zero_needs_no_gamma():
    validate_progress_shaping(0.0, None)


def test_main_calls_helper():
    src = MAIN_PY.read_text()
    assert "build_progress_shaping(config)" in src
    assert "_progress_shaping.reset()" in src
    assert "_progress_shaping.step(" in src
    assert "log.info(\"%s\", progress_shaping_startup_line(" in src
