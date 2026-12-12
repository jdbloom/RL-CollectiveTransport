import h5py
import numpy as np
import pytest

pytestmark = pytest.mark.integration

EPISODES = 2
COEF = 0.5
GOAL_BONUS = 7.0
GSP_SHAPED = {"INSTRUMENT_TRACE": True, "GSP_REWARD_COEF": COEF}
IC = {"INSTRUMENT_TRACE": True, "GSP": False}
IC_GOAL = {**IC, "GOAL_BONUS": GOAL_BONUS, "GOAL_TERMINAL_DIST": 100.0}


def _episodes(result):
    with h5py.File(result.h5_path, "r") as f:
        return [(dict(f[g].attrs), np.asarray(f[g]["reward"])) for g in sorted(f.keys())
                if g.startswith("episode_")]


def _legacy(reward):
    return float(reward.mean(axis=1).sum())


def _steps(trace, episode, n_robots):
    sel = trace["rew_episode"] == episode
    robots = trace["rew_robot"][sel].reshape(-1, n_robots)
    assert (robots == np.arange(n_robots)).all(), "record_reward missed a robot or step"
    return {k: trace[k][sel].reshape(-1, n_robots)
            for k in ("env_reward", "shaping", "gsp_reward")}


def _check_coverage(result, episodes):
    for n, (_, reward) in enumerate(episodes):
        steps = _steps(result.trace, n, reward.shape[1])
        assert steps["env_reward"].shape == reward.shape


@pytest.mark.parametrize("overrides", [GSP_SHAPED, IC], ids=["gsp_coef_0.5", "ic"])
def test_raw_env_reward_identical_formula(run_main, overrides):
    result = run_main(overrides, episodes=EPISODES)
    episodes = _episodes(result)
    assert len(episodes) == EPISODES
    _check_coverage(result, episodes)
    for n, (attrs, reward) in enumerate(episodes):
        assert "reward_env_raw" in attrs
        steps = _steps(result.trace, n, reward.shape[1])
        shaping_sum = steps["shaping"].mean(axis=1).sum()
        assert attrs["reward_env_raw"] == pytest.approx(
            steps["env_reward"].mean(axis=1).sum(), abs=1e-3)
        assert _legacy(reward) - attrs["reward_env_raw"] == pytest.approx(shaping_sum, abs=1e-3)
        if overrides.get("GSP") is False:
            assert attrs["reward_env_raw"] == pytest.approx(_legacy(reward), abs=1e-3)
            assert (steps["shaping"] == 0.0).all()
        else:
            assert (steps["gsp_reward"] != 0.0).any()
            np.testing.assert_allclose(steps["shaping"], COEF * steps["gsp_reward"], atol=1e-5)
            np.testing.assert_allclose(reward, steps["env_reward"] + steps["shaping"], atol=1e-4)


def test_raw_excludes_goal_bonus(run_main):
    result = run_main(IC_GOAL, episodes=EPISODES)
    episodes = _episodes(result)
    _check_coverage(result, episodes)
    for n, (attrs, reward) in enumerate(episodes):
        steps = _steps(result.trace, n, reward.shape[1])
        bonus_steps = (steps["shaping"] != 0.0)
        assert bonus_steps.any(), "goal bonus never fired"
        np.testing.assert_allclose(steps["shaping"][bonus_steps], GOAL_BONUS, atol=1e-5)
        assert attrs["reward_env_raw"] == pytest.approx(
            _legacy(reward) - steps["shaping"].mean(axis=1).sum(), abs=1e-3)
        assert attrs["reward_env_raw"] == pytest.approx(
            steps["env_reward"].mean(axis=1).sum(), abs=1e-3)
