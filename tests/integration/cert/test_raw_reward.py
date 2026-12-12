import h5py
import numpy as np
import pytest

pytestmark = pytest.mark.integration

EPISODES = 2
GSP_SHAPED = {"INSTRUMENT_TRACE": True, "GSP_REWARD_COEF": 0.5}
IC = {"INSTRUMENT_TRACE": True, "GSP": False}


def _episodes(result):
    with h5py.File(result.h5_path, "r") as f:
        return [(dict(f[g].attrs), np.asarray(f[g]["reward"])) for g in sorted(f.keys())
                if g.startswith("episode_")]


def _trace_totals(trace, episode, n_robots):
    sel = trace["rew_episode"] == episode
    env = trace["env_reward"][sel].reshape(-1, n_robots)
    shaping = trace["shaping"][sel].reshape(-1, n_robots)
    return env.mean(axis=1).sum(), shaping.mean(axis=1).sum()


@pytest.mark.parametrize("overrides", [GSP_SHAPED, IC], ids=["gsp_coef_0.5", "ic"])
def test_raw_env_reward_identical_formula(run_main, overrides):
    result = run_main(overrides, episodes=EPISODES)
    episodes = _episodes(result)
    assert len(episodes) == EPISODES
    for n, (attrs, reward) in enumerate(episodes):
        assert "reward_env_raw" in attrs
        n_robots = reward.shape[1]
        env_sum, shaping_sum = _trace_totals(result.trace, n, n_robots)
        legacy = float(reward.mean(axis=1).sum())
        assert attrs["reward_env_raw"] == pytest.approx(env_sum, abs=1e-3)
        assert legacy - attrs["reward_env_raw"] == pytest.approx(shaping_sum, abs=1e-3)
        if overrides.get("GSP") is False:
            assert shaping_sum == 0.0
        else:
            assert shaping_sum != 0.0
