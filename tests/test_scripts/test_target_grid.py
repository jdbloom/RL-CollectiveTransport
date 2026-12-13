import numpy as np
import pytest

from scripts.cert import target_grid as tg
from scripts.cert.probe_dataset import GOAL_BEARING_INDEX, OBS_DIM

R, T = 4, 130


def _trace(seed=0, short=False):
    rng = np.random.default_rng(seed)
    n = 20 if short else T
    step = np.repeat(np.arange(1, n + 1), R)
    robot = np.tile(np.arange(R), n)
    obs = rng.normal(size=(n * R, OBS_DIM)).astype(np.float32)
    return {"env_step": np.arange(n + 1), "obj_heading": np.linspace(350.0, 350.0 + 0.5 * n, n + 1) % 360,
            "obj_xy": np.stack([0.01 * np.arange(n + 1), np.zeros(n + 1)], axis=1),
            "prox_filtered": rng.normal(size=(n + 1, R)),
            "step": step, "robot": robot, "actor_input": obs,
            "rew_step": step, "rew_robot": robot,
            "env_reward": np.repeat(np.arange(1, n + 1), R).astype(float)}


def test_episode_arrays_targets_and_alignment():
    tr = _trace()
    out = tg.episode_arrays(tr, "ep")
    n_steps = T - 99
    assert out["y"].shape == (n_steps * R, len(tg.TARGETS))
    y = dict(zip(tg.TARGETS, out["y"][:n_steps].T))
    assert np.allclose(y["dtheta_10"], np.radians(5.0))
    assert np.allclose(y["dtheta_100"], np.radians(50.0))
    assert np.allclose(y["disp_50"], 0.5)
    assert np.isclose(y["ret_10"][0], sum(range(1, 11)))
    assert np.isclose(y["ret_10"][4], sum(range(5, 15)))
    assert np.allclose(y["label_now"], np.clip(100 * np.radians(0.5), -1, 1))
    obs = tr["actor_input"].reshape(T, R, OBS_DIM)
    assert np.allclose(y["control"], obs[1:n_steps + 1, 0, GOAL_BEARING_INDEX])
    assert np.allclose(out["b"][:n_steps], obs[:n_steps, 0])
    assert np.allclose(out["c"][:n_steps], np.hstack([obs[:n_steps, 3], obs[:n_steps, 1]]))
    pb = tr["prox_filtered"]
    assert np.allclose(out["a"][:n_steps], np.stack([pb[:n_steps, 0], pb[:n_steps, 3], pb[:n_steps, 1]], 1))


def test_neighbour_wrap_for_last_robot():
    tr = _trace()
    out = tg.episode_arrays(tr, "ep")
    n = T - 99
    obs = tr["actor_input"].reshape(T, R, OBS_DIM)
    assert np.allclose(out["b"][3 * n:], obs[:n, 3])
    assert np.allclose(out["c"][3 * n:], np.hstack([obs[:n, 2], obs[:n, 0]]))
    pb = tr["prox_filtered"]
    assert np.allclose(out["a"][3 * n:], np.stack([pb[:n, 3], pb[:n, 2], pb[:n, 0]], 1))


def test_wrong_bootstrap_count_and_prox_width_rejected():
    with pytest.raises(ValueError, match="bootstraps"):
        tg.evaluate(_synthetic(0), n_boot=50, n_perm=200)
    tr = _trace()
    tr["prox_filtered"] = tr["prox_filtered"][:, :3]
    with pytest.raises(ValueError, match="prox_filtered"):
        tg.episode_arrays(tr, "ep")


def test_wraparound_heading():
    assert np.isclose(tg.wrap_rad(np.array(1.0), np.array(359.0)), np.radians(2.0))


def test_short_episode_dropped_loudly(capsys):
    assert tg.episode_arrays(_trace(short=True), "short") is None
    assert "SHORT EPISODE" in capsys.readouterr().out


def test_missing_reward_rows_raise():
    tr = _trace()
    tr["rew_step"], tr["rew_robot"], tr["env_reward"] = tr["rew_step"][:-1], tr["rew_robot"][:-1], tr["env_reward"][:-1]
    with pytest.raises(ValueError, match="missing"):
        tg.episode_arrays(tr, "ep")


def _synthetic(seed):
    rng = np.random.default_rng(seed)
    n_ep, per = 12, 300
    groups = np.repeat(np.arange(n_ep), per)
    b = rng.normal(size=(n_ep * per, 3))
    c = rng.normal(size=(n_ep * per, 2))
    y = np.zeros((n_ep * per, len(tg.TARGETS)))
    y[:, 0] = b[:, 0] + c[:, 0] + 0.1 * rng.normal(size=len(b))
    y[:, 1] = b[:, 1] + 0.1 * rng.normal(size=len(b))
    y[:, 2:] = rng.normal(size=(len(b), len(tg.TARGETS) - 2))
    y[:, -1] = b[:, 2] + 0.01 * rng.normal(size=len(b))
    return {"a": rng.normal(size=(len(b), 3)), "b": b, "c": c, "y": y, "groups": groups}


def test_grid_finds_only_the_neighbour_dependent_target():
    disc = tg.evaluate(_synthetic(0), n_boot=200, n_perm=200, allow_n_boot=True, models=("ridge",))
    conf = tg.evaluate(_synthetic(1), n_boot=200, n_perm=200, allow_n_boot=True, models=("ridge",))
    cells = disc["models"]["ridge"]
    assert tg.cell_pass(cells[tg.TARGETS[0]]) and cells[tg.TARGETS[0]]["gain"] > 0.4
    assert not tg.cell_pass(cells[tg.TARGETS[1]]) and cells[tg.TARGETS[1]]["r2_b"] > 0.9
    assert abs(cells[tg.TARGETS[0]]["r2_a"]) < 0.05
    v = tg.grid_verdict(disc, conf)
    assert v["verdict"] == "PASS"
    assert [w["target"] for w in v["worth_sharing"]] == [tg.TARGETS[0]]


def test_mlp_recovers_nonlinear_neighbour_signal():
    d = _synthetic(2)
    d["y"][:, 0] = np.abs(d["c"][:, 0])
    cell = tg.evaluate(d, n_boot=100, n_perm=200, allow_n_boot=True, models=("mlp",))["models"]["mlp"][tg.TARGETS[0]]
    assert tg.cell_pass(cell)


def test_verdict_invalid_on_control_leak_and_fail_without_confirmation():
    disc = tg.evaluate(_synthetic(0), n_boot=200, n_perm=200, allow_n_boot=True, models=("ridge",))
    noise = _synthetic(1)
    noise["y"][:, 0] = np.random.default_rng(9).normal(size=len(noise["y"]))
    conf = tg.evaluate(noise, n_boot=200, n_perm=200, allow_n_boot=True, models=("ridge",))
    assert tg.grid_verdict(disc, conf)["verdict"] == "FAIL"
    leak = _synthetic(3)
    leak["y"][:, -1] = leak["c"][:, 0]
    bad = tg.evaluate(leak, n_boot=200, n_perm=200, allow_n_boot=True, models=("ridge",))
    assert tg.grid_verdict(bad, conf)["verdict"] == "INVALID"


def test_too_few_permutations_rejected():
    with pytest.raises(ValueError, match="permutations"):
        tg.evaluate(_synthetic(0), n_boot=1000, n_perm=10)
