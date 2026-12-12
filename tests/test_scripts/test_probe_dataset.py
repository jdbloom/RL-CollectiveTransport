import math

import numpy as np
import pytest

from scripts.cert.probe_dataset import GOAL_BEARING_INDEX, OBS_DIM, build_dataset
from src.instrument_trace import TraceWriter

R, T = 4, 6
THETA = [10.0, 10.2, 9.9, 359.95, 0.3, 0.3, 5.0]


def _obs(t, i):
    o = np.full(OBS_DIM, 1000.0 * t + i)
    o[GOAL_BEARING_INDEX] = 100.0 * t + i
    return o


def _pbar(t, i):
    return 10.0 * t + i


def _write_episode(writer, gsp_slot=False):
    for t in range(T + 1):
        writer.record_env(t, THETA[t], [_pbar(t, i) for i in range(R)], np.zeros((R, 24)),
                          np.zeros(R), np.zeros((R, 2)), (0.0, 0.0), np.zeros((R, 3)))
    for s in range(1, T + 1):
        for i in range(R):
            obs = _obs(s - 1, i)
            x = np.append(obs, 7.7) if gsp_slot else obs
            writer.record_act(s, i, 1, x, None, slice(OBS_DIM, OBS_DIM + 1) if gsp_slot else None,
                              True, None, None, "none")
    writer.close()


def _label(old_deg, new_deg):
    d = (new_deg % 360 - old_deg % 360 + 180) % 360 - 180
    return float(np.clip(math.radians(d) * 100, -1, 1))


@pytest.mark.parametrize("gsp_slot", [False, True])
def test_rows_align_with_the_act_they_follow(tmp_path, gsp_slot):
    w = TraceWriter(str(tmp_path / "trace"), T)
    _write_episode(w, gsp_slot)
    _write_episode(w, gsp_slot)
    d = build_dataset([tmp_path / "trace"])
    n = 2 * (T - 1) * R
    assert d["own"].shape == (n, OBS_DIM) and d["neigh"].shape == (n, 2)
    assert d["y"].shape == d["control"].shape == d["groups"].shape == (n,)
    assert sorted(set(d["groups"])) == [0, 1]
    k = 0
    for ep in range(2):
        for s in range(1, T):
            for i in range(R):
                t = s - 1
                assert d["groups"][k] == ep
                assert np.array_equal(d["own"][k], _obs(t, i))
                assert d["neigh"][k].tolist() == [_pbar(t, (i - 1) % R), _pbar(t, (i + 1) % R)]
                assert d["y"][k] == pytest.approx(_label(THETA[t], THETA[t + 1]), abs=1e-12)
                assert d["control"][k] == 100.0 * (t + 1) + i
                k += 1
    assert np.any(np.abs(d["y"]) == 1.0) and np.any((np.abs(d["y"]) > 0) & (np.abs(d["y"]) < 1))


def test_episodes_numbered_across_trace_dirs(tmp_path):
    for name in ("a", "b"):
        _write_episode(TraceWriter(str(tmp_path / name), T))
    d = build_dataset([tmp_path / "a", tmp_path / "b"])
    assert sorted(set(d["groups"])) == [0, 1]


def test_missing_env_row_fails_loud(tmp_path):
    w = TraceWriter(str(tmp_path / "trace"), T)
    for s in range(1, T + 1):
        for i in range(R):
            w.record_act(s, i, 1, _obs(s - 1, i), None, None, True, None, None, "none")
    w.close()
    with pytest.raises(ValueError, match="env"):
        build_dataset([tmp_path / "trace"])


def _episode_without(writer, skip, width=OBS_DIM):
    for t in range(T + 1):
        writer.record_env(t, THETA[t], [_pbar(t, i) for i in range(R)], np.zeros((R, 24)),
                          np.zeros(R), np.zeros((R, 2)), (0.0, 0.0), np.zeros((R, 3)))
    for s in range(1, T + 1):
        for i in range(R):
            if (s, i) != skip:
                writer.record_act(s, i, 1, np.zeros(width), None, None, True, None, None, "none")
    writer.close()


def test_missing_mid_episode_act_row_fails_loud(tmp_path):
    _episode_without(TraceWriter(str(tmp_path / "trace"), T), skip=(3, 1))
    with pytest.raises(ValueError, match=r"episode 0.*step 3.*robot 1"):
        build_dataset([tmp_path / "trace"])


def test_ic_actor_input_wider_than_obs_fails_loud(tmp_path):
    _episode_without(TraceWriter(str(tmp_path / "trace"), T), skip=None, width=OBS_DIM + 3)
    with pytest.raises(ValueError, match="width"):
        build_dataset([tmp_path / "trace"])


def test_prox_width_must_match_robot_count(tmp_path):
    w = TraceWriter(str(tmp_path / "trace"), T)
    for t in range(T + 1):
        w.record_env(t, THETA[t], [_pbar(t, i) for i in range(R + 1)], np.zeros((R, 24)),
                     np.zeros(R), np.zeros((R, 2)), (0.0, 0.0), np.zeros((R, 3)))
    for s in range(1, T + 1):
        for i in range(R):
            w.record_act(s, i, 1, _obs(s - 1, i), None, None, True, None, None, "none")
    w.close()
    with pytest.raises(ValueError, match="robots"):
        build_dataset([tmp_path / "trace"])


def test_empty_trace_dir_fails_loud(tmp_path):
    (tmp_path / "trace").mkdir()
    with pytest.raises(ValueError, match="no trace"):
        build_dataset([tmp_path / "trace"])
