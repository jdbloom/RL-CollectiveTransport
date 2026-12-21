import math
import pathlib
import re

import numpy as np
import pytest

from src import oracle_state as os_
from src.actor_layout import actor_input_layout
from src.oracle_state import (
    K, OracleState, gate_centre, oracle_engaged_line, oracle_vectors, resolve_oracle_mode,
    validate_oracle_state, world_inputs)

ROOT = pathlib.Path(__file__).resolve().parents[2]
MAIN_PY = ROOT / "rl_code" / "Main.py"
R = 4


def world(angle=0.0, shift=(0.0, 0.0), perm=0):
    """Raw message-like inputs for one tick; the whole world rotated by angle and shifted."""
    c, s = math.cos(angle), math.sin(angle)

    def pt(p):
        return np.array([c * p[0] - s * p[1] + shift[0], s * p[0] + c * p[1] + shift[1]])

    robots = [(-2.0, 1.0, 10.0), (-1.2, 2.0, 100.0), (-0.5, 0.4, -80.0), (-1.7, 0.2, 170.0)]
    robot_stats = []
    for x, y, yaw in robots:
        p = pt((x, y))
        robot_stats.append(np.array([p[0], p[1], 0.0, 0.0, 0.0, yaw + math.degrees(angle)]))
    robot_stats = [robot_stats[(i + perm) % R] for i in range(R)]
    payload = pt((-1.5, 1.0))
    goal = pt((4.5, 0.0))
    d = goal - payload
    obj_stats = np.array([payload[0], payload[1], 0.0, 0.0, 0.0, 33.0 + math.degrees(angle),
                          math.degrees(math.atan2(d[1], d[0])), 0.0, 0.0])
    obs = [np.zeros(31) for _ in range(R)]
    for o in obs:
        o[6] = float(np.hypot(*d))
    return robot_stats, obj_stats, obs, np.array([-4.0, 2.0, -4.0, 1.5])


def gate_for(angle=0.0, shift=(0.0, 0.0)):
    c, s = math.cos(angle), math.sin(angle)
    g = np.array([-4.0, 0.5 * (-5.0 + 2.0 + 5.0 - 1.5)])
    return np.array([c * g[0] - s * g[1] + shift[0], s * g[0] + c * g[1] + shift[1]])


def raw_vectors(angle=0.0, shift=(0.0, 0.0), perm=0):
    robot_stats, obj_stats, obs, gate = world(angle, shift, perm)
    w = world_inputs(robot_stats, obj_stats, obs, gate)
    w["gate_centre"] = gate_for(angle, shift)
    return oracle_vectors(w["robot_xy"], w["robot_yaw"], w["payload_xy"], w["payload_yaw"],
                          np.zeros(2), 0.0, w["goal_vec"], w["gate_centre"])


def test_k_and_shape():
    assert K == 15
    v = raw_vectors()
    assert v.shape == (R, K)
    assert v.dtype == np.float32


def test_order_and_scaling_robot_facing_x():
    robot_xy = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    yaw = np.zeros(R)
    v = oracle_vectors(robot_xy, yaw, np.array([0.0, 0.0]), math.pi / 2, np.array([0.05, -0.1]),
                       0.25, np.array([7.5, 0.0]), np.array([0.0, 15.0]))
    row = v[0]
    assert row[0] == pytest.approx(1.0) and row[1] == pytest.approx(0.0, abs=1e-6)
    assert row[2:4] == pytest.approx([0.5, -1.0])
    assert row[4] == pytest.approx(0.5)
    assert row[5:7] == pytest.approx([0.5, 0.0])
    assert row[7:9] == pytest.approx([0.0, 1.0])
    assert row[9:11] == pytest.approx([1.0, 0.0])
    assert row[11:13] == pytest.approx([0.0, 1.0])
    assert row[13:15] == pytest.approx([-1.0, 0.0])


def test_body_frame_rotation():
    robot_xy = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    yaw = np.array([math.pi / 2, 0.0, 0.0, 0.0])
    v = oracle_vectors(robot_xy, yaw, np.zeros(2), 0.0, np.zeros(2), 0.0,
                       np.array([15.0, 0.0]), np.array([0.0, 0.0]))
    assert v[0, 5:7] == pytest.approx([0.0, -1.0], abs=1e-6)
    assert v[0, 0] == pytest.approx(-1.0) and v[0, 1] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("angle,shift", [(0.7, (3.0, -2.0)), (-2.5, (-10.0, 4.0)), (math.pi, (0.0, 0.0))])
def test_rigid_motion_invariance(angle, shift):
    base = raw_vectors()
    moved = raw_vectors(angle, shift)
    assert moved == pytest.approx(base, abs=1e-5)


def test_rigid_motion_invariance_with_velocity():
    def run(angle, shift):
        st = OracleState("oracle", 1)
        st.start_episode()
        out = None
        for dx in (0.0, 0.004):
            rs, ob, obs, g = world(angle, shift)
            c, s = math.cos(angle), math.sin(angle)
            ob = ob.copy()
            ob[0] += c * dx
            ob[1] += s * dx
            ob[5] += 5.0 * (dx > 0)
            out = st.step(rs, ob, obs, np.array([-4.0, 2.0, -4.0, 1.5]))
        return out

    base = run(0.0, (0.0, 0.0))
    moved = run(1.1, (5.0, -3.0))
    assert base[0, 2] == pytest.approx(0.4 * math.cos(math.radians(10.0)), abs=1e-4)
    assert moved[:, 2:5] == pytest.approx(base[:, 2:5], abs=1e-4)


def test_cyclic_relabel_gives_same_physical_vectors():
    base = raw_vectors(perm=0)
    shifted = raw_vectors(perm=1)
    for i in range(R):
        assert shifted[i] == pytest.approx(base[(i + 1) % R], abs=1e-6)


def test_gate_centre_from_gate_stats():
    c = gate_centre([-4.0, 2.0, -4.0, 1.5])
    assert c == pytest.approx([-4.0, 0.5 * ((-5.0 + 2.0) + (5.0 - 1.5))])
    with pytest.raises(ValueError):
        gate_centre([1.0, 2.0])


def ticks(n, start=0.0):
    out = []
    for t in range(n):
        rs, ob, obs, g = world()
        ob = ob.copy()
        ob[0] += start + 0.01 * t
        out.append((rs, ob, obs, g))
    return out


def test_resolve_modes():
    assert resolve_oracle_mode({}) is None
    assert resolve_oracle_mode({"ORACLE_STATE_MODE": None}) is None
    for m in ("zeros", "oracle", "shuffled"):
        assert resolve_oracle_mode({"ORACLE_STATE_MODE": m}) == m


@pytest.mark.parametrize("bad", ["", "Oracle", "off", 0, False, "true"])
def test_unknown_mode_raises_naming_key_and_values(bad):
    with pytest.raises(ValueError, match="ORACLE_STATE_MODE.*zeros.*oracle.*shuffled"):
        resolve_oracle_mode({"ORACLE_STATE_MODE": bad})


def test_off_state_is_noop():
    st = OracleState(None, 0)
    assert st.extra_actor_inputs == 0
    s = np.arange(5.0)
    assert st.step(*ticks(1)[0]) is None
    assert st.extend_state(s, 0) is s


def test_zeros_mode():
    st = OracleState("zeros", 0)
    st.start_episode()
    st.step(*ticks(1)[0])
    out = st.extend_state(np.ones(3), 2)
    assert out.shape == (3 + K,)
    assert np.all(out[3:] == 0.0)


def test_velocity_is_zero_at_tick_zero_then_finite_difference():
    st = OracleState("oracle", 0)
    st.start_episode()
    seq = ticks(3)
    v0 = st.step(*seq[0])
    assert np.all(v0[:, 2:5] == 0.0)
    v1 = st.step(*seq[1])
    robot_yaw = np.radians([10.0, 100.0, -80.0, 170.0])
    expect = np.array([[math.cos(y) * 0.01 / 0.1 / 0.1, -math.sin(y) * 0.01 / 0.1 / 0.1] for y in robot_yaw])
    assert v1[:, 2:4] == pytest.approx(expect, abs=1e-4)
    st.start_episode()
    assert np.all(st.step(*seq[2])[:, 2:5] == 0.0)


def test_oracle_mode_returns_current_tick():
    st = OracleState("oracle", 0)
    st.start_episode()
    seq = ticks(2)
    a = st.step(*seq[0]).copy()
    b = st.step(*seq[1]).copy()
    assert not np.allclose(a, b)
    assert np.array_equal(st.extend_state(np.zeros(1), 1)[1:], b[1])


def drive(mode, seed, episodes=3, n=6):
    st = OracleState(mode, seed)
    served, truth = [], []
    for e in range(episodes):
        st.start_episode()
        ep_served, ep_truth = [], []
        for t in range(n):
            rs, ob, obs, g = world()
            ob = ob.copy()
            ob[0] += 0.003 * (e + 1) * t * t
            ob[5] += 7.0 * e + t
            out = st.step(rs, ob, obs, g).copy()
            ep_served.append(out)
            ep_truth.append((rs, ob, obs, g))
        served.append(ep_served)
        truth.append(ep_truth)
    return served, truth


def oracle_trace(truth_episode):
    st = OracleState("oracle", 0)
    st.start_episode()
    return [st.step(*args).copy() for args in truth_episode]


def test_shuffled_zeros_in_first_episode_and_draws_only_from_previous_episode():
    served, truth = drive("shuffled", 5)
    assert all(np.all(v == 0.0) for v in served[0])
    for e in (1, 2):
        prev = oracle_trace(truth[e - 1])
        for v in served[e]:
            assert any(np.array_equal(v, p) for p in prev)


def test_shuffled_never_serves_current_episode_ticks():
    served, truth = drive("shuffled", 3, episodes=2, n=8)
    cur = oracle_trace(truth[1])
    prev = oracle_trace(truth[0])
    for v in served[1]:
        assert any(np.array_equal(v, p) for p in prev)
        assert not any(np.array_equal(v, c) for c in cur)


def test_shuffled_deterministic_for_seed_and_differs_across_seeds():
    a, _ = drive("shuffled", 11)
    b, _ = drive("shuffled", 11)
    c, _ = drive("shuffled", 12, episodes=3, n=40)
    d, _ = drive("shuffled", 11, episodes=3, n=40)
    assert all(np.array_equal(x, y) for ea, eb in zip(a, b) for x, y in zip(ea, eb))
    assert not all(np.array_equal(x, y) for ea, eb in zip(c, d) for x, y in zip(ea, eb))


def test_shuffled_robot_rows_stay_with_their_index():
    served, truth = drive("shuffled", 2, episodes=2, n=6)
    prev = oracle_trace(truth[0])
    for v in served[1]:
        idx = [k for k, p in enumerate(prev) if np.array_equal(v, p)]
        assert idx


def test_shuffled_all_robots_share_one_tick_draw():
    st = OracleState("shuffled", 0)
    st.start_episode()
    for args in ticks(5):
        st.step(*args)
    st.start_episode()
    st.step(*ticks(1)[0])
    prev = st._previous
    rows = np.stack([st.extend_state(np.zeros(0), i) for i in range(R)])
    assert any(np.array_equal(rows, p) for p in prev)


def good_config(**kw):
    return {"GSP": True, "LEARNING_SCHEME": "DDQN", "GSP_ZERO_OUT_SIGNAL": True, **kw}


def test_validate_off_and_supported():
    validate_oracle_state(None, {"GSP_E2E_ENABLED": True})
    validate_oracle_state("oracle", good_config())


@pytest.mark.parametrize("kw", [
    {"GSP_E2E_ENABLED": True}, {"GSP_JEPA_ENABLED": True}, {"RESTORE_SPLICE_SOURCE_INDEX": 0},
    {"OBS_DELAY_K": 2}, {"OBS_MASK_INDICES": [1]}, {"LEARNING_SCHEME": "TD3"}, {"RECURRENT": True},
])
def test_validate_rejects_unverified_config(kw):
    with pytest.raises(ValueError, match="ORACLE_STATE_MODE"):
        validate_oracle_state("oracle", good_config(**kw))


@pytest.mark.parametrize("kw", [
    {"independent_learning": True}, {"global_knowledge": True}, {"share_prox_values": True},
    {"use_gate": 0}, {"num_robots": 3}, {"extra_inputs_before": 1},
])
def test_validate_rejects_unverified_flags(kw):
    with pytest.raises(ValueError, match="ORACLE_STATE_MODE"):
        validate_oracle_state("shuffled", good_config(), **kw)


def test_engaged_line_text():
    assert oracle_engaged_line(None) == "ORACLE_STATE_MODE off"
    assert oracle_engaged_line("oracle", 47) == (
        "ORACLE_STATE_MODE = oracle (ENGAGED: K=15 extra actor inputs, actor_input_width=47)")


def test_actor_width_grows_by_exactly_k_and_gsp_slot_stays_after_native_obs():
    cfg = {"GSP": True, "NEIGHBORS": True}
    base = 31
    off = OracleState(None, 0)
    on = OracleState("oracle", 0)
    n_off = base + off.extra_actor_inputs
    n_on = base + on.extra_actor_inputs
    assert n_on - n_off == K
    assert actor_input_layout(cfg, n_on - on.extra_actor_inputs, 1) == ("GSP-N", (31, 32))
    state = np.concatenate((np.zeros(31), np.zeros(1)))
    st = OracleState("zeros", 0)
    st.start_episode()
    st.step(*ticks(1)[0])
    assert len(st.extend_state(state, 0)) == len(state) + K


def test_nonfinite_input_raises():
    rs, ob, obs, g = ticks(1)[0]
    ob = ob.copy()
    ob[0] = np.nan
    st = OracleState("oracle", 0)
    st.start_episode()
    with pytest.raises(ValueError, match="non-finite"):
        st.step(rs, ob, obs, g)


def test_main_wiring_present():
    text = MAIN_PY.read_text()
    assert "from src.oracle_state import" in text
    assert len(re.findall(r"_oracle\.extend_state\(", text)) == 2
    assert len(re.findall(r"_oracle\.step\(", text)) == 2
    assert "_oracle.start_episode()" in text


def test_bank_round_trip(tmp_path):
    st = OracleState("shuffled", 0)
    st.start_episode()
    seq = ticks(5)
    for a in seq:
        st.step(*a)
    ref = oracle_trace(seq)
    path = os_.bank_path(tmp_path, 40)
    assert path.endswith("oracle_bank_ep40.npy")
    assert st.save_bank(path) == 5
    bank = np.load(path)
    assert bank.shape == (5, R, K) and bank.dtype == np.float32
    assert np.array_equal(bank, np.stack(ref))
    assert os_.load_bank_file(path).shape == (5, R, K)


def test_bank_is_empty_before_any_tick(tmp_path):
    st = OracleState("shuffled", 0)
    path = os_.bank_path(tmp_path, 0)
    assert st.save_bank(path) == 0
    assert np.load(path).shape == (0, R, K)


def test_bank_holds_last_completed_episode_after_new_episode_starts():
    st = OracleState("shuffled", 0)
    st.start_episode()
    for a in ticks(3):
        st.step(*a)
    st.start_episode()
    assert st.bank().shape[0] == 3


def test_loaded_bank_drives_first_episode_and_only_first(tmp_path):
    src = OracleState("shuffled", 0)
    src.start_episode()
    for a in ticks(6):
        src.step(*a)
    path = os_.bank_path(tmp_path, 10)
    src.save_bank(path)
    bank = np.load(path)

    st = OracleState("shuffled", 3)
    assert st.load_bank(path) == 6
    st.start_episode()
    cur = oracle_trace(ticks(8, start=5.0))
    first = []
    for a in ticks(8, start=5.0):
        v = st.step(*a).copy()
        first.append(v)
        assert not np.all(v == 0.0)
        assert any(np.array_equal(v, b) for b in bank)
        assert not any(np.array_equal(v, c) for c in cur)
    st.start_episode()
    second = st.step(*ticks(1)[0])
    assert any(np.array_equal(second, c) for c in cur)


def test_missing_bank_raises_naming_path(tmp_path):
    path = os_.bank_path(tmp_path, 7)
    with pytest.raises(FileNotFoundError, match="oracle_bank_ep7.npy"):
        OracleState("shuffled", 0).load_bank(path)


def test_empty_bank_raises_in_test_mode(tmp_path):
    path = os_.bank_path(tmp_path, 0)
    OracleState("shuffled", 0).save_bank(path)
    with pytest.raises(ValueError, match="zero ticks"):
        OracleState("shuffled", 0).load_bank(path)


def test_bad_bank_shape_raises(tmp_path):
    path = str(tmp_path / "oracle_bank_ep1.npy")
    np.save(path, np.zeros((3, 2, K), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        OracleState("shuffled", 0).load_bank(path)


@pytest.mark.parametrize("mode", ["zeros", "oracle"])
def test_non_shuffled_modes_write_no_file_in_main_wiring(mode):
    text = MAIN_PY.read_text()
    assert text.count("_oracle.save_bank(") == 1
    assert text.count("_oracle.load_bank(") == 1
    assert "if _oracle_mode == 'shuffled':\n" in text
    assert "if _oracle_mode == 'shuffled' and test_mode:" in text


def test_bank_wiring_sites_order():
    text = MAIN_PY.read_text()
    save = text.index("_oracle.save_bank(")
    assert text.index("model.save_model(path)") > save > text.index("if train_mode:\n                                if _oracle_mode")
    load = text.index("_oracle.load_bank(")
    assert text.index("model.load_model(model_file_path)") > load
    assert load > text.index("_oracle = OracleState(")
