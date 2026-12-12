import h5py
import numpy as np
import pytest
import yaml

pytestmark = pytest.mark.integration

ACT_KEYS = ("step", "robot", "episode", "policy_id", "actor_input", "gsp_pred",
            "gsp_slot", "test_mode", "pred_noise", "gsp_used", "ablation_mode")


def legacy_splice(x):
    return np.degrees(x.astype(np.float32) / 10).astype(np.float32)
LEARN_KEYS = ("actor_step", "gsp_step", "gsp_attempt", "learn_episode")


def test_trace_written_with_expected_keys(run_main):
    result = run_main({"INSTRUMENT_TRACE": True}, episodes=1)
    trace = result.trace
    for key in ACT_KEYS + LEARN_KEYS:
        assert key in trace, key
    n_act = trace["actor_input"].shape[0]
    assert n_act >= 100
    for key in ACT_KEYS:
        assert trace[key].shape[0] == n_act, key
    assert trace["actor_step"].shape == trace["gsp_step"].shape == trace["gsp_attempt"].shape
    assert trace["actor_step"].max() > 0
    assert "INSTRUMENT_TRACE ENGAGED path=" in result.log_text

    assert np.unique(trace["policy_id"]).size == 1
    assert (trace["ablation_mode"] == "none").all()
    assert not trace["test_mode"].any()
    slot = trace["gsp_slot"][0]
    assert (trace["gsp_slot"] == slot).all() and tuple(slot) == (31, 32)

    predicted = ~np.isnan(trace["gsp_pred"][:, 0])
    assert (~predicted).sum() == 4 and (trace["step"][~predicted] == 1).all()
    noisy = trace["gsp_pred"][predicted] + trace["pred_noise"][predicted]
    np.testing.assert_allclose(trace["gsp_used"][predicted], noisy, atol=1e-7)
    np.testing.assert_allclose(trace["actor_input"][predicted, slot[0]:slot[1]],
                               legacy_splice(noisy), atol=1e-6)

    noise = trace["pred_noise"][predicted]
    assert (noise != 0).all()
    assert abs(noise.std() - 0.1) < 0.01

    head = trace["gsp_step"] >= 0
    assert head.all()
    assert (trace["gsp_attempt"][head] >= trace["gsp_step"][head]).all()


def test_trace_records_post_ablation_value(run_main):
    trace = run_main({"INSTRUMENT_TRACE": True, "GSP_EVAL_ABLATE_PRED": "zero"},
                     episodes=1).trace
    assert (trace["ablation_mode"] == "zero").all()
    predicted = ~np.isnan(trace["gsp_pred"][:, 0])
    assert (trace["pred_noise"][predicted] != 0).all()
    assert (trace["gsp_used"] == 0).all()
    slot = trace["gsp_slot"][0]
    assert (trace["actor_input"][:, slot[0]:slot[1]] == 0).all()


def test_trace_ic_arm_has_no_gsp_columns(run_main):
    trace = run_main({"INSTRUMENT_TRACE": True, "GSP": False}, episodes=1).trace
    assert trace["actor_input"].shape[1] == 31
    assert trace["gsp_pred"].shape[1] == trace["pred_noise"].shape[1] == 0
    assert (trace["gsp_slot"] == -1).all()
    assert (trace["gsp_step"] == -1).all() and (trace["gsp_attempt"] == -1).all()


def test_trace_off_by_default(run_main):
    result = run_main({}, episodes=1)
    assert result.trace == {}
    assert "INSTRUMENT_TRACE: off" in result.log_text


def test_base_gate_pins(run_main):
    result = run_main({}, episodes=1, seed=2003)
    with open(result.run_dir / "agent_config.yml") as f:
        config = yaml.safe_load(f)
    assert config["MIN_MAX_ACTION"] == 1.0
    assert config["USE_GATE"] == 1
    assert config["GATE_CURRICULUM"] == 0
    assert config["GATE_MIN"] == 4
    assert config["SEED"] == 2003
    assert (config["ARENA_X"], config["ARENA_Y"]) == (28, 18)
    assert (config["WALL_NS_Y"], config["WALL_EW_X"]) == (5.1, 10.1)

    argos_xml = (result.run_dir / config["ARGOS_FILE_NAME"]).read_text()
    assert 'random_seed="2003"' in argos_xml
    assert 'size="28, 18, 1"' in argos_xml
    assert 'size="0.5,18,0.5"' in argos_xml and 'position="10.1,0,0"' in argos_xml

    with h5py.File(result.h5_path, "r") as f:
        gate_stats = np.atleast_2d(np.asarray(f["episode_0000"]["gate_stats"], dtype=float))
    true_gap = 10.0 - (gate_stats[:, 1] + gate_stats[:, 3])
    np.testing.assert_allclose(true_gap, config["GATE_MIN"], atol=1e-4)
