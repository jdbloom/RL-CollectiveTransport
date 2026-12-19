import pathlib
import re

import numpy as np
import pytest

from src.agent import Agent

OBS = 31
KEY = 'GSP_INPUT_NEIGHBOR_FULL_OBS'
PROX_SENTINEL = 777.0
PREV_SENTINEL = 999.0
MAIN_PY = pathlib.Path(__file__).resolve().parents[2] / "rl_code" / "Main.py"


def _config(**overrides):
    cfg = {
        "GAMMA": 0.99, "TAU": 0.005, "ALPHA": 0.001, "BETA": 0.001,
        "LR": 0.001, "EPSILON": 0.0, "EPS_MIN": 0.0, "EPS_DEC": 0.0,
        "BATCH_SIZE": 8, "MEM_SIZE": 100, "REPLACE_TARGET_COUNTER": 10,
        "NOISE": 0.0, "UPDATE_ACTOR_ITER": 1, "WARMUP": 0,
        "GSP_LEARNING_FREQUENCY": 100, "GSP_BATCH_SIZE": 8,
        KEY: True,
    }
    cfg.update(overrides)
    return cfg


def _agent(config=None, *, gsp=True, recurrent=False, attention=False, neighbors=True,
           broadcast=False, env_obs_size=OBS, n_agents=4, n_hop_neighbors=1):
    return Agent(
        config=_config() if config is None else config,
        network='DDQN', n_agents=n_agents, n_obs=OBS, n_actions=2, options_per_action=3,
        id=0, min_max_action=0.1, meta_param_size=1, gsp=gsp, recurrent=recurrent,
        attention=attention, neighbors=neighbors, broadcast=broadcast, gsp_input_size=6,
        gsp_output_size=1, gsp_min_max_action=1.0, gsp_look_back=2, gsp_sequence_length=5,
        n_hop_neighbors=n_hop_neighbors, env_obs_size=env_obs_size,
    )


def _obs(n_agents=4):
    return [np.arange(OBS, dtype=np.float32) * 0.001 + (i + 1) * 10.0 for i in range(n_agents)]


def _prox_prev(n_agents=4):
    return [PROX_SENTINEL] * n_agents, np.full((n_agents, 1), PREV_SENTINEL, dtype=np.float32)


def test_gsp_input_size_is_own_plus_neighbor_obs():
    agent = _agent()
    assert agent.gsp_network_input == 93
    assert agent.gsp_networks['replay'].state_memory.shape[1] == 93
    assert len(agent.gsp_observation[0][-1]) == 93


def test_key_false_keeps_legacy_size():
    agent = _agent(_config(**{KEY: False}), attention=True)
    assert agent.gsp_network_input == 6


def test_layout_is_own_then_neighbors_in_dict_order():
    agent = _agent()
    obs = _obs()
    prox, prev = _prox_prev()
    states = agent.make_gsp_states(prox, prev, env_observations=obs)
    np.testing.assert_array_equal(states[0], np.concatenate([obs[0], obs[3], obs[1]]))
    np.testing.assert_array_equal(states[3], np.concatenate([obs[3], obs[2], obs[0]]))
    for i in range(4):
        expected = np.concatenate([obs[i]] + [obs[n] for n in agent.neighbors_dict[i]])
        np.testing.assert_array_equal(states[i], expected)
        assert PROX_SENTINEL not in states[i]
        assert PREV_SENTINEL not in states[i]


def test_layout_ignores_prox_and_prev_prediction():
    obs = _obs()
    prox_a, prev_a = _prox_prev()
    predict = _agent().make_gsp_states(prox_a, prev_a, env_observations=obs)
    store = _agent().make_gsp_states([0.5] * 4, np.full((4, 1), -0.25), env_observations=obs)
    for i in range(4):
        np.testing.assert_array_equal(predict[i], store[i])


def test_missing_env_observations_raises():
    prox, prev = _prox_prev()
    with pytest.raises(ValueError, match=KEY):
        _agent().make_gsp_states(prox, prev, env_observations=None)


def test_wrong_env_observation_width_raises():
    prox, prev = _prox_prev()
    obs = [o[:30] for o in _obs()]
    with pytest.raises(ValueError, match=KEY):
        _agent().make_gsp_states(prox, prev, env_observations=obs)


def test_missing_env_obs_size_raises():
    with pytest.raises(ValueError, match=KEY):
        _agent(env_obs_size=None)


def test_neighbor_ablation_zeroes_exactly_the_neighbor_block():
    obs = _obs()
    prox, prev = _prox_prev()
    plain = _agent().make_gsp_states(prox, prev, env_observations=obs)
    ablated = _agent(_config(GSP_EVAL_ABLATE_NEIGHBORS=True)).make_gsp_states(
        prox, prev, env_observations=obs)
    for i in range(4):
        assert ablated[i].shape == (93,)
        np.testing.assert_array_equal(ablated[i][:OBS], obs[i])
        np.testing.assert_array_equal(ablated[i][:OBS], plain[i][:OBS])
        assert np.all(ablated[i][OBS:] == 0.0)
        assert ablated[i][OBS:].size == 62
        assert np.all(plain[i][OBS:] != 0.0)


@pytest.mark.parametrize("overrides, kwargs, other", [
    ({}, {"gsp": False}, "GSP"),
    ({}, {"neighbors": False}, "NEIGHBORS"),
    ({}, {"broadcast": True}, "BROADCAST"),
    ({}, {"neighbors": False, "broadcast": True}, "NEIGHBORS"),
    ({"GSP_INPUT_INCLUDE_GOAL": True}, {}, "GSP_INPUT_INCLUDE_GOAL"),
    ({"GSP_INPUT_INCLUDE_CYL_REL": True}, {}, "GSP_INPUT_INCLUDE_CYL_REL"),
    ({"GSP_INPUT_INCLUDE_CYL_BEARING_DELTA": True}, {}, "GSP_INPUT_INCLUDE_CYL_BEARING_DELTA"),
    ({"GSP_INPUT_FULL_PROX": True}, {}, "GSP_INPUT_FULL_PROX"),
    ({"GSP_INPUT_INCLUDE_PAYLOAD_STATE": True}, {}, "GSP_INPUT_INCLUDE_PAYLOAD_STATE"),
    ({"GSP_INPUT_INCLUDE_SELF_DYNAMICS": True}, {}, "GSP_INPUT_INCLUDE_SELF_DYNAMICS"),
    ({"GSP_INPUT_TEMPORAL_STACK_K": 2}, {}, "GSP_INPUT_TEMPORAL_STACK_K"),
    ({"GSP_JEPA_ENABLED": True}, {}, "GSP_JEPA_ENABLED"),
    ({}, {"recurrent": True}, "RECURRENT"),
    ({}, {"attention": True}, "ATTENTION"),
    ({"GSP_ACTION_CONDITIONED": True}, {}, "GSP_ACTION_CONDITIONED"),
    ({"INDEPENDENT_LEARNING": True}, {}, "INDEPENDENT_LEARNING"),
    ({"GSP_E2E_ENABLED": True}, {}, "GSP_E2E_ENABLED"),
    ({}, {"n_hop_neighbors": 2}, "n_hop_neighbors"),
    ({}, {"n_hop_neighbors": 0}, "n_hop_neighbors"),
])
def test_incompatible_combination_raises(overrides, kwargs, other):
    with pytest.raises(ValueError) as exc:
        _agent(_config(**overrides), **kwargs)
    assert KEY in str(exc.value) and other in str(exc.value)


def _make_gsp_states_calls():
    return re.findall(r'model\.make_gsp_states\((.*?)\n\s*\)', MAIN_PY.read_text(), re.DOTALL)


def test_main_feeds_every_head_input_call_the_full_obs_snapshots():
    calls = _make_gsp_states_calls()
    assert len(calls) == 3
    predict, states, new_states = calls
    assert "agent_prox_flags, old_heading_gsp" in predict
    assert "env_observations=_head_obs_now" in predict
    assert "old_agent_prox_flags" in states
    assert "env_observations=_head_obs_old" in states
    assert "agent_prox_flags, old_heading_gsp" in new_states
    assert "env_observations=_head_obs_now" in new_states


def test_main_selects_snapshots_only_when_key_on():
    text = MAIN_PY.read_text()
    assert ("_head_obs_now = _gsp_env_obs_now if _gsp_input_neighbor_full_obs "
            "else _env_obs_arg") in text
    assert ("_head_obs_old = _gsp_env_obs_old if _gsp_input_neighbor_full_obs "
            "else _env_obs_arg") in text
    assert "'env_obs_size': int(Utility.params['num_obs'])" in text


CERT = pathlib.Path(__file__).resolve().parents[2] / "cert"


def test_cert_full_obs_config_is_base_gate_plus_key():
    import yaml
    base = yaml.safe_load((CERT / "base_gate.yml").read_text())
    full = yaml.safe_load((CERT / "base_gate_full_obs.yml").read_text())
    assert full == {**base, KEY: True}


def test_cert_full_obs_config_builds_a_93_wide_head_that_predicts():
    import yaml
    cfg = yaml.safe_load((CERT / "base_gate_full_obs.yml").read_text())
    agent = Agent(
        config=cfg, network=cfg["LEARNING_SCHEME"], id=0, n_agents=cfg["NUM_ROBOTS"],
        n_obs=OBS, n_actions=2, options_per_action=cfg["OPTIONS_PER_ACTION"],
        min_max_action=cfg["MIN_MAX_ACTION"], meta_param_size=cfg["META_PARAM_SIZE"],
        gsp=cfg["GSP"], recurrent=cfg["RECURRENT"], attention=cfg["ATTENTION"],
        neighbors=cfg["NEIGHBORS"], broadcast=False, gsp_input_size=cfg["GSP_INPUT_SIZE"],
        gsp_output_size=cfg["GSP_OUTPUT_SIZE"], gsp_look_back=cfg["GSP_LOOK_BACK"],
        gsp_min_max_action=cfg["GSP_MIN_MAX_ACTION"],
        gsp_sequence_length=cfg["GSP_SEQUENCE_LENGTH"],
        prox_filter_angle_deg=cfg["PROX_FILTER_ANGLE_DEG"], env_obs_size=OBS,
    )
    assert agent.gsp_network_input == 93
    prox, prev = _prox_prev()
    states = agent.make_gsp_states(prox, prev, env_observations=_obs())
    preds = agent.choose_agent_gsp(states, True)
    assert len(preds) == 4 and all(np.asarray(p).size == 1 for p in preds)
    for i in range(4):
        agent.store_gsp_transition(states[i], 0.5, 0, states[i], 0)
    assert agent.gsp_networks['replay'].mem_ctr == 4


@pytest.mark.parametrize("value", ["false", "True", 1, 0, 1.0, [True]])
def test_non_bool_key_value_raises(value):
    with pytest.raises(ValueError, match=KEY):
        _agent(_config(**{KEY: value}))


@pytest.mark.parametrize("config", [_config(**{KEY: None}),
                                    {k: v for k, v in _config().items() if k != KEY}])
def test_none_or_absent_key_is_off(config):
    agent = _agent(config, attention=True, env_obs_size=None)
    assert agent._gsp_input_neighbor_full_obs is False
    assert agent.gsp_network_input == 6


def test_cert_det_config_differs_from_full_obs_by_one_key():
    import yaml
    full = yaml.safe_load((CERT / "base_gate_full_obs.yml").read_text())
    det = yaml.safe_load((CERT / "base_gate_full_obs_det.yml").read_text())
    assert det.pop("GSP_PREDICTION_DETERMINISTIC") is True
    assert "GSP_PREDICTION_DETERMINISTIC" not in full
    assert det == full


def test_cert_zero_config_differs_from_det_by_one_key():
    import yaml
    det = yaml.safe_load((CERT / "base_gate_full_obs_det.yml").read_text())
    zero = yaml.safe_load((CERT / "base_gate_full_obs_zero.yml").read_text())
    assert zero.pop("GSP_ZERO_OUT_SIGNAL") is True
    assert "GSP_ZERO_OUT_SIGNAL" not in det
    assert zero == det


def test_cert_mem1m_config_differs_from_full_obs_by_one_value():
    import yaml
    full = yaml.safe_load((CERT / "base_gate_full_obs.yml").read_text())
    big = yaml.safe_load((CERT / "base_gate_full_obs_mem1m.yml").read_text())
    assert full["MEM_SIZE"] == 100000 and big["MEM_SIZE"] == 1000000
    full["MEM_SIZE"] = big["MEM_SIZE"]
    assert big == full


def test_cert_gamma997_config_differs_from_full_obs_by_one_value():
    import yaml
    full = yaml.safe_load((CERT / "base_gate_full_obs.yml").read_text())
    low = yaml.safe_load((CERT / "base_gate_full_obs_gamma997.yml").read_text())
    assert full["GAMMA"] == 0.99997 and low["GAMMA"] == 0.997
    full["GAMMA"] = low["GAMMA"]
    assert low == full
