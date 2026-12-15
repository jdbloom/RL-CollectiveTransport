import ast
import pathlib
import re

import h5py
import numpy as np
import pytest

from src.act_as_train import (act_as_train_enabled, acting_test_flag, reject_unhandled,
                              train_end_epsilon, train_h5_path)
from src.agent import Agent
from src.determinism import apply_determinism_settings

MAIN_PY = pathlib.Path(__file__).resolve().parent.parent / "rl_code" / "Main.py"
ACTING = {"choose_agent_action", "choose_agent_actions_batch", "choose_agent_action_diagonal",
          "choose_agent_gsp"}
OBS = 31


@pytest.mark.parametrize("config", [{}, {"TEST_ACT_AS_TRAIN": None},
                                    {"TEST_ACT_AS_TRAIN": False}])
@pytest.mark.parametrize("test", [True, False])
def test_absent_none_false_is_off(config, test):
    assert act_as_train_enabled(config, test) is False


def test_true_in_test_mode_is_on():
    assert act_as_train_enabled({"TEST_ACT_AS_TRAIN": True}, True) is True


@pytest.mark.parametrize("bad", [1, 0, "true", "yes", 1.0])
def test_non_bool_raises(bad):
    with pytest.raises(ValueError, match="must be a bool"):
        act_as_train_enabled({"TEST_ACT_AS_TRAIN": bad}, True)


def test_true_without_test_raises():
    with pytest.raises(ValueError, match="requires test mode"):
        act_as_train_enabled({"TEST_ACT_AS_TRAIN": True}, False)


@pytest.mark.parametrize("test_mode,on,expected", [
    (True, False, True), (False, False, False), (True, True, False)])
def test_acting_test_flag(test_mode, on, expected):
    assert acting_test_flag(test_mode, on) is expected


def _main_calls():
    tree = ast.parse(MAIN_PY.read_text())
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr in ACTING]


def test_every_acting_call_in_main_uses_act_test_mode_except_the_trace_clean_call():
    calls = _main_calls()
    last = [ast.unparse(c.args[-1]) for c in calls]
    assert len(calls) == 9
    assert last.count("act_test_mode") == 8
    clean = [c for c in calls if ast.unparse(c.args[-1]) == "True"]
    assert len(clean) == 1 and ast.unparse(clean[0]) == "model.choose_agent_gsp(_gsp_head_args, True)"


def test_act_test_mode_feeds_only_acting_calls_and_learning_still_gated_by_train_mode():
    text = MAIN_PY.read_text()
    assert "test_mode = args.test\ntrain_mode = not test_mode\n" in text
    assert "act_test_mode = acting_test_flag(test_mode, _act_as_train)" in text
    assert len(re.findall(r"\bact_test_mode\b", text)) == 9
    assert "_act_as_train = act_as_train_enabled(config, args.test)" in text
    assert re.search(r"if train_mode and config\['LEARNING_SCHEME'\] != 'None':", text)
    assert "count_episodes=train_mode" in text


def test_main_engages_epsilon_from_training_h5_and_logs_engaged():
    text = MAIN_PY.read_text()
    block = text[text.index("if _act_as_train:\n"):text.index('if _arm_slot is None:')]
    assert "reject_unhandled(config, _arm_m, args.independent_learning)" in block
    assert "model.epsilon = train_end_epsilon(_act_h5, config['MODEL_NUM'], model.eps_min)" in block
    assert "TEST_ACT_AS_TRAIN ENGAGED" in block
    assert block.index("reject_unhandled") < block.index("model.epsilon =")


def _config(**overrides):
    cfg = {
        "GAMMA": 0.99, "TAU": 0.005, "ALPHA": 0.001, "BETA": 0.001,
        "LR": 0.001, "EPSILON": 1.0, "EPS_MIN": 0.01, "EPS_DEC": 0.00005,
        "BATCH_SIZE": 8, "MEM_SIZE": 100, "REPLACE_TARGET_COUNTER": 10,
        "NOISE": 0.1, "UPDATE_ACTOR_ITER": 1, "WARMUP": 0,
        "GSP_LEARNING_FREQUENCY": 100, "GSP_BATCH_SIZE": 8,
        "GSP_INPUT_NEIGHBOR_FULL_OBS": True, "GSP": True,
    }
    cfg.update(overrides)
    return cfg


def _agent(config=None, network="DDQN"):
    return Agent(
        config=_config() if config is None else config,
        network=network, n_agents=4, n_obs=OBS, n_actions=2, options_per_action=3,
        id=0, min_max_action=1.0, meta_param_size=1, gsp=True, recurrent=False,
        attention=False, neighbors=True, broadcast=False, gsp_input_size=4,
        gsp_output_size=1, gsp_min_max_action=1.0, gsp_look_back=2, gsp_sequence_length=5,
        env_obs_size=OBS,
    )


def _obs():
    rng = np.random.default_rng(0)
    return [rng.normal(size=OBS).astype(np.float32) for _ in range(4)]


def _gsp_states(agent):
    return agent.make_gsp_states([0.0] * 4, np.zeros((4, 1), dtype=np.float32),
                                 env_observations=_obs())


def _actor_state(agent):
    return agent.make_agent_state(_obs()[0], heading_gsp=np.zeros(1, dtype=np.float32))


def test_training_path_explores_and_test_path_is_greedy():
    agent = _agent()
    agent.epsilon = 1.0
    state = _actor_state(agent)
    greedy = {agent.choose_agent_action(state, False, True)[1] for _ in range(40)}
    explored = {agent.choose_agent_action(state, False, False)[1] for _ in range(40)}
    assert len(greedy) == 1
    assert len(explored) > 1
    agent.epsilon = 0.0
    assert {agent.choose_agent_action(state, False, False)[1] for _ in range(10)} == greedy


def test_training_path_adds_gsp_noise_and_test_path_is_clean():
    agent = _agent()
    states = _gsp_states(agent)
    clean = np.array(agent.choose_agent_gsp(states, True))
    assert np.array_equal(clean, np.array(agent.choose_agent_gsp(states, True)))
    noisy = np.array(agent.choose_agent_gsp(states, False))
    assert noisy.shape == clean.shape
    assert not np.array_equal(noisy, clean)
    assert np.abs(noisy - clean).max() < 1.0


def _draws(seed):
    apply_determinism_settings(seed=seed, enabled=False)
    agent = _agent()
    agent.epsilon = 0.5
    state, states = _actor_state(agent), _gsp_states(agent)
    out = []
    for _ in range(20):
        out.append(agent.choose_agent_action(state, False, False)[1])
        out.extend(np.asarray(agent.choose_agent_gsp(states, False)).ravel().tolist())
    return out


def test_training_path_draws_are_reproducible_from_the_run_seed():
    assert _draws(2000) == _draws(2000)
    assert _draws(2000) != _draws(2001)


def test_reject_unhandled_accepts_the_cert_configuration():
    reject_unhandled(_config(), _agent(), False)


@pytest.mark.parametrize("overrides,match", [
    ({"GSP_ACTION_CONDITIONED": True}, "GSP_ACTION_CONDITIONED"),
    ({"BATCHED_ACTOR_FORWARD": True}, "BATCHED_ACTOR_FORWARD"),
    ({"RESTORE_SPLICE_SOURCE_INDEX": 1}, "RESTORE_SPLICE"),
])
def test_reject_unhandled_config_keys(overrides, match):
    with pytest.raises(ValueError, match=match):
        reject_unhandled(_config(**overrides), _agent(), False)


def test_reject_independent_learning():
    with pytest.raises(ValueError, match="independent_learning"):
        reject_unhandled(_config(), _agent(), True)


def test_reject_eval_epsilon():
    with pytest.raises(ValueError, match="EVAL_EPSILON"):
        reject_unhandled(_config(), _agent(_config(EVAL_EPSILON=0.1)), False)


def test_reject_non_dqn_actor():
    agent = _agent()
    agent.networks = {**agent.networks, "learning_scheme": "TD3"}
    with pytest.raises(ValueError, match="DQN/DDQN"):
        reject_unhandled(_config(), agent, False)


@pytest.mark.parametrize("attr", ["recurrent_gsp", "attention_gsp", "gsp_jepa_enabled",
                                  "gsp_actor_latent_primary"])
def test_reject_stateful_or_non_ddpg_heads(attr):
    agent = _agent()
    setattr(agent, attr, True)
    with pytest.raises(ValueError, match="stateless DDPG"):
        reject_unhandled(_config(), agent, False)


def test_train_h5_path_is_the_training_run_h5():
    assert train_h5_path("/x/runs/cert_abc/Models/Episode_290") == "/x/runs/cert_abc/cert_abc.h5"
    assert train_h5_path("/x/runs/cert_abc/Models/Episode_290/") == "/x/runs/cert_abc/cert_abc.h5"


def _h5(path, episodes):
    with h5py.File(path, "w") as f:
        for ep, eps in episodes.items():
            f.create_group(f"episode_{ep:04d}").create_dataset(
                "epsilon", data=np.array(eps, dtype=np.float32))


def test_train_end_epsilon_reads_the_floor(tmp_path):
    p = tmp_path / "r.h5"
    _h5(p, {289: [0.2, 0.1], 290: [0.5, 0.01, 0.01]})
    assert train_end_epsilon(str(p), 290, 0.01) == 0.01


def test_train_end_epsilon_above_floor_raises(tmp_path):
    p = tmp_path / "r.h5"
    _h5(p, {290: [0.01, 0.02]})
    with pytest.raises(ValueError, match="not the floor"):
        train_end_epsilon(str(p), 290, 0.01)


def test_train_end_epsilon_missing_episode_or_file_raises(tmp_path):
    p = tmp_path / "r.h5"
    _h5(p, {289: [0.01]})
    with pytest.raises(ValueError, match="episode_0290"):
        train_end_epsilon(str(p), 290, 0.01)
    with pytest.raises(FileNotFoundError, match="does not carry epsilon"):
        train_end_epsilon(str(tmp_path / "none.h5"), 290, 0.01)
