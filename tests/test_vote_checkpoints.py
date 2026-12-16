import ast
import pathlib

import numpy as np
import pytest
import torch

from src.agent import Agent
from src.determinism import apply_determinism_settings
from src.instrument_trace import TraceWriter, checkpoint_digest
from src.vote_checkpoints import (check_vote_config, choose_voted, engaged_line, load_voters,
                                  vote, vote_model_nums)

MAIN_PY = pathlib.Path(__file__).resolve().parent.parent / "rl_code" / "Main.py"
OBS = 31
NUMS = [250, 260, 270, 280, 290]


@pytest.mark.parametrize("config", [{}, {"TEST_VOTE_MODEL_NUMS": None}])
def test_absent_or_none_is_off(config):
    assert vote_model_nums(config) is None


def test_list_of_ints_is_on_and_sorted():
    assert vote_model_nums({"TEST_VOTE_MODEL_NUMS": [290, 250, 270]}) == [250, 270, 290]


@pytest.mark.parametrize("bad,match", [
    ([], "at least 2"), ([290], "at least 2"), ([250, 250], "duplicate"),
    ([250, 250, 290], "duplicate"), ("250,290", "list of ints"), (290, "list of ints"),
    ((250, 290), "list of ints"), ([250, 290.0], "list of ints"), ([250, True], "list of ints"),
    ([250, "290"], "list of ints"), (False, "list of ints"),
])
def test_bad_values_raise(bad, match):
    with pytest.raises(ValueError, match=match):
        vote_model_nums({"TEST_VOTE_MODEL_NUMS": bad})


def _cfg(**overrides):
    cfg = {"LEARNING_SCHEME": "DDQN", "MODEL_NUM": 290}
    cfg.update(overrides)
    return cfg


def test_check_vote_config_accepts_the_cert_configuration():
    check_vote_config(NUMS, _cfg(), True, False, False)
    check_vote_config(NUMS, _cfg(LEARNING_SCHEME="DQN"), True, False, False)


@pytest.mark.parametrize("cfg,test,indep,act,match", [
    (_cfg(), False, False, False, "requires test mode"),
    (_cfg(LEARNING_SCHEME="DDPG"), True, False, False, "DQN/DDQN"),
    (_cfg(LEARNING_SCHEME="TD3"), True, False, False, "DQN/DDQN"),
    (_cfg(), True, True, False, "independent_learning"),
    (_cfg(), True, False, True, "TEST_ACT_AS_TRAIN"),
    (_cfg(MODEL_NUM=280), True, False, False, "MODEL_NUM 280 != max"),
    (_cfg(MODEL_NUM="290"), True, False, False, "MODEL_NUM '290' != max"),
    (_cfg(BATCHED_ACTOR_FORWARD=True), True, False, False, "BATCHED_ACTOR_FORWARD"),
    (_cfg(GSP_ACTION_CONDITIONED=True), True, False, False, "GSP_ACTION_CONDITIONED"),
])
def test_check_vote_config_raises(cfg, test, indep, act, match):
    with pytest.raises(ValueError, match=match):
        check_vote_config(NUMS, cfg, test, indep, act)


def test_vote_clear_majority():
    assert vote([3, 1, 3, 3, 1]) == (3, 3)


def test_vote_unanimous():
    assert vote([4, 4, 4, 4, 4]) == (4, 5)


def test_vote_tie_goes_to_most_recent_checkpoint_among_tied_actions():
    assert vote([1, 2, 1, 2]) == (2, 2)
    assert vote([2, 1, 2, 1]) == (1, 2)


def test_vote_tie_skips_a_most_recent_checkpoint_that_voted_for_a_non_tied_action():
    assert vote([1, 2, 2, 1, 5]) == (1, 2)
    assert vote([2, 1, 1, 2, 5]) == (2, 2)


def test_vote_all_different_takes_the_most_recent():
    assert vote([0, 1, 2]) == (2, 1)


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


def _state(agent, seed=0):
    obs = np.random.default_rng(seed).normal(size=OBS).astype(np.float32)
    return agent.make_agent_state(obs, heading_gsp=np.zeros(1, dtype=np.float32))


def _save_checkpoints(agent, models_dir, nums, same=()):
    q = agent.networks["q_eval"]
    original = {k: v.clone() for k, v in q.state_dict().items()}
    for n, k in enumerate(nums):
        with torch.no_grad():
            for p in q.parameters():
                p.add_(0.0 if k in same else 0.05 * (n + 1) * torch.randn_like(p))
        q.save_checkpoint(str(models_dir / f"Episode_{k}"))
        q.load_state_dict(original)
    q.load_checkpoint(str(models_dir / f"Episode_{max(nums)}"))


def _models(tmp_path, agent, nums=NUMS, same=()):
    models = tmp_path / "Models"
    models.mkdir(parents=True)
    _save_checkpoints(agent, models, nums, same)
    return models


def test_load_voters_builds_one_network_per_checkpoint(tmp_path):
    agent = _agent()
    models = _models(tmp_path, agent)
    voters, digests = load_voters(agent, str(models / "Episode_290"), NUMS)
    assert len(voters) == len(NUMS) and list(digests) == NUMS
    assert all(v is not agent.networks["q_eval"] for v in voters)
    for k, v in zip(NUMS, voters):
        file_sd = torch.load(models / f"Episode_{k}_DDQN", map_location="cpu")
        assert digests[k] == checkpoint_digest({"DDQN": file_sd})
        assert digests[k] == checkpoint_digest({"DDQN": v.state_dict()})
    assert digests[290] == checkpoint_digest({"DDQN": agent.networks["q_eval"].state_dict()})
    assert len(set(digests.values())) == len(NUMS)


def test_load_voters_accepts_trailing_slash_model_path(tmp_path):
    agent = _agent()
    models = _models(tmp_path, agent, [280, 290])
    _, digests = load_voters(agent, str(models / "Episode_290") + "/", [280, 290])
    assert list(digests) == [280, 290]


def test_load_voters_missing_actor_file_names_it(tmp_path):
    agent = _agent()
    models = _models(tmp_path, agent, [270, 290])
    with pytest.raises(FileNotFoundError, match="Episode_280_DDQN"):
        load_voters(agent, str(models / "Episode_290"), [270, 280, 290])


def test_load_voters_identical_digests_raise(tmp_path):
    agent = _agent()
    models = _models(tmp_path, agent, [270, 280, 290], same=(270, 280))
    with pytest.raises(ValueError, match="identical"):
        load_voters(agent, str(models / "Episode_290"), [270, 280, 290])


def test_load_voters_head_network_must_be_the_model_num_checkpoint(tmp_path):
    agent = _agent()
    models = _models(tmp_path, agent, [280, 290])
    agent.networks["q_eval"].load_checkpoint(str(models / "Episode_280"))
    with pytest.raises(RuntimeError, match="MODEL_NUM"):
        load_voters(agent, str(models / "Episode_290"), [280, 290])


@pytest.mark.parametrize("key,attr", [("EVAL_EPSILON", "eval_epsilon"),
                                      ("BOLTZMANN_TEMPERATURE", "boltzmann_temperature")])
def test_load_voters_rejects_test_time_action_noise(tmp_path, key, attr):
    agent = _agent(_config(**{key: 0.1}))
    assert getattr(agent, attr) == 0.1
    models = _models(tmp_path, agent, [280, 290])
    with pytest.raises(ValueError, match=key):
        load_voters(agent, str(models / "Episode_290"), [280, 290])


class _FixedNet:
    device = "cpu"

    def __init__(self, action, n=6):
        self.q = torch.zeros(n)
        self.q[action] = 1.0
        self.seen = []

    def forward(self, state):
        self.seen.append(state.clone())
        return self.q


def test_choose_voted_feeds_every_voter_the_same_input_and_takes_the_vote():
    agent = _agent()
    state = _state(agent)
    voters = [_FixedNet(a) for a in (1, 4, 1, 4, 2)]
    actions, action_num, top = choose_voted(agent, voters, state, False)
    assert (action_num, top) == (4, 2)
    assert np.array_equal(actions, agent.parse_action(4)) and agent.failed is False
    for v in voters:
        assert len(v.seen) == 1
        assert torch.equal(v.seen[0], torch.tensor(state, dtype=torch.float))


@pytest.mark.parametrize("failure", [True, [1], np.array([True])])
def test_choose_voted_failure_matches_the_single_network_path(failure):
    agent = _agent()
    state = _state(agent)
    voters = [_FixedNet(0), _FixedNet(1)]
    expected = agent.choose_agent_action(state, failure, True)
    assert agent.failed is True
    agent.failed = False
    actions, action_num, top = choose_voted(agent, voters, state, failure)
    assert (actions, action_num) == expected and top == 0 and agent.failed is True
    assert all(v.seen == [] for v in voters)


def test_choose_voted_with_the_head_network_alone_matches_the_greedy_single_path(tmp_path):
    agent = _agent()
    models = _models(tmp_path, agent, [280, 290])
    voters, _ = load_voters(agent, str(models / "Episode_290"), [280, 290])
    for seed in range(20):
        state = _state(agent, seed)
        single = agent.choose_agent_action(state, False, True)
        head_only = choose_voted(agent, [voters[1], voters[1]], state, False)
        assert np.array_equal(head_only[0], single[0])
        assert head_only[1:] == (single[1], 2)


def _rng_states():
    return np.random.get_state()[1].copy(), torch.get_rng_state().clone()


def _voted_actions(tmp_path, seed):
    apply_determinism_settings(seed=seed, enabled=False)
    agent = _agent()
    models = _models(tmp_path, agent)
    voters, _ = load_voters(agent, str(models / "Episode_290"), NUMS)
    before = _rng_states()
    out = [choose_voted(agent, voters, _state(agent, s), False)[1:] for s in range(30)]
    after = _rng_states()
    assert np.array_equal(before[0], after[0]) and torch.equal(before[1], after[1])
    return out


def test_vote_is_deterministic_and_draws_no_random_numbers(tmp_path):
    a = _voted_actions(tmp_path / "a", 2000)
    b = _voted_actions(tmp_path / "b", 2000)
    assert a == b
    assert len({x[0] for x in a}) > 1


def test_engaged_line_format():
    line = engaged_line([280, 290], 290, {280: "ab", 290: "cd"})
    assert line == "TEST_VOTE_MODEL_NUMS ENGAGED nums=[280, 290] head=290 digests=280:ab,290:cd"


def test_trace_vote_top_count_only_when_voting(tmp_path):
    def act(w, **kw):
        w.record_act(1, 0, 1, np.zeros(3), None, None, True, None, None, "none",
                     actor_action=2, actor_greedy=1, **kw)

    off = TraceWriter(str(tmp_path / "off"), 5)
    act(off)
    assert "vote_top_count" not in np.load(off.close())
    with pytest.raises(ValueError, match="vote_top_count"):
        act(TraceWriter(str(tmp_path / "off2"), 5), vote_top_count=3)
    on = TraceWriter(str(tmp_path / "on"), 5, vote=True)
    act(on, vote_top_count=3)
    tr = np.load(on.close())
    assert tr["vote_top_count"].tolist() == [3] and tr["vote_top_count"].dtype == np.int64
    with pytest.raises(ValueError, match="vote_top_count"):
        act(TraceWriter(str(tmp_path / "on2"), 5, vote=True))


def _main_text():
    return MAIN_PY.read_text()


def test_main_validates_the_key_before_any_model_is_built():
    text = _main_text()
    assert "_vote_nums = vote_model_nums(config)" in text
    assert ("check_vote_config(_vote_nums, config, args.test, args.independent_learning, "
            "_act_as_train)") in text
    assert text.index("check_vote_config(") < text.index("Agent.Agent(")
    assert text.index("_act_as_train = act_as_train_enabled") < text.index("check_vote_config(")


def test_main_loads_voters_after_the_checkpoint_and_logs_engaged():
    text = _main_text()
    block = text[text.index("if _vote_nums is not None:\n    _vote_voters"):
                 text.index("if _arm_slot is None:")]
    assert "load_voters(model, model_file_path, _vote_nums)" in block
    assert "engaged_line(_vote_nums, config['MODEL_NUM'], _vote_digests)" in block
    assert text.index("model.load_model(model_file_path)") < text.index("load_voters(")
    assert "TraceWriter(_trace_path, _trace_max_steps, vote=_vote_voters is not None)" in text


def _acting_if():
    tree = ast.parse(_main_text())
    for node in ast.walk(tree):
        if (isinstance(node, ast.If) and ast.unparse(node.test) == "_actcond"
                and node.orelse and isinstance(node.orelse[0], ast.If)):
            return node
    raise AssertionError("acting branch not found")


def test_only_the_per_robot_path_votes_and_the_other_paths_are_rejected_by_the_key():
    top = _acting_if()
    batched = top.orelse[0]
    assert ast.unparse(batched.test).startswith("_batched_actor_forward and")
    loop = batched.orelse[0]
    assert isinstance(loop, ast.For)
    branch = loop.body[0]
    assert ast.unparse(branch.test) == "args.independent_learning"
    voted = branch.orelse[0]
    assert ast.unparse(voted.test) == "_vote_voters is not None"
    assert ast.unparse(voted.body[0]) == (
        "(action, action_num, _vote_top[i]) = choose_voted(model, _vote_voters, "
        "agent_states[i], failures[i])")
    assert ast.unparse(voted.orelse[0]) == (
        "(action, action_num) = model.choose_agent_action(agent_states[i], failures[i], "
        "act_test_mode)")
    for path in (ast.unparse(top.body), ast.unparse(batched.body)):
        assert "choose_voted" not in path
    for key in ("GSP_ACTION_CONDITIONED", "BATCHED_ACTOR_FORWARD"):
        with pytest.raises(ValueError, match=key):
            check_vote_config(NUMS, _cfg(**{key: True}), True, False, False)


def test_main_trace_records_the_voted_action_and_top_count():
    text = _main_text()
    assert "_vote_top = [None] * Utility.params['num_robots']" in text
    call = text[text.index("_trace.record_act("):text.index("old_failures = failures[:]")]
    assert "actor_action=actions[i]," in call
    assert "actor_greedy=model.DQN_DDQN_choose_action(\n" in call
    assert "agent_states[i], model.networks)" in call
    assert "vote_top_count=_vote_top[i]" in call


def test_load_voters_are_frozen_eval_copies_and_the_live_network_is_untouched(tmp_path):
    agent = _agent()
    models = _models(tmp_path, agent, [280, 290])
    q = agent.networks["q_eval"]
    q.train()
    flags = [p.requires_grad for p in q.parameters()]
    assert q.training and all(flags)
    voters, _ = load_voters(agent, str(models / "Episode_290"), [280, 290])
    for v in voters:
        assert v.training is False
        assert not any(p.requires_grad for p in v.parameters())
    assert q.training is True
    assert [p.requires_grad for p in q.parameters()] == flags


@pytest.mark.parametrize("broken", ["eval", "requires_grad_"])
def test_load_voters_raises_if_a_voter_stays_trainable(tmp_path, monkeypatch, broken):
    agent = _agent()
    models = _models(tmp_path, agent, [280, 290])
    monkeypatch.setattr(type(agent.networks["q_eval"]), broken, lambda self, *a: self)
    with pytest.raises(RuntimeError, match="training mode or trainable"):
        load_voters(agent, str(models / "Episode_290"), [280, 290])
