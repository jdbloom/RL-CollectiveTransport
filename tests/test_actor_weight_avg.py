import ast
import pathlib
import random

import h5py
import numpy as np
import pytest
import torch

from src import actor_weight_avg
from src.actor_weight_avg import (ActorWeightAverage, avg_decays, avg_tag, decay_tag,
                                  load_avg_actor, tag_engaged_line)
from src.determinism import apply_determinism_settings
from src.hdf5_logger import HDF5Logger
from src.instrument_trace import checkpoint_digest
from tests.test_vote_checkpoints import _agent, _config

MAIN_PY = pathlib.Path(__file__).resolve().parent.parent / "rl_code" / "Main.py"
KEY = "ACTOR_WEIGHT_AVG_DECAYS"
TEST_KEY = "TEST_ACTOR_AVG_TAG"


def _cfg(**overrides):
    cfg = {"LEARNING_SCHEME": "DDQN"}
    cfg.update(overrides)
    return cfg


@pytest.mark.parametrize("config", [{}, {KEY: None}])
def test_decays_absent_or_none_is_off(config):
    assert avg_decays({**_cfg(), **config}, False, False) is None


def test_decays_valid_list_is_on_in_order():
    assert avg_decays(_cfg(**{KEY: [0.99999, 0.9999]}), False, False) == [0.99999, 0.9999]
    assert avg_decays(_cfg(LEARNING_SCHEME="DQN", **{KEY: [0.5]}), False, False) == [0.5]


@pytest.mark.parametrize("bad,match", [
    ([], "non-empty list"), ([0.0], "non-empty list"), ([1.0], "non-empty list"),
    ([-0.5], "non-empty list"), ([1.5], "non-empty list"), ([1], "non-empty list"),
    ([True], "non-empty list"), (["0.9"], "non-empty list"), ("0.9", "non-empty list"),
    (0.9, "non-empty list"), ((0.9,), "non-empty list"), ([0.9, None], "non-empty list"),
    ([0.9, 0.9], "duplicate"), ([1e-05], "'0.<digits>' form"),
])
def test_decays_bad_values_raise(bad, match):
    with pytest.raises(ValueError, match=match):
        avg_decays(_cfg(**{KEY: bad}), False, False)


@pytest.mark.parametrize("cfg,test,indep,match", [
    (_cfg(**{KEY: [0.9]}), True, False, "training key"),
    (_cfg(LEARNING_SCHEME="DDPG", **{KEY: [0.9]}), False, False, "DQN/DDQN"),
    (_cfg(LEARNING_SCHEME="TD3", **{KEY: [0.9]}), False, False, "DQN/DDQN"),
    (_cfg(**{KEY: [0.9]}), False, True, "independent_learning"),
])
def test_decays_unsupported_setups_raise(cfg, test, indep, match):
    with pytest.raises(ValueError, match=match):
        avg_decays(cfg, test, indep)


def test_decays_tag_collision_raises(monkeypatch):
    monkeypatch.setattr(actor_weight_avg, "decay_tag", lambda d: "9")
    with pytest.raises(ValueError, match="colliding file tags"):
        avg_decays(_cfg(**{KEY: [0.9, 0.99]}), False, False)


def test_decay_tag_drops_the_leading_zero_point():
    assert decay_tag(0.9999) == "9999"
    assert decay_tag(0.99999) == "99999"
    assert decay_tag(0.5) == "5"


@pytest.mark.parametrize("config", [{}, {TEST_KEY: None}])
def test_tag_absent_or_none_is_off(config):
    assert avg_tag({**_cfg(), **config}, False, False, False, None) is None


def test_tag_valid_string_is_on():
    assert avg_tag(_cfg(**{TEST_KEY: "99999"}), True, False, False, None) == "99999"


@pytest.mark.parametrize("value,test,indep,act,vote,match", [
    (99999, True, False, False, None, "string of digits"),
    ("0.99999", True, False, False, None, "string of digits"),
    ("", True, False, False, None, "string of digits"),
    (["99999"], True, False, False, None, "string of digits"),
    ("99999", False, False, False, None, "requires test mode"),
    ("99999", True, True, False, None, "independent_learning"),
    ("99999", True, False, True, None, "TEST_ACT_AS_TRAIN"),
    ("99999", True, False, False, [280, 290], "TEST_VOTE_MODEL_NUMS"),
])
def test_tag_bad_values_and_setups_raise(value, test, indep, act, vote, match):
    with pytest.raises(ValueError, match=match):
        avg_tag(_cfg(**{TEST_KEY: value}), test, indep, act, vote)


def test_tag_rejects_non_dqn_actor():
    with pytest.raises(ValueError, match="DQN/DDQN"):
        avg_tag(_cfg(LEARNING_SCHEME="DDPG", **{TEST_KEY: "9"}), True, False, False, None)


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(2))
        self.register_buffer("n", torch.tensor(0))


def test_update_formula_on_floats_and_copy_on_non_floats():
    net = _Net()
    avg = ActorWeightAverage(net, [0.5, 0.75])
    with torch.no_grad():
        net.w.fill_(3.0)
        net.n += 5
    avg.after_learn(net, 7, 8)
    assert torch.equal(avg.averages[0.5]["w"], torch.full((2,), 2.0))
    assert torch.equal(avg.averages[0.75]["w"], torch.full((2,), 1.5))
    for d in (0.5, 0.75):
        assert avg.averages[d]["n"].item() == 5 and avg.averages[d]["n"].dtype == torch.int64
    with torch.no_grad():
        net.n += 1
        net.w.fill_(0.0)
    assert avg.averages[0.5]["n"].item() == 5
    assert torch.equal(avg.averages[0.5]["w"], torch.full((2,), 2.0))
    assert avg.updates == 1


def test_no_step_means_no_update_and_bad_counter_moves_raise():
    net = _Net()
    avg = ActorWeightAverage(net, [0.5])
    with torch.no_grad():
        net.w.fill_(3.0)
    avg.after_learn(net, 4, 4)
    assert avg.updates == 0 and torch.equal(avg.averages[0.5]["w"], torch.ones(2))
    for before, after in ((4, 6), (4, 3)):
        with pytest.raises(RuntimeError, match="expected 0 or 1"):
            avg.after_learn(net, before, after)
    assert avg.updates == 0


def test_averages_start_as_exact_copies_not_aliases():
    agent = _agent()
    q = agent.networks["q_eval"]
    avg = ActorWeightAverage(q, [0.9])
    for k, v in q.state_dict().items():
        a = avg.averages[0.9][k]
        assert a.dtype == torch.float64
        assert a.device == (torch.device("cpu") if v.device.type == "mps" else v.device)
        assert torch.equal(a, v.cpu().double())
        assert a.data_ptr() != v.data_ptr()
    assert all(v.dtype == torch.float32 and v.device.type == q.device.type
               for v in q.state_dict().values())


def test_float64_accumulation_keeps_tracking_tiny_differences():
    net = _Net()
    avg = ActorWeightAverage(net, [0.99999])
    with torch.no_grad():
        net.w.fill_(1.0001)
    n, d = 200_000, 0.99999
    for step in range(n):
        avg.after_learn(net, step, step + 1)
    avg0, cur = 1.0, float(net.w[0])
    expected = cur + (avg0 - cur) * d ** n
    got = avg.averages[d]["w"]
    assert torch.allclose(got.double(), torch.full((2,), expected, dtype=torch.float64),
                          rtol=0, atol=1e-7), (got, expected)
    assert got.dtype == torch.float64


OBS = 32
EARLY_LEARNS = 3
STEPS = 12


def _store(agent, rng, n):
    gsp_in = agent.gsp_network_input
    for _ in range(n):
        agent.store_agent_transition(
            rng.standard_normal(OBS).astype(np.float32), (int(rng.integers(0, 9)),),
            float(rng.standard_normal()), rng.standard_normal(OBS).astype(np.float32), False)
        agent.store_gsp_transition(
            rng.standard_normal(gsp_in).astype(np.float32),
            rng.standard_normal(1).astype(np.float32), 0.0,
            rng.standard_normal(gsp_in).astype(np.float32), False)


def _cpu(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def _train(seed, decays):
    """Drive a real DDQN+GSP actor: learn() calls before the replay is ready (no step), then
    STEPS actor steps with the GSP head stepping every 2nd actor step."""
    apply_determinism_settings(seed=seed, enabled=False)
    agent = _agent(_config(GSP_LEARNING_FREQUENCY=2))
    q = agent.networks["q_eval"]
    avg = None if decays is None else ActorWeightAverage(q, decays)
    snaps = [_cpu(q)]
    head0 = _cpu(agent.gsp_networks["actor"])
    rng = np.random.default_rng(seed + 1)

    def learn():
        before = agent.networks["learn_step_counter"]
        agent.learn()
        if avg is not None:
            avg.after_learn(q, before, agent.networks["learn_step_counter"])
        if agent.networks["learn_step_counter"] != before:
            snaps.append(_cpu(q))

    _store(agent, rng, 4)
    for _ in range(EARLY_LEARNS):
        learn()
    early = None if avg is None else (avg.updates, {d: {k: v.clone() for k, v in a.items()}
                                                   for d, a in avg.averages.items()})
    _store(agent, rng, 40)
    for _ in range(STEPS):
        learn()
    rng_state = (random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state())
    head_moved = any(not torch.equal(v, head0[k])
                     for k, v in _cpu(agent.gsp_networks["actor"]).items())
    return agent, avg, snaps, early, rng_state, head_moved


def _nets(agent):
    nets = {"q_eval": agent.networks["q_eval"], "q_next": agent.networks["q_next"]}
    nets.update({f"gsp_{k}": agent.gsp_networks[k]
                 for k in ("actor", "target_actor", "critic", "target_critic")})
    return {name: _cpu(net) for name, net in nets.items()}


def test_passive_on_and_off_give_identical_networks_and_rng_streams():
    off, _, snaps_off, _, rng_off, head_moved = _train(2000, None)
    on, avg, snaps_on, _, rng_on, _ = _train(2000, [0.99999, 0.9999, 0.5])
    assert head_moved and len(snaps_off) == STEPS + 1
    a, b = _nets(off), _nets(on)
    for name in a:
        for k in a[name]:
            assert torch.equal(a[name][k], b[name][k]), (name, k)
    for x, y in zip(snaps_off, snaps_on):
        assert all(torch.equal(x[k], y[k]) for k in x)
    assert rng_off[0] == rng_on[0] and np.array_equal(rng_off[1], rng_on[1])
    assert torch.equal(rng_off[2], rng_on[2])
    assert off.networks["learn_step_counter"] == on.networks["learn_step_counter"] == STEPS
    assert off.epsilon == on.epsilon
    q = on.networks["q_eval"]
    assert q.training and all(p.requires_grad for p in q.parameters())
    assert avg.updates == STEPS


def test_update_only_on_actor_steps_and_matches_the_formula_computed_independently():
    agent, avg, snaps, early, _, _ = _train(2001, [0.5, 0.9])
    updates, before = early
    assert updates == 0
    for d in (0.5, 0.9):
        assert all(torch.equal(before[d][k].cpu(), snaps[0][k]) for k in snaps[0])
    assert avg.updates == STEPS == len(snaps) - 1
    for d in (0.5, 0.9):
        expected = {k: v.double() for k, v in snaps[0].items()}
        for s in snaps[1:]:
            expected = {k: d * expected[k] + (1 - d) * s[k].double() for k in expected}
        got = {k: v.detach().cpu() for k, v in avg.averages[d].items()}
        for k in expected:
            assert got[k].dtype == torch.float64
            assert torch.allclose(got[k], expected[k], rtol=0, atol=1e-12), (d, k)
        assert any(not torch.allclose(got[k], snaps[-1][k].double()) for k in got)
        assert any(not torch.allclose(got[k], snaps[0][k].double()) for k in got)


def test_save_writes_one_file_per_decay_next_to_the_raw_checkpoint(tmp_path):
    agent = _agent()
    q = agent.networks["q_eval"]
    avg = ActorWeightAverage(q, [0.99999, 0.9999])
    with torch.no_grad():
        for p in q.parameters():
            p.add_(1.0)
    avg.after_learn(q, 0, 1)
    prefix = str(tmp_path / "Episode_10")
    files = avg.save(prefix, q.name)
    assert files == [prefix + "_DDQN_avg_99999", prefix + "_DDQN_avg_9999"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Episode_10_DDQN_avg_9999",
                                                         "Episode_10_DDQN_avg_99999"]
    for d, f in zip((0.99999, 0.9999), files):
        sd = torch.load(f, map_location="cpu")
        assert list(sd) == list(q.state_dict())
        for k, v in q.state_dict().items():
            assert sd[k].dtype == v.dtype == torch.float32
            assert torch.equal(sd[k], avg.averages[d][k].cpu().to(v.dtype))


def test_engaged_line_and_h5_update_count(tmp_path):
    avg = ActorWeightAverage(_Net(), [0.99999, 0.9999])
    assert avg.engaged_line() == "ACTOR_WEIGHT_AVG_DECAYS ENGAGED decays=[0.99999, 0.9999]"
    h5 = tmp_path / "run.h5"
    logger = HDF5Logger(str(h5), count_episodes=False)
    avg.write_h5(str(h5))
    logger.write_episode(0)
    with h5py.File(h5, "r") as f:
        assert f.attrs["actor_weight_avg_updates"] == 0
        assert f.attrs["actor_weight_avg_decays"].tolist() == [0.99999, 0.9999]
    avg.after_learn(_Net(), 0, 1)
    avg.after_learn(_Net(), 1, 2)
    avg.write_h5(str(h5))
    logger.write_episode(1)
    with h5py.File(h5, "r", swmr=True) as f:
        assert f.attrs["actor_weight_avg_updates"] == 2
        assert list(f) == ["episode_0000", "episode_0001"]


def _checkpoint_with_avg(tmp_path, tag="99999", same=False):
    src = _agent()
    prefix = str(tmp_path / "Episode_290")
    src.save_model(prefix)
    q = src.networks["q_eval"]
    with torch.no_grad():
        for p in q.parameters():
            p.add_(0.0 if same else 0.01)
    torch.save(q.state_dict(), f"{prefix}_DDQN_avg_{tag}")
    return prefix


def _loaded(prefix):
    agent = _agent()
    agent.load_model(prefix)
    return agent


def test_load_avg_actor_replaces_only_the_acting_weights(tmp_path):
    prefix = _checkpoint_with_avg(tmp_path)
    agent = _loaded(prefix)
    before = _nets(agent)
    raw_file = torch.load(prefix + "_DDQN", map_location="cpu")
    avg_file = torch.load(prefix + "_DDQN_avg_99999", map_location="cpu")
    digest, raw = load_avg_actor(agent, prefix, "99999")
    after = _nets(agent)
    assert raw == checkpoint_digest({"DDQN": raw_file})
    assert digest == checkpoint_digest({"DDQN": avg_file}) != raw
    assert digest == checkpoint_digest({"DDQN": agent.networks["q_eval"].state_dict()})
    assert all(torch.equal(after["q_eval"][k], avg_file[k]) for k in avg_file)
    for name in before:
        if name != "q_eval":
            assert all(torch.equal(before[name][k], after[name][k]) for k in before[name]), name
    q = agent.networks["q_eval"]
    assert q.training is False and not any(p.requires_grad for p in q.parameters())


def test_load_avg_actor_missing_file_names_it(tmp_path):
    prefix = _checkpoint_with_avg(tmp_path)
    with pytest.raises(FileNotFoundError, match="Episode_290_DDQN_avg_9999 not found"):
        load_avg_actor(_loaded(prefix), prefix, "9999")


def test_load_avg_actor_equal_digests_raise(tmp_path):
    prefix = _checkpoint_with_avg(tmp_path, same=True)
    with pytest.raises(ValueError, match="same weights as the raw checkpoint"):
        load_avg_actor(_loaded(prefix), prefix, "99999")


@pytest.mark.parametrize("broken", ["eval", "requires_grad_"])
def test_load_avg_actor_raises_if_the_network_stays_trainable(tmp_path, monkeypatch, broken):
    prefix = _checkpoint_with_avg(tmp_path)
    agent = _loaded(prefix)
    monkeypatch.setattr(type(agent.networks["q_eval"]), broken, lambda self, *a: self)
    with pytest.raises(RuntimeError, match="training mode or trainable"):
        load_avg_actor(agent, prefix, "99999")


def test_tag_engaged_line_format():
    assert tag_engaged_line("99999", "ab", "cd") == (
        "TEST_ACTOR_AVG_TAG ENGAGED tag=99999 digest=ab raw_digest=cd")


def _main_text():
    return MAIN_PY.read_text()


def test_main_validates_both_keys_before_any_model_is_built():
    text = _main_text()
    assert "_avg_decays = avg_decays(config, args.test, args.independent_learning)" in text
    assert ("_avg_tag = avg_tag(config, args.test, args.independent_learning, _act_as_train, "
            "_vote_nums)") in text
    assert text.index("_vote_nums = vote_model_nums(config)") < text.index("_avg_tag = avg_tag(")
    assert text.index("_avg_tag = avg_tag(") < text.index("Agent.Agent(")
    assert text.index("_avg_decays = avg_decays(") < text.index("Agent.Agent(")


def test_main_builds_the_average_in_training_and_loads_the_tag_after_the_checkpoint():
    text = _main_text()
    block = text[text.index("_actor_avg = None"):text.index("if _arm_slot is None:")]
    assert "_actor_avg = ActorWeightAverage(model.networks['q_eval'], _avg_decays)" in block
    assert 'log.info("%s", _actor_avg.engaged_line())' in block
    assert "load_avg_actor(model, model_file_path, _avg_tag)" in block
    assert "tag_engaged_line(_avg_tag, _avg_digest, _avg_raw_digest)" in block
    assert text.index("model.load_model(model_file_path)") < text.index("load_avg_actor(")
    assert text.index("load_avg_actor(") < text.index("_trace = TraceWriter(")


def _learn_blocks():
    tree = ast.parse(_main_text())
    return [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
            and ast.unparse(n.value).endswith(".learn()")]


def test_main_hooks_the_average_right_after_the_shared_learn_call_only():
    text = _main_text()
    assert sorted(ast.unparse(c.value) for c in _learn_blocks()) == ["model.learn()",
                                                                     "models[i].learn()"]
    hook = ("_avg_step = model.networks['learn_step_counter']\n"
            "                                loss = model.learn()\n"
            "                                if _actor_avg is not None:\n"
            "                                    _actor_avg.after_learn(model.networks['q_eval'], "
            "_avg_step,\n"
            "                                                           "
            "model.networks['learn_step_counter'])\n")
    assert hook in text
    assert text.count("after_learn(") == 1


def test_main_saves_the_averages_next_to_the_raw_checkpoint_and_records_the_count():
    text = _main_text()
    save = text[text.index("model.save_model(path)"):text.index("if not args.no_print:\n"
                                                                "                                "
                                                                "print('reward last 10 eps")]
    assert "_avg_files = _actor_avg.save(\n" in save
    assert "path, model.networks['q_eval'].name)" in save
    assert "_actor_avg.write_h5(hdf5_path)" in save
    assert 'log.info("ACTOR_WEIGHT_AVG saved episode=%d updates=%d "' in save
    assert "ep_counter, _actor_avg.updates," in save
