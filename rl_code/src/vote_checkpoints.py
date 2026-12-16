"""TEST_VOTE_MODEL_NUMS: a --test run whose robots act by majority vote of the greedy actions
of several saved actor checkpoints of one training run. The MODEL_NUM checkpoint supplies
everything else (GSP head, feature statistics, trace, ablation); the extra actor networks are
used for voting only."""
import copy
import os
from collections import Counter

from src.instrument_trace import checkpoint_digest

KEY = 'TEST_VOTE_MODEL_NUMS'


def vote_model_nums(config: dict):
    value = config.get(KEY)
    if value is None:
        return None
    if not isinstance(value, list) or not all(
            isinstance(k, int) and not isinstance(k, bool) for k in value):
        raise ValueError(f"{KEY} must be a list of ints, got {value!r}")
    if len(set(value)) != len(value):
        raise ValueError(f"{KEY} has duplicate checkpoints: {value!r}")
    if len(value) < 2:
        raise ValueError(f"{KEY} needs at least 2 checkpoints, got {value!r}")
    return sorted(value)


def check_vote_config(nums, config: dict, test: bool, independent_learning: bool,
                      act_as_train: bool) -> None:
    if not test:
        raise ValueError(f"{KEY} requires test mode (--test)")
    if config['LEARNING_SCHEME'] not in ('DQN', 'DDQN'):
        raise ValueError(f"{KEY} supports only the DQN/DDQN actor, got {config['LEARNING_SCHEME']}")
    if independent_learning:
        raise ValueError(f"{KEY} requires the shared CTDE model (--independent_learning off)")
    if act_as_train:
        raise ValueError(f"{KEY} conflicts with TEST_ACT_AS_TRAIN")
    for key in ('GSP_ACTION_CONDITIONED', 'BATCHED_ACTOR_FORWARD'):
        if bool(config.get(key, False)):
            raise ValueError(f"{KEY} does not support {key} (its action path does not vote)")
    if config.get('MODEL_NUM') != max(nums):
        raise ValueError(f"{KEY}: MODEL_NUM {config.get('MODEL_NUM')!r} != max({nums}) "
                         f"= {max(nums)}")


def load_voters(model, model_file_path: str, nums):
    """One copy of the MODEL_NUM q_eval per listed checkpoint, loaded from Episode_<k>_<name>
    by the network's own load_checkpoint. Returns (voters ascending by k, {k: digest})."""
    for key, value in (('EVAL_EPSILON', model.eval_epsilon),
                       ('BOLTZMANN_TEMPERATURE', model.boltzmann_temperature)):
        if value > 0:
            raise ValueError(f"{KEY} votes greedy actions; conflicts with {key}={value}")
    q_eval = model.networks['q_eval']
    model_dir = os.path.dirname(os.path.normpath(model_file_path))
    prefixes = [os.path.join(model_dir, f"Episode_{k}") for k in nums]
    for prefix in prefixes:
        path = f"{prefix}_{q_eval.name}"
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{KEY}: actor checkpoint {path} not found")
    voters, digests = [], {}
    for k, prefix in zip(nums, prefixes):
        net = copy.deepcopy(q_eval)
        net.load_checkpoint(prefix)
        net.eval()
        net.requires_grad_(False)
        if net.training or any(p.requires_grad for p in net.parameters()):
            raise RuntimeError(f"{KEY}: voter Episode_{k} is in training mode or trainable")
        voters.append(net)
        digests[k] = checkpoint_digest({q_eval.name: net.state_dict()})
    by_digest = {}
    for k, d in digests.items():
        by_digest.setdefault(d, []).append(k)
    same = [ks for ks in by_digest.values() if len(ks) > 1]
    if same:
        raise ValueError(f"{KEY}: checkpoints {same} have identical actor weights")
    head = checkpoint_digest({q_eval.name: q_eval.state_dict()})
    if digests[max(nums)] != head:
        raise RuntimeError(f"{KEY}: loaded actor is not the MODEL_NUM={max(nums)} checkpoint")
    return voters, digests


def vote(choices):
    """choices ordered by ascending checkpoint number. Most votes wins; a tie goes to the
    most recent checkpoint that voted for one of the tied actions. Returns (action, votes)."""
    counts = Counter(choices)
    top = max(counts.values())
    for action in reversed(choices):
        if counts[action] == top:
            return action, top


def choose_voted(model, voters, observation, failures):
    if failures:
        model.failed = True
        return model.failure_action, model.failure_action_code, 0
    model.failed = False
    action_num, top = vote([model.DQN_DDQN_choose_action(observation, {'q_eval': net})
                            for net in voters])
    return model.parse_action(action_num), action_num, top


def engaged_line(nums, head, digests) -> str:
    return (f"{KEY} ENGAGED nums={list(nums)} head={head} digests="
            + ",".join(f"{k}:{d}" for k, d in digests.items()))
