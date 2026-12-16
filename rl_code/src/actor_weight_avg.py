"""ACTOR_WEIGHT_AVG_DECAYS: during training keep, per decay d, an exponential running average of
the acting network's (q_eval) weights, updated after every actor optimizer step and saved next
to each raw actor checkpoint as Episode_<k>_<name>_avg_<tag>. The copies are passive: nothing in
training reads them. TEST_ACTOR_AVG_TAG: a --test run whose acting network is one of them."""
import os
import re

import torch as T

from src.hdf5_logger import _open_h5_writer
from src.instrument_trace import checkpoint_digest

KEY = 'ACTOR_WEIGHT_AVG_DECAYS'
TEST_KEY = 'TEST_ACTOR_AVG_TAG'
AVG_INFIX = '_avg_'
H5_UPDATES = 'actor_weight_avg_updates'
H5_DECAYS = 'actor_weight_avg_decays'


def decay_tag(decay: float) -> str:
    text = repr(decay)
    if not re.fullmatch(r"0\.\d+", text):
        raise ValueError(f"{KEY}: decay {decay!r} has no '0.<digits>' form for a file tag")
    return text[2:]


def _check_actor(key: str, config: dict, independent_learning: bool) -> None:
    if config['LEARNING_SCHEME'] not in ('DQN', 'DDQN'):
        raise ValueError(f"{key} supports only the DQN/DDQN actor, got {config['LEARNING_SCHEME']}")
    if independent_learning:
        raise ValueError(f"{key} requires the shared CTDE model (--independent_learning off)")


def check_decays(value) -> list:
    if not isinstance(value, list) or not value or not all(
            isinstance(d, float) and 0.0 < d < 1.0 for d in value):
        raise ValueError(f"{KEY} must be a non-empty list of floats in (0, 1), got {value!r}")
    if len(set(value)) != len(value):
        raise ValueError(f"{KEY} has duplicate decays: {value!r}")
    tags = [decay_tag(d) for d in value]
    if len(set(tags)) != len(tags):
        raise ValueError(f"{KEY}: decays {value!r} map to colliding file tags {tags}")
    return list(value)


def avg_decays(config: dict, test: bool, independent_learning: bool):
    value = config.get(KEY)
    if value is None:
        return None
    value = check_decays(value)
    if test:
        raise ValueError(f"{KEY} is a training key; it does nothing under --test")
    _check_actor(KEY, config, independent_learning)
    return value


def check_tag(value) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"\d+", value):
        raise ValueError(f"{TEST_KEY} must be a string of digits such as '99999', got {value!r}")
    return value


def avg_tag(config: dict, test: bool, independent_learning: bool, act_as_train: bool,
            vote_nums) -> str | None:
    value = config.get(TEST_KEY)
    if value is None:
        return None
    check_tag(value)
    if not test:
        raise ValueError(f"{TEST_KEY} requires test mode (--test)")
    _check_actor(TEST_KEY, config, independent_learning)
    if vote_nums is not None:
        raise ValueError(f"{TEST_KEY} conflicts with TEST_VOTE_MODEL_NUMS")
    if act_as_train:
        raise ValueError(f"{TEST_KEY} conflicts with TEST_ACT_AS_TRAIN")
    return value


def _accumulator(t):
    """float64 copy of a float tensor (on CPU when its device has no float64, e.g. MPS);
    a plain clone otherwise. Never moves or casts t itself."""
    if not t.is_floating_point():
        return t.detach().clone()
    device = T.device('cpu') if t.device.type == 'mps' else t.device
    return t.detach().to(device).to(T.float64, copy=True)


class ActorWeightAverage:
    """Averages accumulate in float64: with d = 0.99999 a float32 average stops moving once
    |current - avg| is below ~0.3% of |avg|. Cast back to the live dtype only on save."""

    def __init__(self, q_eval, decays):
        self.decays = list(decays)
        self.updates = 0
        live = q_eval.state_dict()
        self.dtypes = {k: v.dtype for k, v in live.items()}
        self.averages = {d: {k: _accumulator(v) for k, v in live.items()} for d in self.decays}

    def after_learn(self, q_eval, step_before: int, step_after: int) -> None:
        """Update once if the learn() call took one actor optimizer step. Every GSP-RL learn
        path that steps q_eval's optimizer increments networks['learn_step_counter'] exactly
        once; the early returns (replay not ready) leave it unchanged."""
        taken = step_after - step_before
        if taken == 0:
            return
        if taken != 1:
            raise RuntimeError(f"{KEY}: learn() advanced learn_step_counter by {taken} "
                               f"({step_before} -> {step_after}); expected 0 or 1")
        current = {k: _accumulator(v) for k, v in q_eval.state_dict().items()}
        for d, avg in self.averages.items():
            for k, cur in current.items():
                if cur.is_floating_point():
                    avg[k].mul_(d).add_(cur, alpha=1 - d)
                else:
                    avg[k] = cur.clone()
        self.updates += 1

    def save(self, path: str, name: str) -> list:
        files = []
        for d, avg in self.averages.items():
            files.append(f"{path}_{name}{AVG_INFIX}{decay_tag(d)}")
            T.save({k: v.to(self.dtypes[k]) for k, v in avg.items()}, files[-1])
        return files

    def engaged_line(self) -> str:
        return f"{KEY} ENGAGED decays={self.decays}"

    def write_h5(self, h5_path: str) -> None:
        with _open_h5_writer(h5_path) as h5f:
            h5f.attrs[H5_DECAYS] = self.decays
            h5f.attrs[H5_UPDATES] = self.updates


def load_avg_actor(model, model_file_path: str, tag: str):
    """Replace the loaded MODEL_NUM q_eval weights with Episode_<k>_<name>_avg_<tag> from the
    same directory, in place, frozen. Returns (digest after, raw digest before)."""
    q_eval = model.networks['q_eval']
    path = f"{os.path.normpath(model_file_path)}_{q_eval.name}{AVG_INFIX}{tag}"
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{TEST_KEY}: averaged actor checkpoint {path} not found")
    raw = checkpoint_digest({q_eval.name: q_eval.state_dict()})
    q_eval.load_state_dict(T.load(path, map_location=q_eval.device))
    q_eval.eval()
    q_eval.requires_grad_(False)
    if q_eval.training or any(p.requires_grad for p in q_eval.parameters()):
        raise RuntimeError(f"{TEST_KEY}: averaged actor is in training mode or trainable")
    digest = checkpoint_digest({q_eval.name: q_eval.state_dict()})
    if digest == raw:
        raise ValueError(f"{TEST_KEY}: {path} has the same weights as the raw checkpoint "
                         f"(digest {raw})")
    return digest, raw


def tag_engaged_line(tag: str, digest: str, raw: str) -> str:
    return f"{TEST_KEY} ENGAGED tag={tag} digest={digest} raw_digest={raw}"
