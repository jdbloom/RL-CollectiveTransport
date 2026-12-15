"""TEST_ACT_AS_TRAIN: a --test run (no learning, frozen weights, trace on) whose robots act
with the training-time exploration: DQN/DDQN epsilon-greedy at the epsilon the training run
had for the loaded checkpoint, and DDPG-head Gaussian noise (NOISE) on the GSP prediction."""
import os

import h5py
import numpy as np

KEY = 'TEST_ACT_AS_TRAIN'


def act_as_train_enabled(config: dict, test: bool) -> bool:
    value = config.get(KEY)
    value = False if value is None else value
    if not isinstance(value, bool):
        raise ValueError(f"{KEY} must be a bool, got {value!r}")
    if value and not test:
        raise ValueError(f"{KEY} requires test mode (--test)")
    return value


def acting_test_flag(test_mode: bool, act_as_train: bool) -> bool:
    return test_mode and not act_as_train


def reject_unhandled(config: dict, model, independent_learning: bool) -> None:
    if independent_learning:
        raise ValueError(f"{KEY} requires the shared CTDE model (--independent_learning off)")
    scheme = model.networks['learning_scheme']
    if scheme not in ('DQN', 'DDQN'):
        raise ValueError(f"{KEY} supports only the DQN/DDQN actor, got {scheme}")
    for key in ('GSP_ACTION_CONDITIONED', 'BATCHED_ACTOR_FORWARD'):
        if bool(config.get(key, False)):
            raise ValueError(f"{KEY} does not support {key}")
    if config.get('RESTORE_SPLICE_SOURCE_INDEX') is not None:
        raise ValueError(f"{KEY} does not support RESTORE_SPLICE_SOURCE_INDEX")
    if model.eval_epsilon > 0:
        raise ValueError(f"{KEY} conflicts with EVAL_EPSILON={model.eval_epsilon} "
                         "(test-only exploration, unused on the training path)")
    if config['GSP']:
        head = model.gsp_networks['learning_scheme']
        if (head != 'DDPG' or model.recurrent_gsp or model.attention_gsp
                or getattr(model, 'gsp_jepa_enabled', False)
                or getattr(model, 'gsp_actor_latent_primary', False)):
            raise ValueError(f"{KEY} supports only the stateless DDPG GSP head "
                             f"(got scheme={head}, recurrent={model.recurrent_gsp}, "
                             f"attention={model.attention_gsp})")


def train_h5_path(model_file_path: str) -> str:
    train_dir = os.path.dirname(os.path.dirname(os.path.normpath(model_file_path)))
    return os.path.join(train_dir, os.path.basename(train_dir) + '.h5')


def train_end_epsilon(h5_path: str, model_num: int, eps_min: float) -> float:
    """Epsilon at the end of training episode `model_num`, from the training run's h5.

    The checkpoint does not carry epsilon and the h5 stores it as float32, so only the
    floor (EPS_MIN) is recoverable exactly; anything above it raises."""
    if not os.path.isfile(h5_path):
        raise FileNotFoundError(f"{KEY}: training h5 {h5_path} not found; the checkpoint "
                                "does not carry epsilon")
    group = f"episode_{int(model_num):04d}"
    with h5py.File(h5_path, 'r') as f:
        if group not in f or 'epsilon' not in f[group]:
            raise ValueError(f"{KEY}: {h5_path} has no {group}/epsilon")
        last = f[group]['epsilon'][-1]
    if np.float32(last) != np.float32(eps_min):
        raise ValueError(f"{KEY}: training epsilon at end of {group} is {float(last)!r}, not "
                         f"the floor EPS_MIN={eps_min!r}; the exact value is not recoverable")
    return eps_min
