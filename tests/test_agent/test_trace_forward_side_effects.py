import random
from pathlib import Path

import numpy as np
import torch
import yaml

from src.agent import Agent
from src.determinism import apply_determinism_settings

BASE_GATE = Path(__file__).resolve().parents[2] / "cert" / "base_gate.yml"
SEED = 2000
STEPS = 20


def _agent() -> Agent:
    with open(BASE_GATE) as f:
        cfg = yaml.safe_load(f)
    return Agent(
        config=cfg, network=cfg["LEARNING_SCHEME"], id=0, n_agents=cfg["NUM_ROBOTS"],
        n_obs=31, n_actions=2, options_per_action=cfg["OPTIONS_PER_ACTION"],
        min_max_action=cfg["MIN_MAX_ACTION"], meta_param_size=cfg["META_PARAM_SIZE"],
        gsp=cfg["GSP"], recurrent=cfg["RECURRENT"], attention=cfg["ATTENTION"],
        neighbors=cfg["NEIGHBORS"], broadcast=False, gsp_input_size=cfg["GSP_INPUT_SIZE"],
        gsp_output_size=cfg["GSP_OUTPUT_SIZE"], gsp_look_back=cfg["GSP_LOOK_BACK"],
        gsp_min_max_action=cfg["GSP_MIN_MAX_ACTION"],
        gsp_sequence_length=cfg["GSP_SEQUENCE_LENGTH"],
        prox_filter_angle_deg=cfg["PROX_FILTER_ANGLE_DEG"],
    )


def _rng_state() -> dict:
    state = {"torch": torch.get_rng_state().numpy(),
             "numpy": np.random.get_state()[1], "random": np.array(random.getstate()[1])}
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state().numpy()
    return state


def _run(with_clean_call: bool):
    apply_determinism_settings(SEED, enabled=False)
    agent = _agent()
    inputs = np.random.default_rng(7).standard_normal(
        (STEPS, agent._n_agents, agent.gsp_network_input)).astype(np.float32)
    used = []
    for states in inputs:
        used.append(np.stack(agent.choose_agent_gsp(list(states), False)))
        if with_clean_call:
            agent.choose_agent_gsp(list(states), True)
    params = {k: v.detach().cpu().numpy() for k, v in agent.gsp_networks["actor"].state_dict().items()}
    return np.stack(used), params, _rng_state()


def test_noise_free_head_call_has_no_side_effects():
    used_off, params_off, rng_off = _run(with_clean_call=False)
    used_on, params_on, rng_on = _run(with_clean_call=True)
    assert np.array_equal(used_on, used_off)
    assert params_on.keys() == params_off.keys()
    for k in params_off:
        assert np.array_equal(params_on[k], params_off[k]), k
    for k in rng_off:
        assert np.array_equal(rng_on[k], rng_off[k]), f"{k} RNG advanced by the clean call"
