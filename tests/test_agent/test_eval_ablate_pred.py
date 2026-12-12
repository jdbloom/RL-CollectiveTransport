"""Tests for the eval-time prediction-ablation flag GSP_EVAL_ABLATE_PRED (M2).

Scientific contract: the GSP prediction for every head variant funnels into
``next_heading_gsp[i]`` at the single injection site in Main.py. Immediately
after it is set, ``apply_pred_ablation`` transforms the per-robot prediction
vector according to the mode:

    none         -> identity (literal no-op; bit-exactness depends on this)
    zero         -> all-zeros, same shape/dtype
    frozen_mean  -> the running mean of predictions accumulated across the episode
    swap / time_shuffle / noise -> see tests/test_agent/test_pred_ablation_k1.py

This mirrors the GSP_ZERO_OUT_SIGNAL / GSP_EVAL_ABLATE_NEIGHBORS ablation family:
the flag is host-side (parsed on the Agent, consumed in Main.py), and the default
`none` path is a strict bit-exact no-op vs the un-ablated run.

The helper is PURE (no Main.py import — Main.py runs argparse at module level and
needs ZMQ/ARGoS). It is tested here in isolation; the golden guard in
tests/integration/test_golden_t7.py proves the `none` path is a literal identity.
"""

import numpy as np
import pytest

from src.pred_ablation import PredHistory, apply_pred_ablation
from src.agent import Agent


# ── Flag parse (mirrors test_gsp_eval_ablate_neighbors / test_gsp_zero_out) ─────

def _base_config(**overrides):
    cfg = {
        "GAMMA": 0.99, "TAU": 0.005, "ALPHA": 0.001, "BETA": 0.001,
        "LR": 0.001, "EPSILON": 0.0, "EPS_MIN": 0.0, "EPS_DEC": 0.0,
        "BATCH_SIZE": 8, "MEM_SIZE": 100, "REPLACE_TARGET_COUNTER": 10,
        "NOISE": 0.0, "UPDATE_ACTOR_ITER": 1, "WARMUP": 0,
        "GSP_LEARNING_FREQUENCY": 100, "GSP_BATCH_SIZE": 8,
    }
    cfg.update(overrides)
    return cfg


def _make_agent(**cfg_overrides):
    cfg = _base_config(**cfg_overrides)
    return Agent(
        config=cfg, network='DDQN', n_agents=4, n_obs=31, n_actions=2,
        options_per_action=3, id=0, min_max_action=0.1, meta_param_size=1,
        gsp=True, recurrent=False, attention=True, neighbors=True,
        gsp_input_size=6, gsp_output_size=1, gsp_min_max_action=1.0,
        gsp_look_back=2, gsp_sequence_length=5, n_hop_neighbors=1,
    )


class TestFlagParse:
    def test_flag_defaults_none(self):
        agent = _make_agent()
        assert agent.gsp_eval_ablate_pred == 'none'

    def test_flag_absent_is_none(self):
        cfg = _base_config()  # no GSP_EVAL_ABLATE_PRED key at all
        agent = Agent(
            config=cfg, network='DDQN', n_agents=4, n_obs=31, n_actions=2,
            options_per_action=3, id=0, min_max_action=0.1, meta_param_size=1,
            gsp=True, recurrent=False, attention=True, neighbors=True,
            gsp_input_size=6, gsp_output_size=1, gsp_min_max_action=1.0,
            gsp_look_back=2, gsp_sequence_length=5, n_hop_neighbors=1,
        )
        assert agent.gsp_eval_ablate_pred == 'none'

    @pytest.mark.parametrize("mode", ['none', 'zero', 'frozen_mean', 'swap', 'time_shuffle', 'noise'])
    def test_flag_picked_up(self, mode):
        agent = _make_agent(GSP_EVAL_ABLATE_PRED=mode)
        assert agent.gsp_eval_ablate_pred == mode


# ── Pure helper: apply_pred_ablation over the per-step (R, K) array ───────────

class TestNoneIdentity:
    def test_none_returns_same_object(self):
        """`none` must be a LITERAL identity no-op — same object, not a copy.
        Bit-exactness of the default training path depends on this."""
        pred = np.array([[0.3, -0.7, 1.1]], dtype=np.float32)
        out = apply_pred_ablation('none', pred, np.random.default_rng(0), None)
        assert out is pred


class TestZero:
    def test_zero_all_zeros_same_shape_dtype(self):
        pred = np.array([[0.3, -0.7], [1.1, 2.0]], dtype=np.float32)
        out = apply_pred_ablation('zero', pred, np.random.default_rng(0), None)
        assert out.shape == pred.shape
        assert out.dtype == pred.dtype
        np.testing.assert_array_equal(out, np.zeros_like(pred))


class TestFrozenMean:
    def test_frozen_mean_accumulates_across_episode(self):
        """Each step returns the mean of all EARLIER predictions (pooled over robots);
        the first step has no history and returns zeros."""
        hist = PredHistory(2, 2)
        rng = np.random.default_rng(0)
        steps = [np.array([[2.0, 4.0], [4.0, 8.0]], dtype=np.float32),
                 np.array([[6.0, 12.0], [8.0, 16.0]], dtype=np.float32),
                 np.array([[9.0, 9.0], [9.0, 9.0]], dtype=np.float32)]
        outs = []
        for p in steps:
            outs.append(apply_pred_ablation('frozen_mean', p, rng, hist.array))
            hist.append(p)
        np.testing.assert_array_equal(outs[0], np.zeros((2, 2)))
        np.testing.assert_allclose(outs[1], [[3.0, 6.0], [3.0, 6.0]])
        np.testing.assert_allclose(outs[2], [[5.0, 10.0], [5.0, 10.0]])

    def test_history_carries_over_within_episode_and_fresh_history_starts_empty(self):
        """Within an episode the earlier sample sets the mean; a fresh PredHistory
        (per-episode reset) carries nothing from the previous episode."""
        live = np.array([[5.0]], dtype=np.float32)
        rng = np.random.default_rng(0)
        hist = PredHistory(1, 1)
        hist.append(np.array([[100.0]]))
        np.testing.assert_allclose(
            apply_pred_ablation('frozen_mean', live, rng, hist.array), [[100.0]])
        fresh = PredHistory(1, 1)
        assert fresh.array.shape == (0, 1, 1)
        np.testing.assert_array_equal(
            apply_pred_ablation('frozen_mean', live, rng, fresh.array), [[0.0]])


class TestUnknownMode:
    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError):
            apply_pred_ablation('bogus', np.array([[1.0]], dtype=np.float32),
                                np.random.default_rng(0), None)
