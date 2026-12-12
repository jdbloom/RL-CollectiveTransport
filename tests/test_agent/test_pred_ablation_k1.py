import numpy as np
import pytest

from src.pred_ablation import (
    PredHistory,
    applied_mode,
    apply_pred_ablation,
    validate_ablation_config,
)

R, K = 4, 1
PREDS = np.array([[0.3], [-0.7], [1.1], [4.2]], dtype=np.float32)
HISTORY = np.array([[[10.0], [20.0], [30.0], [40.0]],
                    [[11.0], [21.0], [31.0], [41.0]],
                    [[12.0], [22.0], [32.0], [42.0]]], dtype=np.float64)
SIGMA = 0.5


def _apply(mode, preds=PREDS, seed=0, history=HISTORY, noise_std=None):
    return apply_pred_ablation(mode, preds, np.random.default_rng(seed), history,
                               noise_std=noise_std)


def test_none_is_literal_identity():
    assert _apply("none") is PREDS


@pytest.mark.parametrize("seed", range(20))
def test_swap_is_derangement_preserving_multiset(seed):
    out = _apply("swap", seed=seed)
    assert out.shape == (R, K) and out.dtype == PREDS.dtype
    assert (out[:, 0] != PREDS[:, 0]).all()
    np.testing.assert_array_equal(np.sort(out[:, 0]), np.sort(PREDS[:, 0]))


def test_swap_deterministic_under_seed():
    np.testing.assert_array_equal(_apply("swap", seed=7), _apply("swap", seed=7))


def test_swap_with_one_robot_raises():
    with pytest.raises(ValueError, match="swap"):
        _apply("swap", preds=PREDS[:1])


@pytest.mark.parametrize("seed", range(20))
def test_time_shuffle_draws_same_robot_from_an_earlier_step(seed):
    out = _apply("time_shuffle", seed=seed)
    assert out.shape == (R, K) and out.dtype == PREDS.dtype
    for r in range(R):
        assert out[r, 0] in HISTORY[:, r, 0]
        assert out[r, 0] != PREDS[r, 0]


def test_time_shuffle_empty_history_is_zero():
    out = _apply("time_shuffle", history=np.zeros((0, R, K)))
    np.testing.assert_array_equal(out, np.zeros_like(PREDS))
    assert out.dtype == PREDS.dtype


def test_time_shuffle_without_history_raises():
    with pytest.raises(ValueError, match="step_history"):
        _apply("time_shuffle", history=None)


def test_noise_adds_gaussian_with_config_sigma():
    preds = np.zeros((R, K), dtype=np.float32)
    rng = np.random.default_rng(0)
    draws = np.concatenate([apply_pred_ablation("noise", preds, rng, None, noise_std=SIGMA)[:, 0]
                            for _ in range(5000)])
    assert abs(draws.mean()) < 0.02
    assert abs(draws.std() - SIGMA) < 0.02


def test_noise_is_exactly_seeded_normal():
    out = _apply("noise", noise_std=SIGMA, seed=3)
    expected = PREDS + np.random.default_rng(3).normal(0.0, SIGMA, size=(R, K))
    np.testing.assert_allclose(out, expected.astype(np.float32))


def test_noise_without_sigma_raises():
    with pytest.raises(ValueError, match="GSP_EVAL_ABLATE_NOISE_STD"):
        _apply("noise")


def test_frozen_mean_pools_history_only_over_steps_and_robots():
    out = _apply("frozen_mean")
    np.testing.assert_allclose(out, np.full((R, K), HISTORY.mean()), rtol=1e-6)
    assert out.dtype == PREDS.dtype


def test_frozen_mean_ignores_live_step():
    other = np.full((R, K), 1e6, dtype=np.float32)
    np.testing.assert_array_equal(_apply("frozen_mean"), _apply("frozen_mean", preds=other))


def test_frozen_mean_empty_history_is_zero():
    out = _apply("frozen_mean", history=np.zeros((0, R, K)))
    np.testing.assert_array_equal(out, np.zeros_like(PREDS))
    assert out.dtype == PREDS.dtype


def test_frozen_mean_without_history_raises():
    with pytest.raises(ValueError, match="step_history"):
        _apply("frozen_mean", history=None)


def test_zero():
    np.testing.assert_array_equal(_apply("zero"), np.zeros_like(PREDS))


@pytest.mark.parametrize("mode", ["zero", "frozen_mean", "swap", "time_shuffle", "noise"])
def test_every_ablation_changes_at_least_one_value(mode):
    out = _apply(mode, noise_std=SIGMA)
    assert (out != PREDS).any()


@pytest.mark.parametrize("mode", ["zero", "frozen_mean", "swap", "time_shuffle", "noise"])
def test_ablation_does_not_mutate_input(mode):
    preds = PREDS.copy()
    _apply(mode, preds=preds, noise_std=SIGMA)
    np.testing.assert_array_equal(preds, PREDS)


def test_shuffle_raises_pointing_to_swap():
    with pytest.raises(ValueError, match="swap"):
        _apply("shuffle")


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="bogus"):
        _apply("bogus")


@pytest.mark.parametrize("mode", ["none", "zero", "frozen_mean", "swap", "time_shuffle"])
def test_validate_accepts_known_modes(mode):
    validate_ablation_config(mode, None)


def test_validate_noise_requires_sigma():
    with pytest.raises(ValueError, match="GSP_EVAL_ABLATE_NOISE_STD"):
        validate_ablation_config("noise", None)
    validate_ablation_config("noise", 0.1)


def test_validate_rejects_negative_sigma():
    with pytest.raises(ValueError, match="GSP_EVAL_ABLATE_NOISE_STD"):
        validate_ablation_config("noise", -0.1)


@pytest.mark.parametrize("mode", ["shuffle", "bogus"])
def test_validate_rejects_shuffle_and_unknown(mode):
    with pytest.raises(ValueError, match=mode):
        validate_ablation_config(mode, None)


def test_applied_mode_flags_empty_history_modes():
    assert applied_mode("time_shuffle", np.zeros((0, R, K))) == "time_shuffle_empty"
    assert applied_mode("time_shuffle", HISTORY) == "time_shuffle"
    assert applied_mode("frozen_mean", np.zeros((0, R, K))) == "frozen_mean_empty"
    assert applied_mode("frozen_mean", HISTORY) == "frozen_mean"
    assert applied_mode("swap", np.zeros((0, R, K))) == "swap"


def test_pred_history_grows_and_copies():
    hist = PredHistory(R, K)
    assert hist.array.shape == (0, R, K)
    preds = PREDS.copy()
    for t in range(70):
        hist.append(preds + t)
    preds[:] = -1
    assert hist.array.shape == (70, R, K)
    np.testing.assert_array_equal(hist.array[5], PREDS + 5)
    np.testing.assert_array_equal(hist.array[69], PREDS + 69)
