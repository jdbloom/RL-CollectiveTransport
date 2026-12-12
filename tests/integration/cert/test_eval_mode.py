import numpy as np
import pytest
import torch

from gsp_rl.src.actors.feature_stats import RunningStandardizer
from src.instrument_trace import checkpoint_digest, stats_snapshot

pytestmark = pytest.mark.integration

SAVED_EP = 0
STATS_SUFFIX = "_feature_stats.npz"
E2E_NORMALIZED = {"GSP_E2E_ENABLED": True, "GSP_E2E_NORMALIZE_FEATURE": True}


def _checkpoint(model_dir, episode):
    prefix = f"Episode_{episode}_"
    files = [p for p in model_dir.glob(prefix + "*") if not p.name.endswith(STATS_SUFFIX)]
    assert files, f"no checkpoint {prefix}* in {model_dir}"
    return checkpoint_digest({p.name[len(prefix):]: torch.load(p, map_location="cpu")
                              for p in files})


def _train_then_test(run_main, overrides):
    overrides = {"INSTRUMENT_TRACE": True, **overrides}
    train = run_main(overrides, episodes=2)
    test = run_main(overrides, episodes=2, test=True, model_num=SAVED_EP,
                    model_dir=train.model_dir)
    return train, test


@pytest.mark.parametrize("overrides", [{}, E2E_NORMALIZED], ids=["base", "e2e_normalized"])
def test_eval_mode_is_eval(run_main, overrides):
    train, test = _train_then_test(run_main, overrides)
    tr, te = train.trace, test.trace

    assert not tr["test_mode"].any()
    assert te["test_mode"].all()

    predicted = ~np.isnan(te["gsp_pred"][:, 0])
    assert predicted.sum() > 100
    assert (te["pred_noise"][predicted] == 0).all()
    assert (tr["pred_noise"][~np.isnan(tr["gsp_pred"][:, 0])] != 0).all()

    assert te["actor_step"].shape[0] > 100
    assert (te["actor_step"] == te["actor_step"][0]).all()
    assert (te["gsp_step"] == te["gsp_step"][0]).all()
    assert (te["gsp_attempt"] == 0).all()
    assert tr["actor_step"].max() > 0 and tr["gsp_attempt"].max() > 0

    assert (te["actor_action"] >= 0).all()
    np.testing.assert_array_equal(te["actor_action"], te["actor_greedy"])
    assert (tr["actor_action"] != tr["actor_greedy"]).any()

    ckpt = _checkpoint(train.model_dir, SAVED_EP)
    assert (te["weights_digest"] == ckpt).all()
    assert tr["weights_digest"][SAVED_EP] == ckpt
    assert len(set(tr["weights_digest"].tolist())) == 2

    stats_file = train.model_dir / f"Episode_{SAVED_EP}{STATS_SUFFIX}"
    if overrides.get("GSP_E2E_NORMALIZE_FEATURE"):
        assert "GSP feature standardizer ENGAGED at eval: count=" in test.log_text
        snap = te["feature_stats"]
        assert snap.shape[1] == 3 and snap[0, 0] > 0
        assert (snap == snap[0]).all()
        restored = RunningStandardizer(dim=1)
        restored.restore(str(stats_file))
        np.testing.assert_array_equal(snap[-1], stats_snapshot(restored))
        assert len({tuple(r) for r in tr["feature_stats"].tolist()}) > 1
    else:
        assert not stats_file.exists()
        assert "GSP feature standardizer" not in test.log_text
        assert te["feature_stats"].shape == (te["actor_input"].shape[0], 0)


def test_cold_standardizer_at_eval_fails_loud(run_main):
    overrides = {"INSTRUMENT_TRACE": True, **E2E_NORMALIZED}
    train = run_main(overrides, episodes=2)
    (train.model_dir / f"Episode_{SAVED_EP}{STATS_SUFFIX}").unlink()
    with pytest.raises(RuntimeError, match="feature standardizer is COLD"):
        run_main(overrides, episodes=2, test=True, model_num=SAVED_EP,
                 model_dir=train.model_dir)
