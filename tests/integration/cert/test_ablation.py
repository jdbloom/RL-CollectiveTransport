import numpy as np
import pytest

from tests.integration.cert.test_trace import legacy_splice

pytestmark = pytest.mark.integration

SAVED_EP = 0


def _steps(trace):
    for ep in np.unique(trace["episode"]):
        for step in np.unique(trace["step"][trace["episode"] == ep]):
            rows = np.flatnonzero((trace["episode"] == ep) & (trace["step"] == step))
            yield ep, step, rows[np.argsort(trace["robot"][rows])]


def _eval(run_main, mode):
    train = run_main({"INSTRUMENT_TRACE": True}, episodes=2)
    return run_main({"INSTRUMENT_TRACE": True, "GSP_EVAL_ABLATE_PRED": mode}, episodes=2,
                    test=True, model_num=SAVED_EP, model_dir=train.model_dir).trace


def test_ablation_reaches_actor(run_main):
    te = _eval(run_main, "swap")
    assert te["test_mode"].all()
    assert (te["ablation_mode"] == "swap").all()
    slot = te["gsp_slot"][0]
    assert tuple(slot) == (31, 32)
    predicted = ~np.isnan(te["gsp_pred"][:, 0])
    assert predicted.sum() > 100
    assert (te["pred_noise"][predicted] == 0).all()

    pred, used = te["gsp_pred"][:, 0], te["gsp_used"][:, 0]
    spliced = te["actor_input"][:, slot[0]]
    np.testing.assert_allclose(spliced[predicted], legacy_splice(used[predicted]), atol=1e-6)

    distinct_steps = 0
    for _, _, rows in _steps(te):
        if not predicted[rows].all():
            assert not predicted[rows].any()
            continue
        np.testing.assert_array_equal(np.sort(used[rows]), np.sort(pred[rows]))
        for r, row in enumerate(rows):
            sources = np.flatnonzero(pred[rows] == used[row])
            assert (sources != r).any()
        if np.unique(pred[rows]).size == rows.size:
            distinct_steps += 1
            assert (used[rows] != pred[rows]).all()
            assert (spliced[rows] != legacy_splice(pred[rows])).all()
    assert distinct_steps > 50

    head = te["gsp_head_input"]
    assert head.shape[1] == 6
    n_robots = np.unique(te["robot"]).size
    prev_rows = None
    for _, step, rows in _steps(te):
        if step == 2:
            assert (head[rows][:, [1, 3, 5]] == 0).all()
        if step >= 3:
            prev_raw = pred[prev_rows]
            for a, row in enumerate(rows):
                np.testing.assert_array_equal(
                    head[row, [1, 3, 5]],
                    [prev_raw[a], prev_raw[(a - 1) % n_robots], prev_raw[(a + 1) % n_robots]])
        prev_rows = rows


def test_time_shuffle_reaches_actor(run_main):
    te = _eval(run_main, "time_shuffle")
    slot = te["gsp_slot"][0]
    pred, used = te["gsp_pred"][:, 0], te["gsp_used"][:, 0]
    np.testing.assert_allclose(te["actor_input"][:, slot[0]], legacy_splice(used), atol=1e-6)

    empty = te["ablation_mode"] == "time_shuffle_empty"
    assert set(np.unique(te["ablation_mode"])) == {"time_shuffle", "time_shuffle_empty"}
    assert set(np.unique(te["step"][empty])) == {1, 2}
    assert (used[empty] == 0).all()

    shuffled = np.flatnonzero(~empty)
    assert shuffled.size > 100
    for row in shuffled:
        same = ((te["episode"] == te["episode"][row]) & (te["robot"] == te["robot"][row])
                & (te["step"] >= 2) & (te["step"] < te["step"][row]))
        assert used[row] in pred[same]
    assert (used[shuffled] != pred[shuffled]).sum() > 50
