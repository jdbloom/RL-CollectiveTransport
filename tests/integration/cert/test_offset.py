import re

import numpy as np
import pytest

pytestmark = pytest.mark.integration

N = 10
OVERRIDES = {"INSTRUMENT_TRACE": True, "GSP_LEARNING_FREQUENCY": N,
             "GSP_BATCH_SIZE": 64, "EPISODE_TIME": 1500}


_RUNS = {}


@pytest.fixture
def offset_run(run_main):
    if "run" not in _RUNS:
        _RUNS["run"] = run_main(OVERRIDES, episodes=1)
    return _RUNS["run"]


def _learn_rows(trace):
    actor = trace["actor_step"]
    pre = np.concatenate(([0], actor[:-1]))
    return (pre, actor, np.diff(trace["gsp_attempt"], prepend=0),
            np.diff(trace["gsp_step"], prepend=0))


def test_gsp_updates_every_n_actor_updates(offset_run):
    tr = offset_run.trace
    pre, actor, d_attempt, d_step = _learn_rows(tr)
    updated = actor - pre
    assert set(np.unique(updated)) <= {0, 1}
    total_updates = int(actor[-1])
    assert total_updates > 3 * N

    expected_attempt = (updated == 1) & (pre % N == 0)
    np.testing.assert_array_equal(d_attempt, expected_attempt.astype(int))
    assert int(tr["gsp_attempt"][-1]) == (total_updates + N - 1) // N
    assert set(np.unique(d_step)) <= {0, 1}
    assert (d_step <= d_attempt).all()
    assert tr["gsp_step"][-1] <= tr["gsp_attempt"][-1]
    assert tr["gsp_step"][-1] > 0


def test_head_frozen_between_updates(offset_run):
    tr = offset_run.trace
    digest = tr["gsp_head_digest"]
    assert (digest != "").all()
    d_step = np.diff(tr["gsp_step"])
    changed = digest[1:] != digest[:-1]
    np.testing.assert_array_equal(changed, d_step > 0)
    assert changed.any() and (~changed).sum() > N


def test_offset_reported(offset_run):
    tr = offset_run.trace
    lines = re.findall(r"GSP offset=(\d+) head_updates_per_episode=(\d+) attempts=(\d+)",
                       offset_run.log_text)
    assert lines == [(str(N), str(int(tr["gsp_step"][-1])), str(int(tr["gsp_attempt"][-1])))]
    print(f"\nGSP-OFFSET offset={N} head_updates={lines[0][1]} attempts={lines[0][2]} "
          f"actor_updates={int(tr['actor_step'][-1])}")


def test_zero_offset_fails_loud(run_main):
    with pytest.raises(RuntimeError, match="GSP_LEARNING_FREQUENCY must be a positive int"):
        run_main({"GSP_LEARNING_FREQUENCY": 0}, episodes=1)
