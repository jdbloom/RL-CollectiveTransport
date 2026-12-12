import numpy as np
import pytest

from src.instrument_trace import CallCounter, TraceWriter


def test_close_writes_one_file_per_episode(tmp_path):
    writer = TraceWriter(str(tmp_path), max_steps=10)
    obs = np.arange(5, dtype=np.float32)
    writer.record_act(1, 0, 7, obs, np.array([0.5]), slice(4, 5), False, np.array([0.1]),
                      np.array([0.6]), "none")
    writer.record_act(1, 1, 7, obs + 1, np.array([0.3]), slice(4, 5), True, np.array([0.0]),
                      np.array([0.0]), "zero")
    writer.record_learn(3, 1, 2)
    first = writer.close()
    writer.record_act(1, 0, 7, obs, np.array([0.2]), slice(4, 5), False, np.array([0.0]),
                      np.array([0.2]), "none")
    second = writer.close()

    assert first.endswith("trace_ep0.npz") and second.endswith("trace_ep1.npz")
    ep0 = np.load(first)
    np.testing.assert_array_equal(ep0["actor_input"], np.stack([obs, obs + 1]))
    assert ep0["actor_input"].dtype == np.float32
    np.testing.assert_array_equal(ep0["gsp_slot"], [[4, 5], [4, 5]])
    np.testing.assert_array_equal(ep0["gsp_pred"], [[0.5], [0.3]])
    np.testing.assert_array_equal(ep0["gsp_used"], [[0.6], [0.0]])
    assert ep0["ablation_mode"].tolist() == ["none", "zero"]
    np.testing.assert_array_equal(ep0["test_mode"], [False, True])
    np.testing.assert_array_equal(ep0["actor_step"], [3])
    np.testing.assert_array_equal(ep0["gsp_step"], [1])
    np.testing.assert_array_equal(ep0["gsp_attempt"], [2])
    np.testing.assert_array_equal(ep0["episode"], [0, 0])
    assert np.load(second)["episode"].tolist() == [1]
    assert np.load(second)["actor_step"].shape == (0,)


def test_no_gsp_head_rows(tmp_path):
    writer = TraceWriter(str(tmp_path), max_steps=10)
    writer.record_act(1, 0, 7, np.zeros(3), None, None, False, None, None, "none")
    ep0 = np.load(writer.close())
    assert ep0["gsp_pred"].shape == ep0["pred_noise"].shape == ep0["gsp_used"].shape == (1, 0)
    np.testing.assert_array_equal(ep0["gsp_slot"], [[-1, -1]])


def test_record_act_copies_input(tmp_path):
    writer = TraceWriter(str(tmp_path), max_steps=10)
    obs = np.zeros(3, dtype=np.float32)
    writer.record_act(1, 0, 7, obs, None, None, False, None, None, "none")
    obs[:] = 9.0
    np.testing.assert_array_equal(np.load(writer.close())["actor_input"], [[0, 0, 0]])


def test_step_beyond_max_steps_raises(tmp_path):
    writer = TraceWriter(str(tmp_path), max_steps=2)
    with pytest.raises(RuntimeError, match="exceeds max_steps"):
        writer.record_act(3, 0, 7, np.zeros(1), None, None, False, None, None, "none")


def test_call_counter_counts_and_delegates():
    class Head:
        def learn_gsp(self, x):
            return x * 2

    head = Head()
    counter = CallCounter(head, "learn_gsp")
    assert head.learn_gsp(3) == 6
    head.learn_gsp(1)
    assert counter.count == 2
