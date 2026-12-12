import numpy as np
import pytest
import torch
from gsp_rl.src.actors.feature_stats import RunningStandardizer

from src.instrument_trace import CallCounter, TraceWriter, checkpoint_digest, stats_snapshot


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


def test_optional_act_fields_default_to_empty(tmp_path):
    writer = TraceWriter(str(tmp_path), max_steps=10)
    writer.record_act(1, 0, 7, np.zeros(3), None, None, False, None, None, "none")
    writer.record_act(2, 0, 7, np.zeros(3), None, None, True, None, None, "none",
                      actor_action=4, actor_greedy=5)
    ep0 = np.load(writer.close())
    np.testing.assert_array_equal(ep0["actor_action"], [-1, 4])
    np.testing.assert_array_equal(ep0["actor_greedy"], [-1, 5])
    assert ep0["feature_stats"].shape == (2, 0)
    assert ep0["gsp_head_input"].shape == (2, 0)
    assert ep0["weights_digest"].tolist() == [""]


def test_gsp_head_input_recorded(tmp_path):
    writer = TraceWriter(str(tmp_path), max_steps=10)
    head = np.array([0.1, 0.2, 0.3])
    writer.record_act(1, 0, 7, np.zeros(3), None, None, True, None, None, "none",
                      gsp_head_input=head)
    head[:] = 9
    ep0 = np.load(writer.close())
    np.testing.assert_array_equal(ep0["gsp_head_input"], [[0.1, 0.2, 0.3]])


def test_feature_stats_and_digest_recorded(tmp_path):
    writer = TraceWriter(str(tmp_path), max_steps=10)
    writer.record_act(1, 0, 7, np.zeros(3), None, None, True, None, None, "none",
                      feature_stats=np.array([3.0, 0.5, 2.0]))
    ep0 = np.load(writer.close(weights_digest="abc"))
    np.testing.assert_array_equal(ep0["feature_stats"], [[3.0, 0.5, 2.0]])
    assert ep0["weights_digest"].tolist() == ["abc"]


def test_checkpoint_digest_is_order_free_and_content_sensitive():
    a = {"w": torch.ones(2, 2), "b": torch.zeros(2)}
    b = {"b": torch.zeros(2), "w": torch.ones(2, 2)}
    assert checkpoint_digest({"q": a, "h": b}) == checkpoint_digest({"h": b, "q": a})
    changed = {"w": torch.ones(2, 2), "b": torch.tensor([0.0, 1e-30])}
    assert checkpoint_digest({"q": a}) != checkpoint_digest({"q": changed})
    assert checkpoint_digest({"q": a}) != checkpoint_digest({"r": a})


def test_stats_snapshot():
    assert stats_snapshot(None) is None
    stats = RunningStandardizer(dim=1)
    stats.update(np.array([1.0, 3.0]))
    np.testing.assert_allclose(stats_snapshot(stats), [2.0, 2.0, np.sqrt(1.0 + 1e-5)])


def test_learn_rows_carry_head_digest(tmp_path):
    writer = TraceWriter(str(tmp_path), max_steps=10)
    writer.record_learn(1, 0, 1, "aa")
    writer.record_learn(2, 1, 2, "bb")
    writer.record_learn(3, -1, -1)
    ep0 = np.load(writer.close())
    assert ep0["gsp_head_digest"].tolist() == ["aa", "bb", ""]
