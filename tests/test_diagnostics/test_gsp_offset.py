import pytest

from src.gsp_offset import EpisodeOffsetMeter, gsp_learning_offset


@pytest.mark.parametrize("value", [1, 10, 1000])
def test_valid_offset_returned(value):
    assert gsp_learning_offset({"GSP_LEARNING_FREQUENCY": value}) == value


@pytest.mark.parametrize("value", [None, 0, -5, 2.5, 10.0, "10", True])
def test_invalid_offset_raises(value):
    with pytest.raises(ValueError, match="GSP_LEARNING_FREQUENCY"):
        gsp_learning_offset({"GSP_LEARNING_FREQUENCY": value})


def test_missing_offset_raises():
    with pytest.raises(ValueError, match="GSP_LEARNING_FREQUENCY"):
        gsp_learning_offset({})


class _Head:
    def __init__(self):
        self.gsp_networks = {"learn_step_counter": 0}
        self.attempts = 0


def test_meter_reports_per_episode_deltas():
    head = _Head()
    meter = EpisodeOffsetMeter(10, [head], lambda m: m.attempts)
    meter.start_episode()
    head.gsp_networks["learn_step_counter"] += 3
    head.attempts += 5
    assert meter.end_episode() == "GSP offset=10 head_updates_per_episode=3 attempts=5"
    meter.start_episode()
    head.gsp_networks["learn_step_counter"] += 1
    head.attempts += 1
    assert meter.end_episode() == "GSP offset=10 head_updates_per_episode=1 attempts=1"


def test_meter_sums_over_models():
    heads = [_Head(), _Head()]
    meter = EpisodeOffsetMeter(4, heads, lambda m: m.attempts)
    meter.start_episode()
    for h in heads:
        h.gsp_networks["learn_step_counter"] += 2
        h.attempts += 2
    assert meter.end_episode() == "GSP offset=4 head_updates_per_episode=4 attempts=4"
