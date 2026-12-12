import numpy as np
import pytest

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("arm,overrides", [("IC", {"GSP": False}), ("GSP-N", {})])
def test_one_network_for_all_robots(run_main, arm, overrides):
    trace = run_main({"INSTRUMENT_TRACE": True, **overrides}, episodes=2).trace
    assert len(trace["policy_id"]) > 0
    assert len(np.unique(trace["robot"])) > 1
    assert len(set(trace["policy_id"].tolist())) == 1
