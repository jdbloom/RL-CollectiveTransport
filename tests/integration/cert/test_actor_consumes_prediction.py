import re

import pytest

pytestmark = pytest.mark.integration


def test_ic_input_has_no_gsp_slot(run_main):
    trace = run_main({"INSTRUMENT_TRACE": True, "GSP": False}, episodes=1).trace
    assert trace["actor_input"].shape[1] == 31
    assert (trace["gsp_slot"] == -1).all()


def test_engaged_line_per_arm(run_main):
    res = run_main({"INSTRUMENT_TRACE": True}, episodes=1)
    gsp = res.log_text
    m = re.search(r"GSP ENGAGED arm=GSP-N slot=\[(\d+),(\d+)\)", gsp)
    assert m
    traced = {tuple(r) for r in res.trace["gsp_slot"].tolist()}
    assert traced == {(int(m.group(1)), int(m.group(2)))}
    ic = run_main({"GSP": False}, episodes=1).log_text
    assert "GSP ENGAGED arm=GSP-N slot=" in gsp
    assert "GSP DISENGAGED" not in gsp
    assert "GSP DISENGAGED arm=IC" in ic
    assert "GSP ENGAGED" not in ic
