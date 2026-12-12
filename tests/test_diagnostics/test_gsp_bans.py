import pytest

from src.gsp_bans import LEAKING_ENRICHMENT_FLAGS, reject_banned_gsp_config

BASE = {"GSP": True, "NEIGHBORS": True, "RECURRENT": False}


def test_base_config_allowed():
    reject_banned_gsp_config(dict(BASE))
    reject_banned_gsp_config({**BASE, "GSP_STORE_FORCE_THRESHOLD": 0.0,
                              "GSP_INPUT_TEMPORAL_STACK_K": 1,
                              **{flag: False for flag in LEAKING_ENRICHMENT_FLAGS}})
    reject_banned_gsp_config({**BASE, "GSP_STORE_FORCE_THRESHOLD": None,
                              "GSP_INPUT_TEMPORAL_STACK_K": None})


@pytest.mark.parametrize("value", [0.5, 4.0, -1.0])
def test_store_threshold_banned(value):
    with pytest.raises(ValueError, match="C-18/C-19"):
        reject_banned_gsp_config({**BASE, "GSP_STORE_FORCE_THRESHOLD": value})


def test_temporal_stack_banned():
    with pytest.raises(ValueError, match="GSP_INPUT_TEMPORAL_STACK_K=2 is banned .C-24"):
        reject_banned_gsp_config({**BASE, "GSP_INPUT_TEMPORAL_STACK_K": 2})


def test_recurrent_gsp_n_banned():
    with pytest.raises(ValueError, match="R-GSP-N.*C-24"):
        reject_banned_gsp_config({**BASE, "RECURRENT": True})
    reject_banned_gsp_config({**BASE, "RECURRENT": True, "NEIGHBORS": False})


@pytest.mark.parametrize("flag", LEAKING_ENRICHMENT_FLAGS)
def test_leaking_enrichment_banned(flag):
    with pytest.raises(ValueError, match=f"{flag} banned .C-24"):
        reject_banned_gsp_config({**BASE, flag: True})


def test_six_leaking_flags():
    assert set(LEAKING_ENRICHMENT_FLAGS) == {
        "GSP_INPUT_INCLUDE_GOAL", "GSP_INPUT_INCLUDE_CYL_REL", "GSP_INPUT_FULL_PROX",
        "GSP_INPUT_INCLUDE_CYL_BEARING_DELTA", "GSP_INPUT_INCLUDE_PAYLOAD_STATE",
        "GSP_INPUT_INCLUDE_SELF_DYNAMICS"}
