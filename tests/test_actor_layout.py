import pytest

from src.actor_layout import actor_input_layout


def cfg(**kw):
    return {'GSP': True, 'NEIGHBORS': False, **kw}


def test_ic():
    assert actor_input_layout({'GSP': False, 'NEIGHBORS': True}, 31, 1) == ('IC', None)


def test_gsp_n():
    assert actor_input_layout(cfg(NEIGHBORS=True), 31, 1) == ('GSP-N', (31, 32))


def test_gsp_b():
    assert actor_input_layout(cfg(BROADCAST=True), 31, 1) == ('GSP-B', (31, 32))


def test_gsp_p():
    assert actor_input_layout(cfg(), 31, 1) == ('GSP-P', (31, 32))


def test_wide_output():
    assert actor_input_layout(cfg(NEIGHBORS=True), 31, 10) == ('GSP-N', (31, 41))


def test_jepa_uses_encoder_dim():
    c = cfg(NEIGHBORS=True, GSP_JEPA_ENABLED=True, GSP_ENCODER_DIM=32)
    assert actor_input_layout(c, 31, 1) == ('GSP-N', (31, 63))


def test_latent_primary_starts_at_zero():
    c = cfg(NEIGHBORS=True, GSP_JEPA_ENABLED=True, GSP_ENCODER_DIM=32)
    assert actor_input_layout(c, 31, 1, latent_primary=True) == ('GSP-N', (0, 32))


def test_both_flags_raise():
    with pytest.raises(ValueError):
        actor_input_layout(cfg(NEIGHBORS=True, BROADCAST=True), 31, 1)
