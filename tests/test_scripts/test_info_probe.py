import numpy as np
import pytest

from scripts.cert.info_probe import info_gain, permutation_null, permute_across_episodes, split_episodes, verdict

N_EP, STEPS = 40, 200


def _data(seed, neigh_weight):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(N_EP), STEPS)
    own = rng.normal(size=(groups.size, 5))
    neigh = rng.normal(size=(groups.size, 2))
    y = own @ np.array([1.0, -0.5, 0.3, 0.0, 0.2]) + neigh_weight * neigh[:, 0] \
        + rng.normal(scale=0.5, size=groups.size)
    return own, neigh, y, groups


def test_own_only_target_has_no_gain():
    own, neigh, y, groups = _data(0, 0.0)
    r = info_gain(own, neigh, y, groups, n_boot=300)
    assert set(r) == {"r2_own", "r2_full", "delta", "ci_low", "ci_high"}
    assert r["r2_own"] > 0.5
    assert r["ci_high"] < 0.02


def test_neighbour_target_has_gain():
    own, neigh, y, groups = _data(1, 1.0)
    r = info_gain(own, neigh, y, groups, n_boot=300)
    assert r["ci_low"] > 0.05
    assert r["ci_low"] <= r["delta"] <= r["ci_high"]


def test_permuted_neighbours_remove_gain():
    own, neigh, y, groups = _data(2, 1.0)
    permuted = permute_across_episodes(neigh, groups, np.random.default_rng(0))
    r = info_gain(own, permuted, y, groups, n_boot=300)
    assert abs(r["delta"]) < 0.01


def test_permute_moves_every_episode_and_keeps_order():
    groups = np.repeat(np.arange(5), [3, 3, 4, 3, 3])
    neigh = np.stack([groups * 100 + np.arange(groups.size), groups], axis=1).astype(float)
    out = permute_across_episodes(neigh, groups, np.random.default_rng(1))
    for g in range(5):
        rows = out[groups == g]
        donor = set(rows[:, 1])
        assert len(donor) == 1 and g not in donor
        source = neigh[groups == donor.pop(), 0]
        assert np.array_equal(rows[:, 0], source[np.arange(len(rows)) % len(source)])


def test_permutation_null_shape_and_centred():
    own, neigh, y, groups = _data(3, 1.0)
    null = permutation_null(own, neigh, y, groups, 20, np.random.default_rng(0))
    assert null.shape == (20,)
    assert np.all(np.abs(null) < 0.01)


def test_split_holds_out_whole_episodes():
    groups = np.repeat(np.arange(N_EP), STEPS)
    train, test = split_episodes(groups)
    assert train.sum() + test.sum() == groups.size
    assert not set(groups[train]) & set(groups[test])
    assert len(set(groups[test])) == N_EP // 2


def _res(delta, lo, hi):
    return {"r2_own": 0.1, "r2_full": 0.1 + delta, "delta": delta, "ci_low": lo, "ci_high": hi}


NULL = np.linspace(-0.01, 0.02, 200)
CONTROL_OK = _res(0.0, -0.001, 0.001)


OK_SEEDS = {2000: (0, 50), 2001: (0, 50), 2002: (0, 50)}


@pytest.mark.parametrize("target,null,control,expected", [
    (_res(0.10, 0.06, 0.14), NULL, CONTROL_OK, "PASS"),
    (_res(0.05, 0.01, 0.09), NULL, CONTROL_OK, "PASS"),
    (_res(0.049, 0.01, 0.09), NULL, CONTROL_OK, "FAIL"),
    (_res(0.10, 0.0, 0.2), NULL, CONTROL_OK, "FAIL"),
    (_res(0.10, 0.06, 0.14), np.full(200, 0.2), CONTROL_OK, "FAIL"),
    (_res(0.10, 0.06, 0.14), NULL, _res(0.0, -0.01, 0.02), "INVALID"),
])
def test_verdict(target, null, control, expected):
    assert verdict(target, null, control, crashes=OK_SEEDS)["verdict"] == expected


@pytest.mark.parametrize("crashes,expected", [
    ({2000: (5, 50), 2001: (5, 50), 2002: (5, 50)}, "PASS"),
    ({2000: (6, 50), 2001: (0, 50), 2002: (0, 50)}, "INVALID"),
    ({2000: (8, 50), 2001: (0, 50), 2002: (0, 50)}, "INVALID"),
    ({2000: (1, 10)}, "PASS"),
    ({2000: (2, 10)}, "INVALID"),
])
def test_verdict_crash_rule_is_per_seed(crashes, expected):
    r = verdict(_res(0.10, 0.06, 0.14), NULL, CONTROL_OK, crashes=crashes)
    assert r["verdict"] == expected
    if expected == "INVALID":
        assert any("crashed" in reason for reason in r["reasons"])


@pytest.mark.parametrize("field,where", [
    ("ci_high", "control"), ("delta", "control"), ("ci_low", "control"),
    ("delta", "target"), ("ci_low", "target"), ("ci_high", "target"),
])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_verdict_non_finite_is_invalid(field, where, bad):
    target, control = _res(0.10, 0.06, 0.14), dict(CONTROL_OK)
    {"target": target, "control": control}[where][field] = bad
    r = verdict(target, NULL, control, crashes=OK_SEEDS)
    assert r["verdict"] == "INVALID"
    assert f"non-finite {where}.{field}" in r["reasons"]


def test_verdict_non_finite_null_is_invalid():
    null = NULL.copy()
    null[3] = np.nan
    r = verdict(_res(0.10, 0.06, 0.14), null, CONTROL_OK, crashes=OK_SEEDS)
    assert r["verdict"] == "INVALID" and "non-finite null" in r["reasons"]


def test_verdict_needs_200_perms():
    with pytest.raises(ValueError):
        verdict(_res(0.1, 0.06, 0.14), NULL[:199], CONTROL_OK, crashes=OK_SEEDS)


def test_verdict_empty_crashes_fails_loud():
    with pytest.raises(ValueError, match="crashes"):
        verdict(_res(0.10, 0.06, 0.14), NULL, CONTROL_OK, crashes={})


@pytest.mark.parametrize("where", ["target", "control"])
@pytest.mark.parametrize("field", ["delta", "ci_low", "ci_high"])
def test_verdict_none_field_is_invalid(field, where):
    target, control = _res(0.10, 0.06, 0.14), dict(CONTROL_OK)
    (target if where == "target" else control)[field] = None
    r = verdict(target, NULL, control, crashes=OK_SEEDS)
    assert r["verdict"] == "INVALID" and f"non-finite {where}.{field}" in r["reasons"]
