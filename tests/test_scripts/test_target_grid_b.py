import numpy as np
import pytest

from scripts.cert import target_grid as tg
from scripts.cert import target_grid_b as tb
from tests.test_scripts.test_target_grid import R, T, _synthetic, _trace


def test_own_return_is_this_robots_reward_only():
    tr = _trace()
    tr["env_reward"] = (tr["rew_step"] * (tr["rew_robot"] + 1)).astype(float)
    out = tg.episode_arrays(tr, "ep")
    per = len(out["y"]) // R
    j = tg.RET_HORIZONS.index(10)
    for i in range(R):
        assert out["y_own"][i * per, j] == pytest.approx((i + 1) * sum(range(1, 11)))
    team = out["y"][0, tg.TARGETS.index("ret_10")]
    assert team == pytest.approx(np.mean([(i + 1) * sum(range(1, 11)) for i in range(R)]))


def test_own_return_dataset_swaps_only_the_return_columns(tmp_path):
    for e in range(4):
        tr = _trace(seed=e)
        tr["env_reward"] = (tr["rew_step"] * (tr["rew_robot"] + 1)).astype(float)
        np.savez(tmp_path / f"trace_ep{e}.npz", **tr)
    base = tg.build_grid_dataset([str(tmp_path)])
    data = tb.own_return_dataset([str(tmp_path)])
    cols = [tg.TARGETS.index(f"ret_{k}") for k in tg.RET_HORIZONS]
    rest = [j for j in range(len(tg.TARGETS)) if j not in cols]
    assert np.array_equal(data["y"][:, cols], base["y_own"])
    assert np.array_equal(data["y"][:, rest], base["y"][:, rest])
    assert not np.array_equal(data["y"][:, cols], base["y"][:, cols])
    assert len(tb.TARGETS_B) == len(tg.TARGETS)


def test_floor_stops_a_bad_baseline_inflating_the_gain():
    n_ep, per = 8, 50
    groups = np.repeat(np.arange(n_ep), per)
    y = np.random.default_rng(0).normal(size=n_ep * per)
    s_b = tg._episode_sums(y, y + 3.0, groups)
    s_c = tg._episode_sums(y, np.zeros_like(y) + y.mean(), groups)
    raw = tg._gain(s_b, s_c, 100)
    floored = tg._gain(s_b, s_c, 100, floor=True)
    assert raw["r2_b"] < -1 and raw["gain"] > 1
    assert abs(floored["gain"]) < 0.05 and floored["ci_high"] < 0.05
    assert floored["r2_b"] == raw["r2_b"]


def test_target_count_mismatch_raises():
    with pytest.raises(ValueError, match="targets"):
        tg.evaluate(_synthetic(0), n_boot=1000, n_perm=200, models=("ridge",), targets=["x"])


def test_mlp_null_is_recorded_and_a_real_signal_clears_it():
    d = _synthetic(2)
    d["y"][:, 0] = np.abs(d["c"][:, 0])
    cells = tg.evaluate(d, n_boot=100, n_perm=200, allow_n_boot=True, models=("mlp",),
                        targets=tb.TARGETS_B, floor=True, n_perm_mlp=3)["models"]["mlp"]
    assert tb.cell_pass_b(cells[tb.TARGETS_B[0]], "mlp")
    assert cells[tb.TARGETS_B[0]]["gain"] > 2 * cells[tb.TARGETS_B[0]]["null_max"]
    assert all("null_max" in c for c in cells.values())


def _cell(gain, null):
    return {"r2_b": 0.1, "r2_c": 0.1 + gain, "gain": gain, "ci_low": gain - 0.01,
            "ci_high": gain + 0.01, "r2_a": 0.0, "null_p95": null, "null_max": null}


def _seed(gain_first, control_ci_high=0.0, null=0.01):
    cells = {t: _cell(0.0, null) for t in tb.TARGETS_B}
    cells[tb.TARGETS_B[0]] = _cell(gain_first, null)
    cells["control"] = {**_cell(0.0, null), "ci_high": control_ci_high}
    return {"models": {"ridge": dict(cells), "mlp": dict(cells)}}


def test_verdict_needs_every_seed_and_respects_null_and_control():
    good = {"s0": _seed(0.2), "s1": _seed(0.2), "s2": _seed(0.2)}
    v = tb.verdict_b(good)
    assert v["verdict"] == "PASS"
    assert {(r["target"], r["model"]) for r in v["robust"]} == {
        (tb.TARGETS_B[0], "ridge"), (tb.TARGETS_B[0], "mlp")}
    two = {**good, "s2": _seed(0.01)}
    v = tb.verdict_b(two)
    assert v["verdict"] == "FAIL" and v["passes"][f"{tb.TARGETS_B[0]}.mlp"] == ["s0", "s1"]
    assert tb.verdict_b({**good, "s2": _seed(0.2, null=0.3)})["verdict"] == "FAIL"
    assert tb.verdict_b({**good, "s2": _seed(0.2, control_ci_high=0.05)})["verdict"] == "INVALID"
    nan = {**good, "s2": _seed(float("nan"))}
    assert tb.verdict_b(nan)["verdict"] == "INVALID"
    with pytest.raises(ValueError, match="seeds"):
        tb.verdict_b({"s0": _seed(0.2), "s1": _seed(0.2)})


def test_too_few_mlp_permutations_and_duplicate_seed_rejected(tmp_path):
    base = ["--n-boot", "1000", "--n-perm", "200", "--out", str(tmp_path / "o.json")]
    with pytest.raises(ValueError, match="MLP permutations"):
        tb.main(["--seeds", "a", "b", "c", "--n-perm-mlp", "5"] + base)
    with pytest.raises(ValueError, match="twice"):
        tb.main(["--seeds", "a", "a", "c", "--n-perm-mlp", "20"] + base)
