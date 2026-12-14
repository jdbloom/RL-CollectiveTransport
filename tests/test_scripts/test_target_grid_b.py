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
    assert [t.replace("ret_own_", "ret_") for t in tb.TARGETS_B] == tg.TARGETS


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
    good_b = tg._episode_sums(y, 0.5 * y, groups)
    assert tg._gain(good_b, s_c, 100, floor=True) == tg._gain(good_b, s_c, 100)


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


def test_null_thresholds_are_p95_for_ridge_and_max_for_mlp(monkeypatch):
    seen = []

    def fake_null(fit, data, bc_b, train, test, n_perm, floor, n_targets):
        seen.append((fit, n_perm, floor))
        return np.tile(np.arange(n_perm, dtype=float)[:, None], (1, n_targets))

    monkeypatch.setattr(tg, "_null", fake_null)
    res = tg.evaluate(_synthetic(0), n_boot=100, n_perm=200, allow_n_boot=True,
                      targets=tb.TARGETS_B, floor=True, n_perm_mlp=20)["models"]
    assert res["ridge"]["control"]["null_p95"] == pytest.approx(np.percentile(np.arange(200), 95))
    assert res["mlp"]["control"]["null_max"] == 19.0
    assert seen == [(tg.ridge_predict, 200, True), (tg.mlp_predict, 20, True)]


def test_null_permutes_only_the_neighbour_block_and_floors():
    d = _synthetic(0)
    train, test = tg.split_episodes(d["groups"])
    widths = []

    def fit(x_train, y_train, x_test):
        widths.append(x_train.shape[1])
        if x_train.shape[1] == d["b"].shape[1]:
            return y_train.mean(axis=0) + np.zeros((len(x_test), y_train.shape[1])) + 5.0
        assert np.array_equal(x_train[:, :3], d["b"][train])
        assert not np.array_equal(x_train[:, 3:], d["c"][train])
        return y_train.mean(axis=0) + np.zeros((len(x_test), y_train.shape[1]))

    n = len(tg.TARGETS)
    floored = tg._null(fit, d, d["b"], train, test, 2, True, n)
    raw = tg._null(fit, d, d["b"], train, test, 2, False, n)
    assert widths[:3] == [3, 5, 5]
    assert np.all(np.abs(floored) < 0.05) and np.all(raw > 1)


def _cell(gain, null, ci_low=None):
    return {"r2_b": 0.1, "r2_c": 0.1 + gain, "gain": gain,
            "ci_low": gain - 0.01 if ci_low is None else ci_low,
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
    with pytest.raises(ValueError, match="seeds"):
        tb.verdict_b({**good, "s3": _seed(0.2)})


def test_each_pass_clause_and_each_null_key_bind_alone():
    first = tb.TARGETS_B[0]
    assert tb.cell_pass_b(_cell(0.2, 0.01), "ridge")
    assert not tb.cell_pass_b(_cell(0.049, 0.01, ci_low=0.03), "ridge")
    assert not tb.cell_pass_b(_cell(0.2, 0.01, ci_low=0.0), "ridge")
    split = {**_cell(0.2, 0.01), "null_p95": 0.3}
    assert not tb.cell_pass_b(split, "ridge") and tb.cell_pass_b(split, "mlp")
    split = {**_cell(0.2, 0.01), "null_max": 0.3}
    assert tb.cell_pass_b(split, "ridge") and not tb.cell_pass_b(split, "mlp")
    only_control = {}
    for s in ("s0", "s1", "s2"):
        seed = _seed(0.0)
        for model in seed["models"]:
            seed["models"][model]["control"] = {**_cell(0.2, 0.01), "ci_high": 0.0199}
        only_control[s] = seed
    v = tb.verdict_b(only_control)
    assert v["verdict"] == "FAIL" and "control.ridge" not in v["passes"] and first + ".ridge" in v["passes"]
    for s in only_control.values():
        s["models"]["ridge"]["control"]["ci_high"] = 0.02
    assert tb.verdict_b(only_control)["verdict"] == "INVALID"


def test_main_runs_the_pre_registered_settings(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(tb, "own_return_dataset", lambda dirs: {"dirs": dirs})

    def fake_evaluate(data, n_boot, n_perm, **kw):
        calls.append((n_boot, n_perm, kw))
        return _seed(0.2)

    monkeypatch.setattr(tg, "evaluate", fake_evaluate)
    seeds = []
    for name in ("s0", "s1", "s2"):
        (tmp_path / name / "cert_x" / "trace").mkdir(parents=True)
        seeds.append(str(tmp_path / name))
    out = tmp_path / "o.json"
    tb.main(["--seeds", *seeds, "--n-boot", "1000", "--n-perm", "200", "--n-perm-mlp", "20",
             "--out", str(out)])
    assert calls == [(1000, 200, {"targets": tb.TARGETS_B, "floor": True, "n_perm_mlp": 20})] * 3
    import json
    saved = json.loads(out.read_text())
    assert saved["verdict"]["verdict"] == "PASS" and set(saved["per_seed"]) == {"s0", "s1", "s2"}


def test_wrong_counts_and_clashing_seed_names_rejected_before_any_work(tmp_path, monkeypatch):
    monkeypatch.setattr(tb, "own_return_dataset", lambda dirs: pytest.fail("work started"))
    out = ["--out", str(tmp_path / "o.json"), "--n-boot", "1000"]
    ok = ["--n-perm", "200", "--n-perm-mlp", "20"]
    for flags, match in ((["--n-perm", "200", "--n-perm-mlp", "50"], "MLP permutations"),
                         (["--n-perm", "1000", "--n-perm-mlp", "20"], "ridge permutations")):
        with pytest.raises(ValueError, match=match):
            tb.main(["--seeds", "a", "b", "c"] + flags + out)
    with pytest.raises(ValueError, match="exactly 3 seeds"):
        tb.main(["--seeds", "a", "b"] + ok + out)
    with pytest.raises(ValueError, match="share a name"):
        tb.main(["--seeds", "x/a", "y/a", "c"] + ok + out)
