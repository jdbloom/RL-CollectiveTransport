import json
import math
import subprocess

import numpy as np
import pytest

from scripts.cert import head_skill
from scripts.cert.head_skill import (EVAL_POINTS, FAIL_MESSAGE, eval_seed, evaluate,
                                     head_dataset, head_skill_metrics, head_updates,
                                     point_status, report, verdict12)
from src.instrument_trace import TraceWriter

R, T, SLOT = 4, 12, slice(31, 32)


def _thetas(seed):
    rng = np.random.default_rng(seed)
    return np.cumsum(np.concatenate(([350.0], rng.normal(scale=0.3, size=T))))


def _label(old_deg, new_deg):
    d = (new_deg % 360 - old_deg % 360 + 180) % 360 - 180
    return float(np.clip(math.radians(d) * 100, -1, 1))


def _write_episode(writer, theta, pred_of, test_mode=True, noise=0.0, used_of=None):
    for t in range(T + 1):
        writer.record_env(t, theta[t], np.zeros(R), np.zeros((R, 24)), np.zeros(R),
                          np.zeros((R, 2)), (0.0, 0.0), np.zeros((R, 3)))
    for s in range(1, T + 1):
        for i in range(R):
            pred = np.array([np.nan]) if s == 1 else np.array([pred_of(s, i)])
            used = pred if used_of is None else np.array([used_of(s, i)])
            writer.record_act(s, i, 1, np.zeros(32), pred, SLOT, test_mode,
                              np.array([0.0 if s == 1 else noise]), used, "none")
    writer.close()


def _exact(theta):
    return lambda s, i: _label(theta[s - 1], theta[s])


def test_prediction_equal_to_label_gives_r2_one(tmp_path):
    w = TraceWriter(str(tmp_path / "trace"), T)
    thetas = [_thetas(k) for k in range(3)]
    for th in thetas:
        _write_episode(w, th, _exact(th))
    d = head_dataset([tmp_path / "trace"])
    n = 3 * (T - 1) * R
    assert d["pred"].shape == d["y"].shape == d["persist"].shape == d["groups"].shape == (n,)
    k = 0
    for ep, th in enumerate(thetas):
        for s in range(2, T + 1):
            for i in range(R):
                assert d["groups"][k] == ep
                assert d["y"][k] == pytest.approx(_label(th[s - 1], th[s]), abs=1e-12)
                assert d["persist"][k] == pytest.approx(_label(th[s - 2], th[s - 1]), abs=1e-12)
                k += 1
    assert d["y_steps"].shape == (3 * (T - 1),)
    m = head_skill_metrics(d, n_boot=200)
    assert m["r2_head"] == pytest.approx(1.0, abs=1e-12)
    assert m["r2_const"] < 0.0 + 1e-9
    assert m["head_minus_const"]["point"] > 0 and m["head_minus_persist"]["point"] > 0


def test_one_step_late_prediction_equals_persistence(tmp_path):
    w = TraceWriter(str(tmp_path / "trace"), T)
    for k in range(5):
        th = _thetas(k)
        _write_episode(w, th, lambda s, i, th=th: _label(th[s - 2], th[s - 1]) if s > 1 else 0.0)
    m = head_skill_metrics(head_dataset([tmp_path / "trace"]), n_boot=200)
    assert m["head_minus_persist"]["point"] == pytest.approx(0.0, abs=1e-12)
    assert m["r2_head"] < 1.0


def test_constant_baseline_is_leave_one_episode_out_mean():
    groups = np.repeat(np.arange(3), 2)
    y = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    d = {"y": y, "pred": y.copy(), "persist": y.copy(), "groups": groups,
         "y_steps": y, "robot_spread": np.zeros(6)}
    m = head_skill_metrics(d, n_boot=50)
    const = np.array([7, 7, 5, 5, 3, 3], dtype=float)
    sst = ((y - y.mean()) ** 2).sum()
    assert m["r2_const"] == pytest.approx(1 - ((y - const) ** 2).sum() / sst)


def test_bootstrap_ci_brackets_point_and_is_reproducible(tmp_path):
    w = TraceWriter(str(tmp_path / "trace"), T)
    rng = np.random.default_rng(0)
    for k in range(5):
        th = _thetas(k)
        noisy = {(s, i): _label(th[s - 1], th[s]) + rng.normal(scale=0.05)
                 for s in range(2, T + 1) for i in range(R)}
        _write_episode(w, th, lambda s, i, n=noisy: n[(s, i)])
    d = head_dataset([tmp_path / "trace"])
    a, b = head_skill_metrics(d, n_boot=1000), head_skill_metrics(d, n_boot=1000)
    assert a == b
    for key in ("head_minus_const", "head_minus_persist"):
        assert a[key]["ci_low"] <= a[key]["point"] <= a[key]["ci_high"]
    assert a["n_boot"] == 1000


def test_saturation_fraction_counts_clipped_steps(tmp_path):
    th = np.full(T + 1, 10.0)
    th[3:] += math.degrees(0.02)
    th[6:] += math.degrees(0.005)
    w = TraceWriter(str(tmp_path / "trace"), T)
    _write_episode(w, th, _exact(th))
    _write_episode(w, th, _exact(th))
    m = head_skill_metrics(head_dataset([tmp_path / "trace"]), n_boot=10)
    assert m["saturated_frac"] == pytest.approx(1 / (T - 1))


@pytest.mark.parametrize("kwargs,match", [
    ({"test_mode": False}, "test mode"),
    ({"noise": 0.01}, "noise"),
    ({"used_of": lambda s, i: 0.5}, "consumed"),
])
def test_non_eval_trace_fails_loud(tmp_path, kwargs, match):
    w = TraceWriter(str(tmp_path / "trace"), T)
    th = _thetas(0)
    _write_episode(w, th, _exact(th), **kwargs)
    with pytest.raises(ValueError, match=match):
        head_dataset([tmp_path / "trace"])


def test_missing_prediction_after_first_step_fails_loud(tmp_path):
    w = TraceWriter(str(tmp_path / "trace"), T)
    th = _thetas(0)
    _write_episode(w, th, lambda s, i: np.nan if s == 5 else 0.1)
    with pytest.raises(ValueError, match="prediction"):
        head_dataset([tmp_path / "trace"])


def test_missing_env_row_fails_loud(tmp_path):
    w = TraceWriter(str(tmp_path / "trace"), T)
    for s in range(1, T + 1):
        for i in range(R):
            w.record_act(s, i, 1, np.zeros(32), np.array([0.1]), SLOT, True,
                         np.array([0.0]), np.array([0.1]), "none")
    w.close()
    with pytest.raises(ValueError, match="env"):
        head_dataset([tmp_path / "trace"])


def test_too_few_episodes_fails_loud():
    d = {"y": np.ones(4), "pred": np.ones(4), "persist": np.ones(4),
         "groups": np.zeros(4, dtype=int), "y_steps": np.ones(1), "robot_spread": np.zeros(1)}
    with pytest.raises(ValueError, match="episodes"):
        head_skill_metrics(d, n_boot=10)


def _metrics(dc=0.1, lc=0.05, dp=0.1, lp=0.05):
    return {"head_minus_const": {"point": dc, "ci_low": lc, "ci_high": dc + 0.1},
            "head_minus_persist": {"point": dp, "ci_low": lp, "ci_high": dp + 0.1}}


def _final(metrics, n_crashed=0):
    return {"metrics": metrics, "n_crashed": n_crashed, "n_episodes": 5}


def test_point_status():
    assert point_status(_metrics(), 0, 5) == {"status": "VALID", "reasons": []}
    assert point_status(_metrics(), 1, 5)["status"] == "INVALID"
    assert point_status(None, 0, 5)["status"] == "INVALID"
    assert point_status(_metrics(lp=float("nan")), 0, 5)["status"] == "INVALID"
    assert point_status(_metrics(dc=float("inf")), 0, 5)["status"] == "INVALID"


def test_verdict_pass_two_of_three():
    v = verdict12({2000: _final(_metrics()), 2001: _final(_metrics()),
                   2002: _final(_metrics(dp=-0.1))})
    assert v["verdict"] == "PASS" and v["n_beating"] == 2


def test_verdict_fail_message():
    v = verdict12({2000: _final(_metrics()), 2001: _final(_metrics(lc=-0.01)),
                   2002: _final(_metrics(dp=-0.1))})
    assert v["verdict"] == "FAIL" and v["message"] == FAIL_MESSAGE
    assert FAIL_MESSAGE == "offset 1000 starves the head"


@pytest.mark.parametrize("bad", [
    _metrics(dc=0.0), _metrics(lc=0.0), _metrics(dp=0.0), _metrics(lp=0.0),
    _metrics(dc=0.0, lc=0.0),
])
def test_verdict_boundaries_are_strict(bad):
    v = verdict12({2000: _final(_metrics()), 2001: _final(bad), 2002: _final(bad)})
    assert v["verdict"] == "FAIL"
    assert v["seeds"]["2001"]["beats"] is False


def test_tiny_positive_margin_beats():
    v = verdict12({s: _final(_metrics(1e-9, 1e-12, 1e-9, 1e-12)) for s in (1, 2, 3)})
    assert v["verdict"] == "PASS"


@pytest.mark.parametrize("final", [
    _final(_metrics(), n_crashed=1), _final(_metrics(lc=float("nan"))),
    _final(_metrics(dp=float("-inf"))), _final(None),
])
def test_invalid_final_point_counts_not_beating_and_is_flagged(final):
    v = verdict12({2000: _final(_metrics()), 2001: _final(_metrics()), 2002: final})
    assert v["verdict"] == "PASS"
    assert v["flagged"] == ["2002"]
    assert v["seeds"]["2002"]["status"] == "INVALID" and v["seeds"]["2002"]["beats"] is False
    v = verdict12({2000: _final(_metrics()), 2001: final, 2002: final})
    assert v["verdict"] == "FAIL" and v["flagged"] == ["2001", "2002"]


def test_verdict_requires_three_seeds():
    with pytest.raises(ValueError, match="3 seeds"):
        verdict12({2000: _final(_metrics()), 2001: _final(_metrics())})


def test_head_updates_parsed_per_episode():
    log = ("x GSP offset=1000 head_updates_per_episode=4 attempts=4\n"
           "y GSP offset=1000 head_updates_per_episode=5 attempts=5\n")
    assert head_updates(log, 1000) == [{"updates": 4, "attempts": 4},
                                       {"updates": 5, "attempts": 5}]
    with pytest.raises(RuntimeError, match="offset"):
        head_updates(log, 10)
    with pytest.raises(RuntimeError, match="head_updates"):
        head_updates("nothing", 1000)


def test_eval_points_and_seeds():
    assert EVAL_POINTS == (50, 100, 150, 200, 250, 290)
    seeds = {eval_seed(s, k) for s in (2000, 2001, 2002) for k in range(5)}
    assert len(seeds) == 15
    assert eval_seed(2000, 0) == 2000100
    task11 = {s * 1000 + k for s in (2000, 2001, 2002) for k in range(50)}
    assert not seeds & task11


@pytest.mark.parametrize("exc", [
    subprocess.CalledProcessError(1, ["generate_argos.py"]),
    subprocess.TimeoutExpired(["argos3"], 10),
    RuntimeError("Main.py exited 1"),
    OSError("no such file"),
])
def test_eval_launch_failures_count_as_crash(tmp_path, monkeypatch, capsys, exc):
    calls = []

    def fake_launch(*args, **kwargs):
        calls.append(args)
        raise exc

    monkeypatch.setattr(head_skill, "launch", fake_launch)
    out = evaluate(tmp_path, {"EPISODE_TIME": 10, "GSP": True, "NEIGHBORS": True}, seed=2000,
                   model_dir=tmp_path, model_num=50, n_episodes=3, episode_time=None)
    assert [c[3] for c in calls] == [2000100, 2000101, 2000102]
    assert all(c[1]["GSP_LEARNING_FREQUENCY"] == 1000 and c[1]["INSTRUMENT_TRACE"]
               for c in calls)
    assert out["n_crashed"] == 3 and out["trace_dirs"] == []
    assert "EVAL CRASHED" in capsys.readouterr().err


def test_non_gsp_n_config_fails_loud(tmp_path):
    with pytest.raises(ValueError, match="GSP-N"):
        evaluate(tmp_path, {"EPISODE_TIME": 10, "GSP": True, "NEIGHBORS": False}, seed=2000,
                 model_dir=tmp_path, model_num=50, n_episodes=1, episode_time=None)


def _eval_dir(tmp_path, name, seed, model_num, trace_dirs, n_crashed=0):
    d = tmp_path / name
    d.mkdir()
    (d / "eval.json").write_text(json.dumps({
        "arm": "GSP-N", "seed": seed, "model_num": model_num, "episode_time": T,
        "config": "c.yml", "n_episodes": 5, "n_crashed": n_crashed,
        "trace_dirs": trace_dirs}))
    return d


def test_report_curves_and_partial_verdict(tmp_path):
    for k in range(5):
        th = _thetas(k)
        w = TraceWriter(str(tmp_path / "e" / f"t{k}"), T)
        _write_episode(w, th, _exact(th))
    traces = [f"t{k}" for k in range(5)]
    d = tmp_path / "e"
    (d / "eval.json").write_text(json.dumps({
        "arm": "GSP-N", "seed": 2000, "model_num": 290, "episode_time": T, "config": "c.yml",
        "n_episodes": 5, "n_crashed": 0, "trace_dirs": traces}))
    crashed = _eval_dir(tmp_path, "c", 2000, 250, [], n_crashed=5)
    r = report([d, crashed], [], n_boot=100)
    pts = {p["model_num"]: p for p in r["curves"]["2000"]}
    assert pts[290]["status"]["status"] == "VALID"
    assert pts[290]["metrics"]["r2_head"] == pytest.approx(1.0)
    assert pts[250]["status"]["status"] == "INVALID" and pts[250]["metrics"] is None
    assert r["verdict"]["verdict"] == "NOT_EVALUATED"
    assert "3 seeds" in r["verdict"]["reason"]


def test_report_rejects_duplicate_point(tmp_path):
    a = _eval_dir(tmp_path, "a", 2000, 290, [], n_crashed=5)
    b = _eval_dir(tmp_path, "b", 2000, 290, [], n_crashed=5)
    with pytest.raises(ValueError, match="duplicate"):
        report([a, b], [], n_boot=10)
