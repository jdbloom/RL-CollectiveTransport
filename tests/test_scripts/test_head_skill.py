import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts.cert import head_skill
from scripts.cert.head_skill import (EVAL_POINTS, LEARN_STEPS,
                                     SECONDARY_LABEL, SEEDS, eval_seed, evaluate, head_dataset,
                                     head_skill_metrics, head_updates, main, point_status,
                                     report, verdict12, verdict12_secondary)
from scripts.cert.launch import RunResult
from src.instrument_trace import TraceWriter

R, T, SLOT = 4, 12, slice(31, 32)


def _thetas(seed):
    rng = np.random.default_rng(seed)
    return np.cumsum(np.concatenate(([350.0], rng.normal(scale=0.3, size=T))))


def _label(old_deg, new_deg):
    d = (new_deg % 360 - old_deg % 360 + 180) % 360 - 180
    return float(np.clip(math.radians(d) * 100, -1, 1))


def _write_episode(writer, theta, pred_of, test_mode=True, noise=0.0, used_of=None, steps=T,
                   dup_env=None, dup_act=None, noise_of=None, act_of=None, top_of=None,
                   mode_of=None):
    for t in range(steps + 1):
        writer.record_env(t, theta[t], np.zeros(R), np.zeros((R, 24)), np.zeros(R),
                          np.zeros((R, 2)), (0.0, 0.0), np.zeros((R, 3)))
        if t == dup_env:
            writer.record_env(t, theta[t] + 1.0, np.zeros(R), np.zeros((R, 24)), np.zeros(R),
                              np.zeros((R, 2)), (0.0, 0.0), np.zeros((R, 3)))
    for s in range(1, steps + 1):
        for i in range(R):
            pred = np.array([np.nan]) if s == 1 else np.array([pred_of(s, i)])
            used = pred if used_of is None else np.array([used_of(s, i)])
            n = noise if noise_of is None or s == 1 else noise_of(s, i)
            acts = {} if act_of is None else dict(zip(("actor_action", "actor_greedy"),
                                                      act_of(s, i)))
            if top_of is not None:
                acts["vote_top_count"] = top_of(s, i)
            for _ in range(2 if (s, i) == dup_act else 1):
                writer.record_act(s, i, 1, np.zeros(32), pred, SLOT, test_mode,
                                  np.array([0.0 if s == 1 else n]), used,
                                  "none" if mode_of is None else mode_of(s, i), **acts)
    writer.close()


def _exact(theta):
    return lambda s, i: _label(theta[s - 1], theta[s])


def test_prediction_equal_to_label_gives_r2_one(tmp_path):
    w = TraceWriter(str(tmp_path / "trace"), T)
    thetas = [_thetas(k) for k in range(3)]
    for th in thetas:
        _write_episode(w, th, _exact(th))
    d = head_dataset([tmp_path / "trace"], T)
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
    m = head_skill_metrics(head_dataset([tmp_path / "trace"], T), n_boot=200)
    assert m["head_minus_persist"]["point"] == pytest.approx(0.0, abs=1e-12)
    assert m["r2_head"] < 1.0


def test_constant_baseline_is_leave_one_episode_out_mean():
    groups = np.repeat(np.arange(3), 2)
    y = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    d = {"y": y, "pred": y.copy(), "persist": y.copy(), "groups": groups,
         "y_steps": y, "robot_spread": np.zeros(6), "episode_len": np.full(3, 3),
         "episode_time": 3}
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
    d = head_dataset([tmp_path / "trace"], T)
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
    m = head_skill_metrics(head_dataset([tmp_path / "trace"], T), n_boot=10)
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
        head_dataset([tmp_path / "trace"], T)


def test_missing_prediction_after_first_step_fails_loud(tmp_path):
    w = TraceWriter(str(tmp_path / "trace"), T)
    th = _thetas(0)
    _write_episode(w, th, lambda s, i: np.nan if s == 5 else 0.1)
    with pytest.raises(ValueError, match="prediction"):
        head_dataset([tmp_path / "trace"], T)


def test_missing_env_row_fails_loud(tmp_path):
    w = TraceWriter(str(tmp_path / "trace"), T)
    for s in range(1, T + 1):
        for i in range(R):
            w.record_act(s, i, 1, np.zeros(32), np.array([0.1]), SLOT, True,
                         np.array([0.0]), np.array([0.1]), "none")
    w.close()
    with pytest.raises(ValueError, match="env"):
        head_dataset([tmp_path / "trace"], T)


def test_too_few_episodes_fails_loud():
    d = {"y": np.ones(4), "pred": np.ones(4), "persist": np.ones(4),
         "groups": np.zeros(4, dtype=int), "y_steps": np.ones(1), "robot_spread": np.zeros(1),
         "episode_len": np.array([2]), "episode_time": 2}
    with pytest.raises(ValueError, match="episodes"):
        head_skill_metrics(d, n_boot=10)


@pytest.mark.parametrize("dup", [{"dup_env": 4}, {"dup_act": (4, 1)}])
def test_duplicate_trace_rows_fail_loud(tmp_path, dup):
    w = TraceWriter(str(tmp_path / "trace"), T)
    th = _thetas(0)
    _write_episode(w, th, _exact(th), **dup)
    with pytest.raises(ValueError, match="duplicate"):
        head_dataset([tmp_path / "trace"], T)


def test_early_ending_episode_keeps_final_transition_and_logs(tmp_path, capsys):
    w = TraceWriter(str(tmp_path / "trace"), T)
    th = _thetas(0)
    _write_episode(w, th, _exact(th), steps=7)
    _write_episode(w, th, _exact(th))
    d = head_dataset([tmp_path / "trace"], T)
    assert d["y"].size == ((7 - 1) + (T - 1)) * R
    assert d["y"][(7 - 2) * R] == pytest.approx(_label(th[6], th[7]))
    assert d["episode_len"].tolist() == [7, T]
    err = capsys.readouterr().err
    assert "EARLY END" in err and "last act step 7 < EPISODE_TIME 12" in err
    assert "final transition kept" in err
    m = head_skill_metrics(d, n_boot=10)
    assert m["n_early_end"] == 1 and m["r2_head"] == pytest.approx(1.0)


def test_act_steps_beyond_episode_time_fail_loud(tmp_path):
    w = TraceWriter(str(tmp_path / "trace"), T)
    th = _thetas(0)
    _write_episode(w, th, _exact(th))
    with pytest.raises(ValueError, match="EPISODE_TIME"):
        head_dataset([tmp_path / "trace"], T - 1)


def _metrics(dc=0.1, lc=0.05, dp=0.1, lp=0.05, r2h=0.5, r2p=0.4):
    return {"r2_head": r2h, "r2_persist": r2p,"head_minus_const": {"point": dc, "ci_low": lc, "ci_high": dc + 0.1},
            "head_minus_persist": {"point": dp, "ci_low": lp, "ci_high": dp + 0.1}}


def _final(metrics, n_crashed=0):
    return {"metrics": metrics, "n_crashed": n_crashed, "n_episodes": 5}


def _three(a, b, c):
    return dict(zip(SEEDS, (a, b, c)))


def test_point_status():
    assert point_status(_metrics(), 0, 5) == {"status": "VALID", "reasons": []}
    assert point_status(_metrics(), 1, 5)["status"] == "INVALID"
    assert point_status(None, 0, 5)["status"] == "INVALID"
    assert point_status(_metrics(lp=float("nan")), 0, 5)["status"] == "INVALID"
    assert point_status(_metrics(dc=float("inf")), 0, 5)["status"] == "INVALID"


def test_verdict_pass_two_of_three():
    v = verdict12(_three(_final(_metrics()), _final(_metrics()), _final(_metrics(dp=-0.1))))
    assert v["verdict"] == "PASS" and v["n_beating"] == 2


def _persist_fail(r2h, r2p):
    return _final(_metrics(dp=r2h - r2p, lp=r2h - r2p - 0.01, r2h=r2h, r2p=r2p))


def test_primary_fail_expected_by_construction_uses_measured_persistence():
    v = verdict12(_three(_persist_fail(-0.187, 0.9789), _persist_fail(0.5, 0.9612),
                         _persist_fail(0.2, 0.97)))
    assert v["verdict"] == "FAIL" and v["label"].startswith("primary")
    assert v["message"].startswith("FAIL expected by construction")
    assert "2000: persistence R\u00b2 0.979 vs head R\u00b2 -0.187" in v["message"]
    assert "2001: persistence R\u00b2 0.961 vs head R\u00b2 0.500" in v["message"]
    assert "0.98" not in v["message"] and "starves" not in v["message"]


@pytest.mark.parametrize("r2h", [0.88, 0.95])
def test_primary_fail_is_plain_when_persistence_margin_below_point_one(r2h):
    v = verdict12(_three(_persist_fail(-0.187, 0.9789), _persist_fail(r2h, 0.97),
                         _persist_fail(0.2, 0.97)))
    assert v["verdict"] == "FAIL"
    assert v["message"].startswith("FAIL: ") and "by construction" not in v["message"]
    assert f"2001: persistence R\u00b2 0.970 vs head R\u00b2 {r2h:.3f}" in v["message"]


def test_primary_fail_margin_boundary_is_inclusive():
    v = verdict12(_three(*[_persist_fail(0.5, 0.6)] * 3))
    assert v["message"].startswith("FAIL expected by construction")


def test_primary_fail_with_no_valid_final_point_is_plain():
    v = verdict12(_three(*[_final(None)] * 3))
    assert v["verdict"] == "FAIL" and v["message"].startswith("FAIL: ")
    assert "2000: no valid point 290" in v["message"]


def test_secondary_ignores_persistence():
    final = _three(*[_final(_metrics(dp=-1.0, lp=-1.0))] * 3)
    assert verdict12(final)["verdict"] == "FAIL"
    v = verdict12_secondary(final)
    assert v["verdict"] == "PASS" and v["n_beating"] == 3
    assert v["label"] == SECONDARY_LABEL
    assert SECONDARY_LABEL == ("secondary (added before trained data; persistence R\u00b2\u22480.98 "
                               "makes primary uninformative)")


def test_secondary_fail_message():
    v = verdict12_secondary(_three(_final(_metrics()), _final(_metrics(dc=-0.1)),
                                   _final(_metrics(lc=0.0))))
    assert v["verdict"] == "FAIL" and v["message"] == "offset 1000 starves the head"


def test_secondary_invalid_and_nonfinite():
    v = verdict12_secondary(_three(_final(_metrics()), _final(_metrics(lc=float("nan"))),
                                   _final(_metrics(), n_crashed=1)))
    assert v["verdict"] == "FAIL" and v["flagged"] == ["2001", "2002"]


@pytest.mark.parametrize("bad", [
    _metrics(dc=0.0), _metrics(lc=0.0), _metrics(dp=0.0), _metrics(lp=0.0),
    _metrics(dc=0.0, lc=0.0),
])
def test_verdict_boundaries_are_strict(bad):
    v = verdict12(_three(_final(_metrics()), _final(bad), _final(bad)))
    assert v["verdict"] == "FAIL"
    assert v["seeds"]["2001"]["beats"] is False


def test_tiny_positive_margin_beats():
    v = verdict12(_three(*[_final(_metrics(1e-9, 1e-12, 1e-9, 1e-12))] * 3))
    assert v["verdict"] == "PASS"


@pytest.mark.parametrize("final", [
    _final(_metrics(), n_crashed=1), _final(_metrics(lc=float("nan"))),
    _final(_metrics(dp=float("-inf"))), _final(None),
])
def test_invalid_final_point_counts_not_beating_and_is_flagged(final):
    v = verdict12(_three(_final(_metrics()), _final(_metrics()), final))
    assert v["verdict"] == "PASS"
    assert v["flagged"] == ["2002"]
    assert v["seeds"]["2002"]["status"] == "INVALID" and v["seeds"]["2002"]["beats"] is False
    v = verdict12(_three(_final(_metrics()), final, final))
    assert v["verdict"] == "FAIL" and v["flagged"] == ["2001", "2002"]


@pytest.mark.parametrize("seeds", [(2000, 2001), (2000, 2001, 2005), (1, 2, 3)])
@pytest.mark.parametrize("fn", [verdict12, verdict12_secondary])
def test_verdict_requires_the_pre_registered_seeds(fn, seeds):
    with pytest.raises(ValueError, match="seeds"):
        fn({s: _final(_metrics()) for s in seeds})


@pytest.mark.parametrize("fn", [verdict12, verdict12_secondary])
def test_design_off_never_emits_pass_or_fail(fn):
    v = fn({7: _final(_metrics())}, design=False)
    assert v["verdict"] == "NOT PRE-REGISTERED"
    assert v["seeds"]["7"]["beats"] is True


def test_head_updates_parsed_per_episode():
    log = ("x GSP offset=1000 head_updates_per_episode=4 attempts=4\n"
           "y GSP offset=1000 head_updates_per_episode=5 attempts=5\n")
    assert head_updates(log, 1000) == [{"updates": 4, "attempts": 4},
                                       {"updates": 5, "attempts": 5}]
    with pytest.raises(RuntimeError, match="offset"):
        head_updates(log, 10)
    with pytest.raises(RuntimeError, match="head_updates"):
        head_updates("nothing", 1000)


def test_learn_steps_regex_matches_only_main_agent_line():
    log = ("diag gsp steps: 999\n"
           "Agent 0 reward -9484.3 epsilon:0.78 steps: 4483\n"
           "Agent 3 reward nan epsilon:1.00 steps: 12\n"
           "head steps: 5\n")
    assert LEARN_STEPS.findall(log) == ["4483", "12"]


def test_eval_points_and_seeds():
    assert EVAL_POINTS == (50, 100, 150, 200, 250, 290)
    assert SEEDS == (2000, 2001, 2002)
    seeds = {eval_seed(s, k) for s in SEEDS for k in range(5)}
    assert len(seeds) == 15
    assert eval_seed(2000, 0) == 2000100
    task11 = {s * 1000 + k for s in SEEDS for k in range(50)}
    assert not seeds & task11


BASE = {"EPISODE_TIME": T, "GSP": True, "NEIGHBORS": True}
HEAD_FILE = "actor_0_DDPG_intention"


def _checkpoint(tmp_path, seed, model_num, scale=1.0):
    run = tmp_path / f"train_{seed}" / "cert_run"
    models = run / "Models"
    models.mkdir(parents=True)
    (run / "agent_config.yml").write_text(yaml.safe_dump({"SEED": seed, "TEST": False}))
    for name in ("DDQN", HEAD_FILE, "target_actor_0_DDPG_intention"):
        torch.save({"w": torch.full((2,), scale + len(name))}, models / f"Episode_{model_num}_{name}")
    torch.save({"w": torch.zeros(1)}, models / f"Episode_{model_num + 10}_DDQN")
    return models


def _digests(models, model_num):
    from src.instrument_trace import checkpoint_digest
    prefix = f"Episode_{model_num}_"
    files = sorted(models.glob(prefix + "*"))
    full = checkpoint_digest({p.name[len(prefix):]: torch.load(p) for p in files})
    head = checkpoint_digest({"actor": torch.load(models / f"{prefix}{HEAD_FILE}")})
    return full, head


def _episode_h5(path, attrs, group="episode_0000"):
    import h5py
    with h5py.File(path, "a") as f:
        f.create_group(group).attrs.update(attrs)


def _fake_launch(digest_models, model_num, calls, log_text="", vote=False, success_of=None,
                 write_kw=None):
    full, head = _digests(digest_models, model_num)

    def fake(out, config, episodes, seed, test, mnum, model_dir, *rest):
        calls.append((config, seed))
        run_dir = out / f"run_{seed}"
        w = TraceWriter(str(run_dir / "trace"), T, vote=vote)
        th = _thetas(seed % 7)
        _write_episode(w, th, _exact(th), **({"act_of": _explore_once,
                                              "top_of": lambda s, i: 2 + (s % 2)}
                                             if vote else {}), **({} if write_kw is None
                                                                  else write_kw(th)))
        trace = dict(np.load(run_dir / "trace" / "trace_ep0.npz"))
        trace["weights_digest"] = np.array([full])
        trace["gsp_head_digest"] = np.array([head] * 3)
        _episode_h5(run_dir / "x.h5",
                    {"success": True if success_of is None else success_of(seed)})
        return RunResult(trace, run_dir / "x.h5", log_text, model_dir, run_dir)
    return fake


def test_eval_records_provenance(tmp_path, monkeypatch):
    models = _checkpoint(tmp_path, 2000, 50)
    calls = []
    monkeypatch.setattr(head_skill, "launch", _fake_launch(models, 50, calls))
    out = evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=2, episode_time=None)
    assert [c[1] for c in calls] == [2000100, 2000101]
    assert all(c[0]["GSP_LEARNING_FREQUENCY"] == 1000 and c[0]["INSTRUMENT_TRACE"]
               for c in calls)
    full, head = _digests(models, 50)
    assert out["train_seed"] == 2000 and out["eval_seeds"] == [2000100, 2000101]
    assert out["checkpoint_digest"] == full and out["checkpoint_head_digest"] == head
    assert out["n_crashed"] == 0 and len(out["trace_dirs"]) == 2


def test_eval_rejects_checkpoint_of_another_seed(tmp_path, monkeypatch):
    models = _checkpoint(tmp_path, 2000, 50)
    monkeypatch.setattr(head_skill, "launch", _fake_launch(models, 50, []))
    with pytest.raises(ValueError, match="train seed 2000 != --seed 2001"):
        evaluate(tmp_path / "e", BASE, seed=2001, model_dir=models, model_num=50,
                 n_episodes=1, episode_time=None)


@pytest.mark.parametrize("which", ["weights", "head"])
def test_eval_rejects_trace_digest_mismatch(tmp_path, monkeypatch, which):
    models = _checkpoint(tmp_path, 2000, 50)
    other = _checkpoint(tmp_path / "o", 2000, 50, scale=5.0)
    fake = _fake_launch(other if which == "weights" else models, 50, [])

    def mixed(*args):
        run = fake(*args)
        if which == "head":
            run.trace["gsp_head_digest"] = np.array(["0" * 64] * 3)
        return run
    monkeypatch.setattr(head_skill, "launch", mixed)
    with pytest.raises(ValueError, match="digest"):
        evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                 n_episodes=1, episode_time=None)


def test_eval_missing_checkpoint_fails_loud(tmp_path):
    models = _checkpoint(tmp_path, 2000, 50)
    with pytest.raises(ValueError, match="Episode_70"):
        evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=70,
                 n_episodes=1, episode_time=None)


@pytest.mark.parametrize("exc", [
    subprocess.CalledProcessError(1, ["generate_argos.py"]),
    subprocess.TimeoutExpired(["argos3"], 10),
    RuntimeError("Main.py exited 1"),
    OSError("no such file"),
])
def test_eval_launch_failures_count_as_crash(tmp_path, monkeypatch, capsys, exc):
    models = _checkpoint(tmp_path, 2000, 50)

    def fake_launch(*args, **kwargs):
        raise exc

    monkeypatch.setattr(head_skill, "launch", fake_launch)
    out = evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=3, episode_time=None)
    assert out["n_crashed"] == 3 and out["trace_dirs"] == [] and out["eval_seeds"] == []
    assert [e["seed"] for e in out["errors"]] == [2000100, 2000101, 2000102]
    assert "EVAL CRASHED" in capsys.readouterr().err


def test_non_gsp_n_config_fails_loud(tmp_path):
    with pytest.raises(ValueError, match="GSP-N"):
        evaluate(tmp_path, {**BASE, "NEIGHBORS": False}, seed=2000,
                 model_dir=tmp_path, model_num=50, n_episodes=1, episode_time=None)


def _design(tmp_path, seeds=SEEDS, points=EVAL_POINTS, n_episodes=5, crashed=None,
            train_episodes=300, train_offset=1000, episode_time=4500,
            train_episode_time=4500, eval_offset=None):
    crashed = {} if crashed is None else crashed
    rng = np.random.default_rng(0)
    evals, trains = [], []
    for seed in seeds:
        tdir = tmp_path / f"train_{seed}"
        tdir.mkdir()
        (tdir / "train.json").write_text(json.dumps({
            "seed": seed, "offset": train_offset, "episodes": train_episodes,
            "run_dir": "cert_run", "episode_time": train_episode_time, "actor_learn_steps": 10,
            "head_updates_total": 1200, "head_updates_per_episode_mean": 4.0}))
        trains.append(tdir)
        for p in points:
            d = tmp_path / f"eval_{seed}_{p}"
            n_crash = crashed.get((seed, p), 0)
            traces = []
            for k in range(n_episodes - n_crash):
                th = _thetas(1000 * seed + 10 * p + k)
                noisy = {(s, i): _label(th[s - 1], th[s]) + rng.normal(scale=0.01)
                         for s in range(2, T + 1) for i in range(R)}
                _write_episode(TraceWriter(str(d / f"t{k}"), T), th,
                               lambda s, i, n=noisy: n[(s, i)])
                traces.append(f"t{k}")
            (d / "eval.json").write_text(json.dumps({
                "arm": "GSP-N", "seed": seed, "model_num": p, "episode_time": episode_time,
                "config": "c.yml", "n_episodes": n_episodes, "n_crashed": n_crash,
                "trace_dirs": traces, "train_seed": seed,
                "model_dir": str(tdir / "cert_run" / "Models"),
                **({} if eval_offset is None else {"offset": eval_offset})}))
            evals.append(d)
    return evals, trains


def test_report_design_mode_primary_and_secondary(tmp_path):
    evals, trains = _design(tmp_path, crashed={(2002, 290): 1})
    r = report(evals, trains, n_boot=200)
    assert r["design"] == "PRE-REGISTERED"
    assert r["primary"]["label"].startswith("primary")
    assert r["secondary"]["label"] == SECONDARY_LABEL
    assert r["primary"]["verdict"] == "PASS" and r["secondary"]["verdict"] == "PASS"
    assert r["primary"]["flagged"] == ["2002"]
    assert [p["model_num"] for p in r["curves"]["2000"]] == list(EVAL_POINTS)
    assert r["head_updates"]["2001"]["total"] == 1200


@pytest.mark.parametrize("kwargs,match", [
    ({"n_episodes": 4}, "5 episodes"),
    ({"points": EVAL_POINTS[:-1]}, "points"),
    ({"points": EVAL_POINTS + (280,)}, "points"),
    ({"seeds": (2000, 2001)}, "seeds"),
    ({"seeds": (2000, 2001, 2005)}, "seeds"),
    ({"train_episodes": 3}, "300 episodes"),
    ({"train_offset": 10}, "offset"),
    ({"train_episode_time": 300}, "EPISODE_TIME"),
    ({"episode_time": 300, "train_episode_time": 300}, "EPISODE_TIME"),
])
def test_report_enforces_pre_registered_design(tmp_path, kwargs, match):
    evals, trains = _design(tmp_path, **kwargs)
    with pytest.raises(ValueError, match=match):
        report(evals, trains, n_boot=50)


def test_report_design_requires_train_runs(tmp_path):
    evals, trains = _design(tmp_path)
    with pytest.raises(ValueError, match="train"):
        report(evals, [], n_boot=50)
    with pytest.raises(ValueError, match="train"):
        report(evals, trains[:2], n_boot=50)


def test_report_rejects_eval_from_another_train_run(tmp_path):
    evals, trains = _design(tmp_path)
    summary = json.loads((evals[0] / "eval.json").read_text())
    summary["model_dir"] = str(trains[1] / "cert_run" / "Models")
    (evals[0] / "eval.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="model_dir"):
        report(evals, trains, n_boot=50)


def test_report_rejects_trace_count_mismatch(tmp_path):
    evals, trains = _design(tmp_path)
    summary = json.loads((evals[0] / "eval.json").read_text())
    summary["trace_dirs"] = summary["trace_dirs"][:-1]
    (evals[0] / "eval.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="trace"):
        report(evals, trains, n_boot=50)


def test_report_design_off_is_stamped_and_has_no_verdict(tmp_path):
    evals, _ = _design(tmp_path, seeds=(2000,), points=(0,), n_episodes=2)
    r = report(evals, [], n_boot=50, design=False)
    assert r["design"] == "NOT PRE-REGISTERED"
    assert r["primary"]["verdict"] == r["secondary"]["verdict"] == "NOT PRE-REGISTERED"
    assert r["curves"]["2000"][0]["status"]["status"] == "VALID"


def test_report_rejects_duplicate_point(tmp_path):
    evals, trains = _design(tmp_path, seeds=(2000,), points=(290,), n_episodes=2)
    dup = tmp_path / "dup"
    dup.mkdir()
    (dup / "eval.json").write_text((evals[0] / "eval.json").read_text())
    with pytest.raises(ValueError, match="duplicate"):
        report([evals[0], dup], [], n_boot=10, design=False)


def test_cli_design_check_flag(tmp_path):
    evals, trains = _design(tmp_path, seeds=(2000,), points=(0,), n_episodes=2)
    out = tmp_path / "r.json"
    with pytest.raises(ValueError, match="seeds"):
        main(["report", "--eval", *map(str, evals), "--train", *map(str, trains),
              "--n-boot", "1000", "--out", str(out)])
    with pytest.raises(SystemExit):
        main(["report", "--eval", *map(str, evals), "--n-boot", "1000", "--out", str(out)])
    main(["report", "--eval", *map(str, evals), "--n-boot", "1000", "--design-check", "off",
          "--out", str(out)])
    assert json.loads(out.read_text())["design"] == "NOT PRE-REGISTERED"


def test_primary_fail_with_any_invalid_seed_is_plain_with_numbers():
    v = verdict12(_three(_persist_fail(-0.187, 0.9789), _persist_fail(0.5, 0.9612),
                         _final(_metrics(), n_crashed=2)))
    assert v["verdict"] == "FAIL"
    assert v["message"].startswith("FAIL: ") and "by construction" not in v["message"]
    assert "2000: persistence R² 0.979 vs head R² -0.187" in v["message"]
    assert "2001: persistence R² 0.961 vs head R² 0.500" in v["message"]
    assert "2002: no valid point 290" in v["message"]


def test_point_status_treats_null_as_non_finite():
    m = _metrics()
    m["head_minus_persist"]["ci_low"] = None
    assert point_status(m, 0, 5)["status"] == "INVALID"


def test_dump_strict_json_is_strict_with_null_for_non_finite(tmp_path):
    from scripts.cert.probe_dataset import dump_strict_json
    path = tmp_path / "o.json"
    dump_strict_json({"a": float("nan"), "b": [float("inf"), 1.0], "c": np.float64("-inf"),
                      "d": {"e": np.float32(2.0)}}, path)
    text = path.read_text()
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text) == {"a": None, "b": [None, 1.0], "c": None, "d": {"e": 2.0}}


GOLDEN = Path(__file__).parent / "golden_head_skill_report.json"
NEW_METRIC_FIELDS = ("label_std", "pred_std", "pred_label_corr")


def _normalized_report_text(tmp_path, **kwargs):
    from scripts.cert.probe_dataset import dump_strict_json
    evals, trains = _design(tmp_path, crashed={(2002, 290): 1})
    r = report(evals, trains, n_boot=200, **kwargs)
    for points in r["curves"].values():
        for p in points:
            for f in NEW_METRIC_FIELDS:
                if p["metrics"] is not None:
                    p["metrics"].pop(f, None)
    out = tmp_path / "r.json"
    dump_strict_json(r, out)
    return out.read_text().replace(str(tmp_path), "<TMP>")


def test_default_report_json_is_byte_identical_to_master(tmp_path):
    assert _normalized_report_text(tmp_path) == GOLDEN.read_text()
    assert head_skill.OFFSET == 1000


def test_report_offset_override_flows_to_json_and_fail_message(tmp_path):
    evals, trains = _design(tmp_path, train_offset=500, eval_offset=500)
    r = report(evals, trains, n_boot=50, offset=500)
    assert r["offset"] == 500
    assert r["secondary"]["verdict"] in ("PASS", "FAIL")
    assert head_skill.fail_message(500) == "offset 500 starves the head"
    assert head_skill.fail_message(1000) == "offset 1000 starves the head"
    final = _three(_final(_metrics()), _final(_metrics(dc=-0.1)), _final(_metrics(dc=-0.1)))
    assert verdict12_secondary(final, offset=500)["message"] == "offset 500 starves the head"


def test_report_rejects_train_offset_other_than_report_offset(tmp_path):
    evals, trains = _design(tmp_path, train_offset=500)
    with pytest.raises(ValueError, match="offset 500 != 1000"):
        report(evals, trains, n_boot=50)
    (tmp_path / "b").mkdir()
    evals, trains = _design(tmp_path / "b", eval_offset=500)
    with pytest.raises(ValueError, match="train seed 2000: offset 1000 != 500"):
        report(evals, trains, n_boot=50, offset=500)


def test_report_rejects_eval_offset_mismatch(tmp_path):
    evals, trains = _design(tmp_path, eval_offset=500)
    with pytest.raises(ValueError, match="eval offset 500 != 1000"):
        report(evals, trains, n_boot=50)
    with pytest.raises(ValueError, match="eval offset 500 != 1000"):
        report(evals, [], n_boot=50, design=False)


def test_report_missing_eval_offset_means_1000_only_for_report_offset_1000(tmp_path):
    evals, trains = _design(tmp_path, train_offset=500)
    with pytest.raises(ValueError, match="no offset"):
        report(evals, trains, n_boot=50, offset=500)
    with pytest.raises(ValueError, match="no offset"):
        report(evals, [], n_boot=50, design=False, offset=500)


def test_eval_uses_and_records_offset(tmp_path, monkeypatch):
    models = _checkpoint(tmp_path, 2000, 50)
    calls = []
    monkeypatch.setattr(head_skill, "launch", _fake_launch(models, 50, calls))
    out = evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=1, episode_time=None, offset=250)
    assert calls[0][0]["GSP_LEARNING_FREQUENCY"] == 250 and out["offset"] == 250
    out = evaluate(tmp_path / "e2", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=1, episode_time=None)
    assert calls[1][0]["GSP_LEARNING_FREQUENCY"] == 1000 and out["offset"] == 1000


def test_train_uses_and_records_offset(tmp_path, monkeypatch):
    seen = {}

    def fake_launch(out, config, episodes, seed, *rest):
        seen["config"] = config
        log = "GSP ENGAGED arm=GSP-N\n" + "".join(
            f"GSP offset=250 head_updates_per_episode=3 attempts=4\nAgent 0 reward 1.0 "
            f"epsilon:0.5 steps: {i}\n" for i in range(2))
        return RunResult(None, None, log, None, tmp_path / "run")

    monkeypatch.setattr(head_skill, "launch", fake_launch)
    out = head_skill.train(tmp_path, BASE, seed=2000, episodes=2, episode_time=None, offset=250)
    assert seen["config"]["GSP_LEARNING_FREQUENCY"] == 250 and out["offset"] == 250


@pytest.mark.parametrize("cmd", ["train", "eval", "report"])
@pytest.mark.parametrize("bad", ["0", "-5", "x"])
def test_cli_rejects_offset_below_one(cmd, bad):
    with pytest.raises(SystemExit):
        main([cmd, "--offset", bad])


def test_cli_offset_default_and_override(tmp_path, monkeypatch):
    cfg = tmp_path / "c.yml"
    cfg.write_text("EPISODE_TIME: 12\n")
    got = []
    monkeypatch.setattr(head_skill, "train", lambda *a, **k: got.append((a, k)) or {})
    base = ["train", "--config", str(cfg), "--seed", "1", "--episodes", "1",
            "--out", str(tmp_path / "o")]
    main(base)
    main(base + ["--offset", "7"])
    assert got[0][1]["offset"] == 1000 and got[1][1]["offset"] == 7
    seen = []
    monkeypatch.setattr(head_skill, "report", lambda *a, **k: seen.append(k) or {})
    main(["report", "--eval", "x", "--n-boot", "1000", "--design-check", "off", "--offset", "9",
          "--out", str(tmp_path / "r.json")])
    assert seen[0]["offset"] == 9


def test_report_help_runs():
    import sys
    r = subprocess.run([sys.executable, "-m", "scripts.cert.head_skill", "report", "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "--offset" in r.stdout


def _metrics_of(pred, y, groups):
    n = len(y)
    data = {"pred": np.asarray(pred, float), "y": np.asarray(y, float),
            "persist": np.asarray(y, float)[::-1].copy(), "groups": np.asarray(groups),
            "y_steps": np.asarray(y, float), "robot_spread": np.zeros(n),
            "episode_len": np.array([n, n]), "episode_time": n}
    return head_skill_metrics(data, 10)


def test_metrics_report_label_pred_std_and_correlation():
    y = [0.1, 0.4, -0.2, 0.3, 0.0, 0.5, -0.1, 0.2]
    pred = [0.2 * v + 0.05 for v in y]
    m = _metrics_of(pred, y, [0, 0, 0, 0, 1, 1, 1, 1])
    assert m["label_std"] == pytest.approx(np.std(y))
    assert m["pred_std"] == pytest.approx(np.std(pred))
    assert m["pred_label_corr"] == pytest.approx(1.0)
    m = _metrics_of(pred[::-1], y, [0, 0, 0, 0, 1, 1, 1, 1])
    assert m["pred_label_corr"] == pytest.approx(np.corrcoef(pred[::-1], y)[0, 1])


@pytest.mark.parametrize("const", ["pred", "y"])
def test_metrics_corr_is_none_when_a_std_is_zero(const):
    y = [0.1, 0.4, -0.2, 0.3, 0.0, 0.5, -0.1, 0.2]
    pred = list(y)
    if const == "pred":
        pred = [0.3] * 8
    else:
        y = [0.3] * 8
    m = _metrics_of(pred, y, [0, 0, 0, 0, 1, 1, 1, 1])
    assert m["pred_label_corr"] is None
    assert m["pred_std"] == 0.0 if const == "pred" else m["label_std"] == 0.0
    assert math.isfinite(m["pred_std"]) and math.isfinite(m["label_std"])


def test_report_train_offset_checked_with_design_check_off(tmp_path):
    evals, trains = _design(tmp_path, seeds=(2000,), points=(0,), n_episodes=2,
                            train_offset=500)
    with pytest.raises(ValueError, match="train seed 2000: offset 500 != 1000"):
        report(evals, trains, n_boot=50, design=False)


def test_cli_eval_passes_offset(tmp_path, monkeypatch):
    cfg = tmp_path / "c.yml"
    cfg.write_text("EPISODE_TIME: 12\n")
    got = []
    monkeypatch.setattr(head_skill, "evaluate", lambda *a, **k: got.append(k) or {})
    base = ["eval", "--config", str(cfg), "--seed", "1", "--episodes", "1", "--model-dir", "m",
            "--model-num", "50", "--out", str(tmp_path / "o")]
    main(base)
    main(base + ["--offset", "100"])
    assert got[0]["offset"] == 1000 and got[1]["offset"] == 100


def _alternating(scale):
    return lambda s, i: scale * (-1) ** (s + i)


def _explore_once(s, i):
    return (3, 4) if (s, i) == (5, 2) else (4, 4)


def _write_act_as_train(writer, theta, noise_of=_alternating(0.1), used_shift=0.0,
                        act_of=_explore_once):
    _write_episode(writer, theta, _exact(theta), noise_of=noise_of, act_of=act_of,
                   used_of=lambda s, i: _exact(theta)(s, i) + noise_of(s, i) + used_shift)


def test_act_as_train_trace_scores_the_clean_prediction(tmp_path):
    th = _thetas(0)
    for k in range(2):
        _write_act_as_train(TraceWriter(str(tmp_path / f"t{k}"), T), th)
    dirs = [tmp_path / "t0", tmp_path / "t1"]
    d = head_dataset(dirs, T, act_as_train=True)
    assert np.array_equal(d["pred"], d["y"])
    with pytest.raises(ValueError, match="nonzero prediction noise"):
        head_dataset(dirs, T)


@pytest.mark.parametrize("kwargs,match", [
    ({"noise_of": lambda s, i: 0.0}, "no prediction noise"),
    ({"used_shift": 0.01}, "clean head output \\+ noise"),
    ({"act_of": lambda s, i: (4, 4)}, "actor never explored"),
    ({"noise_of": _alternating(0.2)}, "noise std"),
    ({"noise_of": _alternating(0.05)}, "noise std"),
])
def test_act_as_train_trace_fails_loud(tmp_path, kwargs, match):
    _write_act_as_train(TraceWriter(str(tmp_path / "t"), T), _thetas(0), **kwargs)
    with pytest.raises(ValueError, match=match):
        head_dataset([tmp_path / "t"], T, act_as_train=True)


ENGAGED = ("TEST_ACT_AS_TRAIN ENGAGED actor=DDQN epsilon=0.01 (EPS_MIN floor) "
           "gsp_noise_std=0.1 gsp_clamp=1.0\n")


def _train_h5(models, model_num, eps):
    import h5py
    run = models.parent
    with h5py.File(run / f"{run.name}.h5", "w") as f:
        f.create_group(f"episode_{model_num:04d}").create_dataset(
            "epsilon", data=np.array([0.5, eps], dtype=np.float32))


def test_eval_act_as_train_sets_key_and_records_it(tmp_path, monkeypatch):
    models = _checkpoint(tmp_path, 2000, 50)
    _train_h5(models, 50, 0.01)
    calls = []
    monkeypatch.setattr(head_skill, "launch", _fake_launch(models, 50, calls, ENGAGED))
    out = evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=1, episode_time=None, act_as_train=True)
    assert calls[0][0]["TEST_ACT_AS_TRAIN"] is True and out["act_as_train"] is True
    out = evaluate(tmp_path / "e2", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=1, episode_time=None)
    assert "TEST_ACT_AS_TRAIN" not in calls[1][0] and "act_as_train" not in out


def test_eval_first_episode_index_offsets_seeds(tmp_path, monkeypatch):
    models = _checkpoint(tmp_path, 2000, 50)
    calls = []
    monkeypatch.setattr(head_skill, "launch", _fake_launch(models, 50, calls))
    out = evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=2, episode_time=None, first_episode_index=5)
    assert [c[1] for c in calls] == [eval_seed(2000, 5), eval_seed(2000, 6)]
    assert out["eval_seeds"] == [2000105, 2000106] and out["n_episodes"] == 2
    assert out["first_episode_index"] == 5
    out = evaluate(tmp_path / "e2", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=1, episode_time=None)
    assert "first_episode_index" not in out


@pytest.mark.parametrize("log_text,match", [
    ("", "no 'TEST_ACT_AS_TRAIN ENGAGED"),
    (ENGAGED.replace("epsilon=0.01", "epsilon=0.02"), "epsilon 0.02 != 0.01"),
    (ENGAGED.replace("epsilon=0.01", "epsilon=1.0"), "epsilon 1.0 != 0.01"),
])
def test_eval_act_as_train_requires_engaged_epsilon(tmp_path, monkeypatch, log_text, match):
    models = _checkpoint(tmp_path, 2000, 50)
    _train_h5(models, 50, 0.01)
    monkeypatch.setattr(head_skill, "launch", _fake_launch(models, 50, [], log_text))
    with pytest.raises(RuntimeError, match=match):
        evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                 n_episodes=3, episode_time=None, act_as_train=True)


def test_eval_act_as_train_missing_or_unfloored_h5_aborts_before_launch(tmp_path, monkeypatch):
    models = _checkpoint(tmp_path, 2000, 50)
    calls = []
    monkeypatch.setattr(head_skill, "launch", _fake_launch(models, 50, calls, ENGAGED))
    with pytest.raises(FileNotFoundError, match="training h5"):
        evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                 n_episodes=3, episode_time=None, act_as_train=True)
    _train_h5(models, 50, 0.2)
    with pytest.raises(ValueError, match="not the floor"):
        evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                 n_episodes=3, episode_time=None, act_as_train=True)
    assert calls == []


def test_eval_act_as_train_engagement_failure_in_main_aborts_once(tmp_path, monkeypatch):
    models = _checkpoint(tmp_path, 2000, 50)
    _train_h5(models, 50, 0.01)
    calls = []

    def failing(*args):
        calls.append(args)
        raise RuntimeError("Main.py exited 1:\nValueError: TEST_ACT_AS_TRAIN does not support X")
    monkeypatch.setattr(head_skill, "launch", failing)
    with pytest.raises(RuntimeError, match="does not support X"):
        evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                 n_episodes=3, episode_time=None, act_as_train=True)
    assert len(calls) == 1


def test_report_rejects_shared_eval_seeds_for_one_point(tmp_path):
    evals, _ = _design(tmp_path, seeds=(2000,), points=(0,), n_episodes=2)
    extra = tmp_path / "eval_extra"
    extra.mkdir()
    s = json.loads((evals[0] / "eval.json").read_text())
    for t in s["trace_dirs"]:
        (extra / t).symlink_to(evals[0] / t)
    (extra / "eval.json").write_text(json.dumps({**s, "eval_seeds": [2000101, 2000102]}))
    s["eval_seeds"] = [2000100, 2000101]
    (evals[0] / "eval.json").write_text(json.dumps(s))
    with pytest.raises(ValueError):
        report(evals + [extra], [], n_boot=50, design=False)


def test_cli_eval_act_as_train_and_first_episode_index(tmp_path, monkeypatch):
    cfg = tmp_path / "c.yml"
    cfg.write_text("EPISODE_TIME: 12\n")
    got = []
    monkeypatch.setattr(head_skill, "evaluate", lambda *a, **k: got.append(k) or {})
    base = ["eval", "--config", str(cfg), "--seed", "1", "--episodes", "1", "--model-dir", "m",
            "--model-num", "50", "--out", str(tmp_path / "o")]
    main(base)
    main(base + ["--act-as-train", "--first-episode-index", "7"])
    assert got[0]["act_as_train"] is False and got[0]["first_episode_index"] == 0
    assert got[1]["act_as_train"] is True and got[1]["first_episode_index"] == 7


@pytest.mark.parametrize("bad", ["-1", "x"])
def test_cli_rejects_bad_first_episode_index(bad):
    with pytest.raises(SystemExit):
        main(["eval", "--first-episode-index", bad])


def _mark_act_as_train(evals, which):
    for d in which:
        s = json.loads((evals[d] / "eval.json").read_text())
        s["act_as_train"] = True
        (evals[d] / "eval.json").write_text(json.dumps(s))


def test_report_rejects_mixed_act_as_train(tmp_path):
    evals, trains = _design(tmp_path)
    _mark_act_as_train(evals, [0])
    with pytest.raises(ValueError, match="mix act_as_train"):
        report(evals, trains, n_boot=50)


def test_report_records_act_as_train(tmp_path):
    evals, _ = _design(tmp_path, seeds=(2000,), points=(0,), n_episodes=2)
    assert "act_as_train" not in report(evals, [], n_boot=50, design=False)
    _mark_act_as_train(evals, [0])
    with pytest.raises(ValueError, match="no prediction noise"):
        report(evals, [], n_boot=50, design=False)
    for k in range(2):
        _write_act_as_train(TraceWriter(str(evals[0] / f"t{k}"), T), _thetas(k))
    r = report(evals, [], n_boot=50, design=False)
    assert r["act_as_train"] is True
    assert r["curves"]["2000"][0]["metrics"]["r2_head"] == pytest.approx(1.0)


def test_eval_records_episode_success_from_the_run_h5(tmp_path, monkeypatch):
    models = _checkpoint(tmp_path, 2000, 50)
    monkeypatch.setattr(head_skill, "launch", _fake_launch(
        models, 50, [], success_of=lambda seed: seed == 2000101))
    out = evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=3, episode_time=None)
    assert out["episode_success"] == [False, True, False]
    assert out["eval_seeds"] == [2000100, 2000101, 2000102]


def test_episode_success_reads_the_h5_success_attr(tmp_path):
    for i, (attrs, expected) in enumerate([
            ({"success": True}, True), ({"success": False}, False),
            ({"success": np.bool_(True)}, True),
            ({"success": True, "contact_terminated": True}, False),
            ({"success": True, "contact_terminated": False}, True)]):
        _episode_h5(tmp_path / f"{i}.h5", attrs)
        assert head_skill.episode_success(tmp_path / f"{i}.h5") is expected


def test_episode_success_fails_loud(tmp_path):
    _episode_h5(tmp_path / "a.h5", {"timesteps": 3})
    with pytest.raises(ValueError, match="no 'success'"):
        head_skill.episode_success(tmp_path / "a.h5")
    _episode_h5(tmp_path / "b.h5", {"success": True})
    _episode_h5(tmp_path / "b.h5", {"success": True}, group="episode_0001")
    with pytest.raises(ValueError, match="exactly one episode"):
        head_skill.episode_success(tmp_path / "b.h5")
    with pytest.raises(FileNotFoundError):
        head_skill.episode_success(tmp_path / "none.h5")


VOTE_NUMS = [30, 40, 50]


def _vote_models(tmp_path):
    models = _checkpoint(tmp_path, 2000, 50)
    for k in (30, 40):
        torch.save({"w": torch.full((2,), float(k))}, models / f"Episode_{k}_DDQN")
    return models


def _vote_digests(models, nums=VOTE_NUMS):
    from src.instrument_trace import checkpoint_digest
    return {k: checkpoint_digest({"DDQN": torch.load(models / f"Episode_{k}_DDQN")})
            for k in nums}


def _vote_log(models, nums=VOTE_NUMS, head=50, digests=None):
    from src.vote_checkpoints import engaged_line
    return "x INFO " + engaged_line(nums, head, _vote_digests(models, nums)
                                    if digests is None else digests) + "\n"


def _vote_eval(tmp_path, models, log_text, n_episodes=2, vote=True, **kwargs):
    return evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                    n_episodes=n_episodes, episode_time=None,
                    vote_model_nums=VOTE_NUMS if vote else None, **kwargs)


def test_eval_vote_sets_key_checks_engaged_and_records(tmp_path, monkeypatch):
    models = _vote_models(tmp_path)
    calls = []
    monkeypatch.setattr(head_skill, "launch",
                        _fake_launch(models, 50, calls, _vote_log(models), vote=True))
    out = _vote_eval(tmp_path, models, None)
    assert calls[0][0]["TEST_VOTE_MODEL_NUMS"] == VOTE_NUMS
    assert out["vote_model_nums"] == VOTE_NUMS
    assert out["vote_digests"] == {str(k): d for k, d in _vote_digests(models).items()}
    assert out["vote_disagree_frac"] == pytest.approx(2 / (2 * T * R))
    tops = [2 + (s % 2) for s in range(1, T + 1) for _ in range(R)]
    assert out["vote_top_count_mean"] == pytest.approx(np.mean(tops))
    out = evaluate(tmp_path / "e2", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=1, episode_time=None)
    assert "TEST_VOTE_MODEL_NUMS" not in calls[-1][0]
    assert not {k for k in out if k.startswith("vote_")}


def test_eval_vote_all_crashed_records_null_stats(tmp_path, monkeypatch):
    models = _vote_models(tmp_path)

    def crash(*args):
        raise RuntimeError("Main.py exited 1: ARGoS")
    monkeypatch.setattr(head_skill, "launch", crash)
    out = _vote_eval(tmp_path, models, None)
    assert out["n_crashed"] == 2
    assert out["vote_disagree_frac"] is None and out["vote_top_count_mean"] is None


@pytest.mark.parametrize("log_kwargs,match", [
    (None, "no 'TEST_VOTE_MODEL_NUMS ENGAGED"),
    ({"nums": [40, 50]}, "nums \\[40, 50\\]"),
    ({"head": 40}, "head 40"),
    ({"digests": {30: "a", 40: "b", 50: "c"}}, "digests"),
])
def test_eval_vote_requires_matching_engaged_line(tmp_path, monkeypatch, log_kwargs, match):
    models = _vote_models(tmp_path)
    if log_kwargs is None:
        log = ""
    else:
        nums = log_kwargs.get("nums", VOTE_NUMS)
        log = _vote_log(models, nums, log_kwargs.get("head", 50), log_kwargs.get("digests"))
    monkeypatch.setattr(head_skill, "launch", _fake_launch(models, 50, [], log, vote=True))
    with pytest.raises(RuntimeError, match=match):
        _vote_eval(tmp_path, models, None)


def test_eval_vote_requires_vote_top_count_in_trace(tmp_path, monkeypatch):
    models = _vote_models(tmp_path)
    monkeypatch.setattr(head_skill, "launch", _fake_launch(models, 50, [], _vote_log(models)))
    with pytest.raises(RuntimeError, match="vote_top_count"):
        _vote_eval(tmp_path, models, None)


def test_eval_vote_prechecks_abort_before_launch(tmp_path, monkeypatch):
    models = _vote_models(tmp_path)
    calls = []
    monkeypatch.setattr(head_skill, "launch", _fake_launch(models, 50, calls, vote=True))
    with pytest.raises(ValueError, match="act_as_train"):
        _vote_eval(tmp_path, models, None, act_as_train=True)
    with pytest.raises(ValueError, match="max"):
        evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                 n_episodes=1, episode_time=None, vote_model_nums=[30, 40])
    (models / "Episode_30_DDQN").unlink()
    with pytest.raises(ValueError, match="Episode_30_DDQN"):
        _vote_eval(tmp_path, models, None)
    torch.save({"w": torch.full((2,), 40.0)}, models / "Episode_30_DDQN")
    with pytest.raises(ValueError, match="identical"):
        _vote_eval(tmp_path, models, None)
    assert calls == []


def test_eval_vote_engagement_failure_in_main_aborts_once(tmp_path, monkeypatch):
    models = _vote_models(tmp_path)
    calls = []

    def failing(*args):
        calls.append(args)
        raise RuntimeError("Main.py exited 1:\nFileNotFoundError: TEST_VOTE_MODEL_NUMS: x")
    monkeypatch.setattr(head_skill, "launch", failing)
    with pytest.raises(RuntimeError, match="TEST_VOTE_MODEL_NUMS: x"):
        _vote_eval(tmp_path, models, None, n_episodes=3)
    assert len(calls) == 1


def test_cli_eval_vote_model_nums(tmp_path, monkeypatch):
    cfg = tmp_path / "c.yml"
    cfg.write_text("EPISODE_TIME: 12\n")
    got = []
    monkeypatch.setattr(head_skill, "evaluate", lambda *a, **k: got.append(k) or {})
    base = ["eval", "--config", str(cfg), "--seed", "1", "--episodes", "1", "--model-dir", "m",
            "--model-num", "290", "--out", str(tmp_path / "o")]
    main(base)
    main(base + ["--vote-model-nums", "250,260,270,280,290"])
    assert got[0]["vote_model_nums"] is None
    assert got[1]["vote_model_nums"] == [250, 260, 270, 280, 290]


@pytest.mark.parametrize("bad", ["290", "250,250", "250,x", ""])
def test_cli_rejects_bad_vote_model_nums(bad):
    with pytest.raises(SystemExit):
        main(["eval", "--vote-model-nums", bad])


def _mark_vote(evals, which, nums=VOTE_NUMS):
    for d in which:
        s = json.loads((evals[d] / "eval.json").read_text())
        s["vote_model_nums"] = nums
        (evals[d] / "eval.json").write_text(json.dumps(s))


def test_report_rejects_mixed_vote_settings(tmp_path):
    evals, trains = _design(tmp_path)
    _mark_vote(evals, [0])
    with pytest.raises(ValueError, match="mix vote_model_nums"):
        report(evals, trains, n_boot=50)
    _mark_vote(evals, range(1, len(evals)), [40, 50])
    with pytest.raises(ValueError, match="mix vote_model_nums"):
        report(evals, trains, n_boot=50)


def test_report_records_vote_setting(tmp_path):
    evals, _ = _design(tmp_path, seeds=(2000,), points=(0,), n_episodes=2)
    assert "vote_model_nums" not in report(evals, [], n_boot=50, design=False)
    _mark_vote(evals, [0])
    assert report(evals, [], n_boot=50, design=False)["vote_model_nums"] == VOTE_NUMS


def _vote_failures(tmp_path):
    import traceback as tb
    from src.vote_checkpoints import check_vote_config, load_voters, vote_model_nums
    cfg = {"LEARNING_SCHEME": "DDQN", "MODEL_NUM": 50}
    calls = [
        lambda: vote_model_nums({"TEST_VOTE_MODEL_NUMS": [50]}),
        lambda: vote_model_nums({"TEST_VOTE_MODEL_NUMS": [50, 50]}),
        lambda: vote_model_nums({"TEST_VOTE_MODEL_NUMS": "40,50"}),
        lambda: check_vote_config([40, 50], cfg, False, False, False),
        lambda: check_vote_config([40, 50], {**cfg, "LEARNING_SCHEME": "TD3"}, True, False, False),
        lambda: check_vote_config([40, 50], cfg, True, True, False),
        lambda: check_vote_config([40, 50], cfg, True, False, True),
        lambda: check_vote_config([40, 50], {**cfg, "BATCHED_ACTOR_FORWARD": True}, True, False,
                                  False),
        lambda: check_vote_config([40, 60], cfg, True, False, False),
    ]
    from tests.test_vote_checkpoints import _agent, _config, _models
    agent = _agent()
    same = _models(tmp_path / "same", agent, [40, 50], same=(40, 50))
    distinct = _models(tmp_path / "distinct", _agent(), [40, 50])
    noisy = _agent(_config(EVAL_EPSILON=0.1))
    calls += [
        lambda: load_voters(agent, str(same / "Episode_50"), [30, 50]),
        lambda: load_voters(agent, str(same / "Episode_50"), [40, 50]),
        lambda: load_voters(agent, str(distinct / "Episode_50"), [40, 50]),
        lambda: load_voters(noisy, str(distinct / "Episode_50"), [40, 50]),
    ]
    out = []
    for call in calls:
        with pytest.raises(Exception) as info:
            call()
        out.append("".join(tb.format_exception_only(info.value)))
    assert len(set(out)) == len(out)
    return out


def test_eval_vote_aborts_once_on_every_vote_failure_message_from_main(tmp_path, monkeypatch):
    models = _vote_models(tmp_path)
    for n, message in enumerate(_vote_failures(tmp_path)):
        calls = []

        def failing(*args, message=message):
            calls.append(args)
            raise RuntimeError("Main.py exited 1:\nINFO stuff\nTraceback (most recent call "
                               "last):\n  File Main.py\n" + message)
        monkeypatch.setattr(head_skill, "launch", failing)
        with pytest.raises(RuntimeError, match="TEST_VOTE_MODEL_NUMS"):
            evaluate(tmp_path / f"e{n}", BASE, seed=2000, model_dir=models, model_num=50,
                     n_episodes=3, episode_time=None, vote_model_nums=VOTE_NUMS)
        assert len(calls) == 1, message


def test_eval_vote_ordinary_crash_is_recorded_like_a_non_vote_eval(tmp_path, monkeypatch):
    models = _vote_models(tmp_path)
    crash = RuntimeError("Main.py exited 1:\n" + _vote_log(models)
                         + "Traceback (most recent call last):\n  File Main.py\n"
                         "zmq.error.Again: Resource temporarily unavailable\n")

    def failing(*args):
        raise crash
    monkeypatch.setattr(head_skill, "launch", failing)
    voted = _vote_eval(tmp_path / "v", models, None, n_episodes=3)
    plain = evaluate(tmp_path / "p" / "e", BASE, seed=2000, model_dir=models, model_num=50,
                     n_episodes=3, episode_time=None)
    assert voted["n_crashed"] == plain["n_crashed"] == 3
    assert voted["errors"] == plain["errors"]
    assert "TEST_VOTE_MODEL_NUMS ENGAGED" in voted["errors"][0]["error"]


AVG_TAG = "99999"


def _avg_models(tmp_path, same=False):
    models = _checkpoint(tmp_path, 2000, 50)
    raw = torch.load(models / "Episode_50_DDQN")
    torch.save(raw if same else {"w": raw["w"] + 1.0}, models / f"Episode_50_DDQN_avg_{AVG_TAG}")
    torch.save({"w": torch.zeros(3)}, models / "Episode_50_DDQN_avg_9999")
    return models


def _avg_digests(models, tag=AVG_TAG):
    from src.instrument_trace import checkpoint_digest
    raw = checkpoint_digest({"DDQN": torch.load(models / "Episode_50_DDQN")})
    avg = checkpoint_digest({"DDQN": torch.load(models / f"Episode_50_DDQN_avg_{tag}")})
    return avg, raw


def _acting_full(models, tag=None):
    from src.instrument_trace import checkpoint_digest
    prefix = "Episode_50_"
    sds = {p.name[len(prefix):]: torch.load(p) for p in models.glob(prefix + "*")
           if "_avg_" not in p.name}
    if tag is not None:
        sds["DDQN"] = torch.load(models / f"{prefix}DDQN_avg_{tag}")
    return checkpoint_digest(sds)


def _avg_log(models, tag=AVG_TAG, digest=None, raw=None):
    from src.actor_weight_avg import tag_engaged_line
    avg, raw_d = _avg_digests(models)
    return "x INFO " + tag_engaged_line(tag, avg if digest is None else digest,
                                        raw_d if raw is None else raw) + "\n"


def _avg_launch(models, calls, log_text, full):
    fake = _fake_launch(models, 50, calls, log_text)

    def launch(*args):
        run = fake(*args)
        run.trace["weights_digest"] = np.array([full])
        return run
    return launch


def _avg_eval(tmp_path, models, n_episodes=2, **kwargs):
    return evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                    n_episodes=n_episodes, episode_time=None, **kwargs)


def test_eval_actor_avg_sets_key_checks_engaged_and_records(tmp_path, monkeypatch):
    models = _avg_models(tmp_path)
    calls = []
    monkeypatch.setattr(head_skill, "launch", _avg_launch(models, calls, _avg_log(models),
                                                          _acting_full(models, AVG_TAG)))
    out = _avg_eval(tmp_path, models, actor_avg_tag=AVG_TAG)
    avg, raw = _avg_digests(models)
    assert calls[0][0]["TEST_ACTOR_AVG_TAG"] == AVG_TAG
    assert out["actor_avg_tag"] == AVG_TAG
    assert out["actor_avg_digest"] == avg and out["actor_avg_raw_digest"] == raw
    assert out["checkpoint_digest"] == _acting_full(models, AVG_TAG)
    assert out["n_crashed"] == 0 and len(out["trace_dirs"]) == 2


def test_eval_without_tag_ignores_averaged_files_in_the_checkpoint_digest(tmp_path, monkeypatch):
    models = _avg_models(tmp_path)
    calls = []
    monkeypatch.setattr(head_skill, "launch", _avg_launch(models, calls, "",
                                                          _acting_full(models)))
    out = _avg_eval(tmp_path, models)
    assert "TEST_ACTOR_AVG_TAG" not in calls[0][0]
    assert not {k for k in out if k.startswith("actor_avg")}
    assert out["checkpoint_digest"] == _acting_full(models)


def test_eval_actor_avg_rejects_a_trace_of_the_raw_actor(tmp_path, monkeypatch):
    models = _avg_models(tmp_path)
    monkeypatch.setattr(head_skill, "launch", _avg_launch(models, [], _avg_log(models),
                                                          _acting_full(models)))
    with pytest.raises(ValueError, match="trace weights digest"):
        _avg_eval(tmp_path, models, actor_avg_tag=AVG_TAG)


@pytest.mark.parametrize("log_kwargs,match", [
    (None, "no 'TEST_ACTOR_AVG_TAG ENGAGED"),
    ({"tag": "9999"}, "tag 9999"),
    ({"digest": "a" * 64}, "digest"),
    ({"raw": "b" * 64}, "raw_digest"),
])
def test_eval_actor_avg_requires_matching_engaged_line(tmp_path, monkeypatch, log_kwargs, match):
    models = _avg_models(tmp_path)
    log = "" if log_kwargs is None else _avg_log(models, **log_kwargs)
    monkeypatch.setattr(head_skill, "launch", _avg_launch(models, [], log,
                                                          _acting_full(models, AVG_TAG)))
    with pytest.raises(RuntimeError, match=match):
        _avg_eval(tmp_path, models, actor_avg_tag=AVG_TAG)


def test_eval_actor_avg_prechecks_abort_before_launch(tmp_path, monkeypatch):
    models = _avg_models(tmp_path)
    calls = []
    monkeypatch.setattr(head_skill, "launch", _avg_launch(models, calls, "", ""))
    with pytest.raises(ValueError, match="vote_model_nums"):
        _avg_eval(tmp_path, models, actor_avg_tag=AVG_TAG, vote_model_nums=[40, 50])
    with pytest.raises(ValueError, match="act_as_train"):
        _avg_eval(tmp_path, models, actor_avg_tag=AVG_TAG, act_as_train=True)
    with pytest.raises(ValueError, match="Episode_50_DDQN_avg_999"):
        _avg_eval(tmp_path, models, actor_avg_tag="999")
    same = _avg_models(tmp_path / "same", same=True)
    with pytest.raises(ValueError, match="same weights"):
        _avg_eval(tmp_path, same, actor_avg_tag=AVG_TAG)
    assert calls == []


def _avg_failures(tmp_path):
    import traceback as tb
    from src.actor_weight_avg import avg_tag, load_avg_actor
    from tests.test_actor_weight_avg import _checkpoint_with_avg, _loaded
    cfg = {"LEARNING_SCHEME": "DDQN", "TEST_ACTOR_AVG_TAG": AVG_TAG}
    prefix = _checkpoint_with_avg(tmp_path / "ok")
    same = _checkpoint_with_avg(tmp_path / "same", same=True)
    calls = [
        lambda: avg_tag({**cfg, "TEST_ACTOR_AVG_TAG": 99999}, True, False, False, None),
        lambda: avg_tag(cfg, False, False, False, None),
        lambda: avg_tag({**cfg, "LEARNING_SCHEME": "TD3"}, True, False, False, None),
        lambda: avg_tag(cfg, True, True, False, None),
        lambda: avg_tag(cfg, True, False, True, None),
        lambda: avg_tag(cfg, True, False, False, [40, 50]),
        lambda: load_avg_actor(_loaded(prefix), prefix, "9999"),
        lambda: load_avg_actor(_loaded(same), same, AVG_TAG),
    ]
    out = []
    for call in calls:
        with pytest.raises(Exception) as info:
            call()
        out.append("".join(tb.format_exception_only(info.value)))
    assert len(set(out)) == len(out)
    return out


def test_eval_actor_avg_aborts_once_on_every_failure_message_from_main(tmp_path, monkeypatch):
    (tmp_path / "ok").mkdir()
    (tmp_path / "same").mkdir()
    models = _avg_models(tmp_path / "m")
    for n, message in enumerate(_avg_failures(tmp_path)):
        calls = []

        def failing(*args, message=message):
            calls.append(args)
            raise RuntimeError("Main.py exited 1:\nINFO stuff\nTraceback (most recent call "
                               "last):\n  File Main.py\n" + message)
        monkeypatch.setattr(head_skill, "launch", failing)
        with pytest.raises(RuntimeError, match="TEST_ACTOR_AVG_TAG"):
            evaluate(tmp_path / f"e{n}", BASE, seed=2000, model_dir=models, model_num=50,
                     n_episodes=3, episode_time=None, actor_avg_tag=AVG_TAG)
        assert len(calls) == 1, message


def test_eval_actor_avg_ordinary_crash_is_recorded_like_a_plain_eval(tmp_path, monkeypatch):
    models = _avg_models(tmp_path)
    crash = RuntimeError("Main.py exited 1:\n" + _avg_log(models)
                         + "Traceback (most recent call last):\n  File Main.py\n"
                         "zmq.error.Again: Resource temporarily unavailable\n")

    def failing(*args):
        raise crash
    monkeypatch.setattr(head_skill, "launch", failing)
    averaged = evaluate(tmp_path / "a" / "e", BASE, seed=2000, model_dir=models, model_num=50,
                        n_episodes=3, episode_time=None, actor_avg_tag=AVG_TAG)
    plain = evaluate(tmp_path / "p" / "e", BASE, seed=2000, model_dir=models, model_num=50,
                     n_episodes=3, episode_time=None)
    assert averaged["n_crashed"] == plain["n_crashed"] == 3
    assert averaged["errors"] == plain["errors"]
    assert "TEST_ACTOR_AVG_TAG ENGAGED" in averaged["errors"][0]["error"]


def test_cli_eval_actor_avg_tag(tmp_path, monkeypatch):
    cfg = tmp_path / "c.yml"
    cfg.write_text("EPISODE_TIME: 12\n")
    got = []
    monkeypatch.setattr(head_skill, "evaluate", lambda *a, **k: got.append(k) or {})
    base = ["eval", "--config", str(cfg), "--seed", "1", "--episodes", "1", "--model-dir", "m",
            "--model-num", "290", "--out", str(tmp_path / "o")]
    main(base)
    main(base + ["--actor-avg-tag", "99999"])
    assert got[0]["actor_avg_tag"] is None and got[1]["actor_avg_tag"] == "99999"


@pytest.mark.parametrize("bad", ["0.99999", "x", "", "-1"])
def test_cli_rejects_bad_actor_avg_tag(bad):
    with pytest.raises(SystemExit):
        main(["eval", "--actor-avg-tag", bad])


def _train_log(decays=None):
    from src.actor_weight_avg import ActorWeightAverage
    line = "" if decays is None else (
        "x INFO " + ActorWeightAverage(torch.nn.Linear(1, 1), decays).engaged_line() + "\n")
    return line + "GSP ENGAGED arm=GSP-N\n" + "".join(
        f"GSP offset=1000 head_updates_per_episode=3 attempts=4\nAgent 0 reward 1.0 "
        f"epsilon:0.5 steps: {i}\n" for i in range(2))


def _fake_train_launch(tmp_path, seen, log):
    def fake_launch(out, config, *rest):
        seen.append(config)
        run_dir = tmp_path / "run"
        decays = config.get("ACTOR_WEIGHT_AVG_DECAYS")
        if decays is None:
            return RunResult(None, None, log, None, run_dir)
        models = (run_dir / "Models" if (run_dir / "Models").exists()
                  else _avg_train_run(run_dir, decays))
        return RunResult(None, run_dir / "run.h5", log, models, run_dir)
    return fake_launch


def test_train_actor_avg_sets_key_checks_engaged_and_records(tmp_path, monkeypatch):
    seen = []
    decays = [0.99999, 0.9999]
    monkeypatch.setattr(head_skill, "launch", _fake_train_launch(tmp_path, seen,
                                                                 _train_log(decays)))
    out = head_skill.train(tmp_path, BASE, seed=2000, episodes=2, episode_time=None,
                           actor_avg_decays=decays)
    assert seen[0]["ACTOR_WEIGHT_AVG_DECAYS"] == decays and out["actor_avg_decays"] == decays
    monkeypatch.setattr(head_skill, "launch", _fake_train_launch(tmp_path, seen, _train_log()))
    out = head_skill.train(tmp_path, BASE, seed=2000, episodes=2, episode_time=None)
    assert "ACTOR_WEIGHT_AVG_DECAYS" not in seen[1] and "actor_avg_decays" not in out


def _avg_train_run(run_dir, decays, updates=5, raw=(0, 10), missing=()):
    import h5py
    models = run_dir / "Models"
    models.mkdir(parents=True)
    for k in raw:
        torch.save({"w": torch.zeros(1)}, models / f"Episode_{k}_DDQN")
        for d in decays:
            name = f"Episode_{k}_DDQN_avg_{str(d)[2:]}"
            if name not in missing:
                torch.save({"w": torch.ones(1)}, models / name)
    torch.save({"w": torch.zeros(1)}, models / "Episode_10_actor_0_DDPG_intention")
    with h5py.File(run_dir / "run.h5", "w") as f:
        if updates is not None:
            f.attrs["actor_weight_avg_updates"] = updates
    return models


def _fake_avg_train_launch(tmp_path, decays, **kwargs):
    run_dir = tmp_path / "run"
    models = _avg_train_run(run_dir, decays, **kwargs)

    def fake_launch(out, config, *rest):
        return RunResult(None, run_dir / "run.h5", _train_log(config.get(
            "ACTOR_WEIGHT_AVG_DECAYS")), models, run_dir)
    return fake_launch


def test_train_actor_avg_records_the_h5_update_count(tmp_path, monkeypatch):
    decays = [0.99999, 0.9999]
    monkeypatch.setattr(head_skill, "launch", _fake_avg_train_launch(tmp_path, decays,
                                                                     updates=1234))
    out = head_skill.train(tmp_path, BASE, seed=2000, episodes=2, episode_time=None,
                           actor_avg_decays=decays)
    assert out["actor_avg_updates"] == 1234 and out["actor_avg_decays"] == decays
    off = head_skill.train(tmp_path, BASE, seed=2000, episodes=2, episode_time=None)
    assert not {k for k in off if k.startswith("actor_avg")}


@pytest.mark.parametrize("kwargs,match", [
    ({"missing": ("Episode_10_DDQN_avg_9999",)}, "Episode_10_DDQN_avg_9999"),
    ({"missing": ("Episode_0_DDQN_avg_99999",)}, "Episode_0_DDQN_avg_99999"),
    ({"raw": ()}, "no raw actor checkpoint"),
    ({"updates": 0}, "actor_weight_avg_updates 0"),
    ({"updates": None}, "no actor_weight_avg_updates"),
])
def test_train_actor_avg_requires_every_averaged_file_and_updates(tmp_path, monkeypatch,
                                                                   kwargs, match):
    decays = [0.99999, 0.9999]
    monkeypatch.setattr(head_skill, "launch", _fake_avg_train_launch(tmp_path, decays, **kwargs))
    with pytest.raises(RuntimeError, match=match):
        head_skill.train(tmp_path, BASE, seed=2000, episodes=2, episode_time=None,
                         actor_avg_decays=decays)


@pytest.mark.parametrize("logged", [None, [0.99999], [0.9999, 0.99999]])
def test_train_actor_avg_requires_matching_engaged_line(tmp_path, monkeypatch, logged):
    monkeypatch.setattr(head_skill, "launch", _fake_train_launch(tmp_path, [],
                                                                 _train_log(logged)))
    with pytest.raises(RuntimeError, match="ACTOR_WEIGHT_AVG_DECAYS ENGAGED"):
        head_skill.train(tmp_path, BASE, seed=2000, episodes=2, episode_time=None,
                         actor_avg_decays=[0.99999, 0.9999])


def test_cli_train_actor_avg_decays(tmp_path, monkeypatch):
    cfg = tmp_path / "c.yml"
    cfg.write_text("EPISODE_TIME: 12\n")
    got = []
    monkeypatch.setattr(head_skill, "train", lambda *a, **k: got.append(k) or {})
    base = ["train", "--config", str(cfg), "--seed", "1", "--episodes", "1",
            "--out", str(tmp_path / "o")]
    main(base)
    main(base + ["--actor-avg-decays", "0.99999,0.9999"])
    assert got[0]["actor_avg_decays"] is None
    assert got[1]["actor_avg_decays"] == [0.99999, 0.9999]
    assert json.loads((tmp_path / "o" / "train.json").read_text()) == {"config": str(cfg)}


@pytest.mark.parametrize("bad", ["1.0", "0.9,0.9", "x", "", "0", "1e-05"])
def test_cli_rejects_bad_actor_avg_decays(bad):
    with pytest.raises(SystemExit):
        main(["train", "--actor-avg-decays", bad])


def _mark_avg(evals, which, tag=AVG_TAG):
    for d in which:
        s = json.loads((evals[d] / "eval.json").read_text())
        s["actor_avg_tag"] = tag
        (evals[d] / "eval.json").write_text(json.dumps(s))


def test_report_rejects_mixed_actor_avg_settings(tmp_path):
    evals, trains = _design(tmp_path)
    _mark_avg(evals, [0])
    with pytest.raises(ValueError, match="mix actor_avg_tag"):
        report(evals, trains, n_boot=50)
    _mark_avg(evals, range(1, len(evals)), "9999")
    with pytest.raises(ValueError, match="mix actor_avg_tag"):
        report(evals, trains, n_boot=50)


def test_report_records_actor_avg_setting(tmp_path):
    evals, _ = _design(tmp_path, seeds=(2000,), points=(0,), n_episodes=2)
    assert "actor_avg_tag" not in report(evals, [], n_boot=50, design=False)
    _mark_avg(evals, [0])
    assert report(evals, [], n_boot=50, design=False)["actor_avg_tag"] == AVG_TAG


ABLATE_LOG = "GSP_EVAL_ABLATE_PRED = {} (GSP_EVAL_ABLATE_NOISE_STD = None)\n"


def _ablated_kw(th, mode, mode_of=None, shift=0.5):
    empty = f"{mode}_empty" if mode in ("time_shuffle", "frozen_mean") else mode
    return {"mode_of": mode_of or (lambda s, i: empty if s <= 2 else mode),
            "used_of": (lambda s, i: 0.0) if mode == "zero"
            else (lambda s, i: 0.0 if s <= 2 and empty != mode
                  else _exact(th)(s, i) + shift)}


def _ablate_eval(tmp_path, monkeypatch, mode, log=None, calls=None, n_episodes=2,
                 mode_of=None, shift=0.5, **kw):
    models = _checkpoint(tmp_path, 2000, 50)
    monkeypatch.setattr(head_skill, "launch", _fake_launch(
        models, 50, [] if calls is None else calls,
        ABLATE_LOG.format(mode) if log is None else log,
        write_kw=lambda th: _ablated_kw(th, mode, mode_of, shift)))
    return evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                    n_episodes=n_episodes, episode_time=None, ablate_pred=mode, **kw)


@pytest.mark.parametrize("mode", ["zero", "time_shuffle", "frozen_mean", "swap"])
def test_eval_ablate_sets_key_and_records_it(tmp_path, monkeypatch, mode):
    calls = []
    out = _ablate_eval(tmp_path, monkeypatch, mode, calls=calls)
    assert all(c[0]["GSP_EVAL_ABLATE_PRED"] == mode for c in calls)
    assert out["ablate_pred"] == mode and out["n_crashed"] == 0
    assert out["episode_success"] == [True, True]


def test_eval_without_ablate_records_null_and_leaves_key_unset(tmp_path, monkeypatch):
    models = _checkpoint(tmp_path, 2000, 50)
    calls = []
    monkeypatch.setattr(head_skill, "launch", _fake_launch(models, 50, calls))
    out = evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=1, episode_time=None)
    assert out["ablate_pred"] is None and "GSP_EVAL_ABLATE_PRED" not in calls[0][0]


def test_eval_ablate_combines_with_vote_model_nums(tmp_path, monkeypatch):
    models = _vote_models(tmp_path)
    calls = []
    monkeypatch.setattr(head_skill, "launch", _fake_launch(
        models, 50, calls, _vote_log(models) + ABLATE_LOG.format("zero"), vote=True,
        write_kw=lambda th: _ablated_kw(th, "zero")))
    out = evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=1, episode_time=None, vote_model_nums=VOTE_NUMS,
                   ablate_pred="zero")
    assert calls[0][0]["GSP_EVAL_ABLATE_PRED"] == "zero"
    assert calls[0][0]["TEST_VOTE_MODEL_NUMS"] == VOTE_NUMS
    assert out["ablate_pred"] == "zero" and out["vote_model_nums"] == VOTE_NUMS


def test_ablate_with_act_as_train_is_rejected(tmp_path, monkeypatch, capsys):
    models = _checkpoint(tmp_path, 2000, 50)
    calls = []
    monkeypatch.setattr(head_skill, "launch", _fake_launch(models, 50, calls))
    with pytest.raises(ValueError, match="cannot be combined with act_as_train"):
        evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                 n_episodes=1, episode_time=None, act_as_train=True, ablate_pred="zero")
    assert calls == []
    cfg = tmp_path / "c.yml"
    cfg.write_text("EPISODE_TIME: 12\n")
    with pytest.raises(SystemExit):
        main(["eval", "--config", str(cfg), "--seed", "1", "--episodes", "1", "--model-dir", "m",
              "--model-num", "50", "--out", str(tmp_path / "o"), "--ablate-pred", "zero",
              "--act-as-train"])
    assert "cannot be combined with --act-as-train" in capsys.readouterr().err


def test_ablate_rejects_unknown_mode_and_burn_in_config(tmp_path, monkeypatch):
    models = _checkpoint(tmp_path, 2000, 50)
    calls = []
    monkeypatch.setattr(head_skill, "launch", _fake_launch(models, 50, calls))
    for mode, base, match in [("noise", BASE, "not in"),
                              ("zero", {**BASE, "GSP_EVAL_FEATURE_STATS_WARMUP_EPISODES": 2},
                               "burn-in")]:
        with pytest.raises(ValueError, match=match):
            evaluate(tmp_path / "e", base, seed=2000, model_dir=models, model_num=50,
                     n_episodes=1, episode_time=None, ablate_pred=mode)
    out = _ablate_eval(tmp_path / "ok", monkeypatch, "zero", n_episodes=1)
    assert out["ablate_pred"] == "zero"
    with pytest.raises(SystemExit):
        main(["eval", "--ablate-pred", "noise"])
    assert calls == []


def test_ablate_flag_missing_without_cli_means_none(tmp_path, monkeypatch):
    cfg = tmp_path / "c.yml"
    cfg.write_text("EPISODE_TIME: 12\n")
    got = []
    monkeypatch.setattr(head_skill, "evaluate", lambda *a, **k: got.append(k) or {})
    base = ["eval", "--config", str(cfg), "--seed", "1", "--episodes", "1", "--model-dir", "m",
            "--model-num", "50", "--out", str(tmp_path / "o")]
    main(base)
    main(base + ["--ablate-pred", "swap"])
    assert got[0]["ablate_pred"] is None and got[1]["ablate_pred"] == "swap"


@pytest.mark.parametrize("log,match", [
    ("", "no 'GSP_EVAL_ABLATE_PRED = ' line"),
    (ABLATE_LOG.format("none"), "logged GSP_EVAL_ABLATE_PRED none != zero"),
    (ABLATE_LOG.format("swap"), "logged GSP_EVAL_ABLATE_PRED swap != zero"),
    (ABLATE_LOG.format("zero") + ABLATE_LOG.format("swap"), "swap != zero"),
])
def test_eval_ablate_requires_matching_log_line(tmp_path, monkeypatch, log, match):
    with pytest.raises(RuntimeError, match=match):
        _ablate_eval(tmp_path, monkeypatch, "zero", log=log)


@pytest.mark.parametrize("mode_of,match", [
    (lambda s, i: "none", "ablation_mode 'none' at act step 1, expected 'zero'"),
    (lambda s, i: "swap" if (s, i) == (5, 1) else "zero", "'swap' at act step 5"),
    (lambda s, i: "zero_empty", "'zero_empty' at act step 1"),
])
def test_eval_ablate_requires_every_row_in_mode(tmp_path, monkeypatch, mode_of, match):
    with pytest.raises(ValueError, match=match):
        _ablate_eval(tmp_path, monkeypatch, "zero", mode_of=mode_of)


def test_ablate_empty_history_rows_only_on_first_two_steps_of_history_modes(tmp_path,
                                                                           monkeypatch):
    for mode in ("time_shuffle", "frozen_mean"):
        _ablate_eval(tmp_path / mode, monkeypatch, mode, n_episodes=1,
                     mode_of=lambda s, i, m=mode: m if s > 2 else f"{m}_empty")
        with pytest.raises(ValueError, match="at act step 3"):
            _ablate_eval(tmp_path / (mode + "x"), monkeypatch, mode, n_episodes=1,
                         mode_of=lambda s, i, m=mode: m if s > 3 else f"{m}_empty")
        with pytest.raises(ValueError, match="not labelled"):
            _ablate_eval(tmp_path / (mode + "1"), monkeypatch, mode, n_episodes=1,
                         mode_of=lambda s, i, m=mode: m if s > 1 else f"{m}_empty")
    with pytest.raises(ValueError, match="'swap_empty' at act step 1"):
        _ablate_eval(tmp_path / "swap", monkeypatch, "swap",
                     mode_of=lambda s, i: "swap_empty" if s == 1 else "swap")


def _raw_trace(mode, steps, mode_of, used_of, pred_of=lambda s: 0.3):
    n = len(steps)
    return {"step": np.array(steps), "ablation_mode": np.array([mode_of(s) for s in steps]),
            "gsp_pred": np.array([[np.nan if s == 1 else pred_of(s)] for s in steps]),
            "gsp_used": np.array([[used_of(s)] for s in steps])}


def _hist_trace(mode="frozen_mean", steps=range(1, 8), used_of=None, mode_of=None, pred_of=None):
    kw = {} if pred_of is None else {"pred_of": pred_of}
    return _raw_trace(mode, list(steps),
                      mode_of or (lambda s: f"{mode}_empty" if s <= 2 else mode),
                      used_of or (lambda s: 0.0 if s <= 2 else 0.9), **kw)


def test_history_mode_difference_must_hold_on_plain_rows_not_the_empty_row():
    assert head_skill._check_ablated_trace(_hist_trace(), "t", "frozen_mean") == (5, 5)
    with pytest.raises(ValueError, match="left the consumed prediction equal"):
        head_skill._check_ablated_trace(
            _hist_trace(used_of=lambda s: 0.0 if s <= 2 else 0.3), "t", "frozen_mean")


def test_history_mode_empty_window_rows_must_be_labelled_and_exactly_zero():
    with pytest.raises(ValueError, match="not exactly 0 in the empty-history window"):
        head_skill._check_ablated_trace(
            _hist_trace("time_shuffle", used_of=lambda s: 0.1 if s == 2 else 0.9), "t",
            "time_shuffle")
    with pytest.raises(ValueError, match="not labelled 'time_shuffle_empty'"):
        head_skill._check_ablated_trace(
            _hist_trace("time_shuffle", mode_of=lambda s: "time_shuffle_empty" if s == 1
                        else "time_shuffle"), "t", "time_shuffle")


def test_history_mode_requires_an_empty_row_with_a_prediction_unless_episode_is_short():
    with pytest.raises(ValueError, match="no rows with a prediction"):
        head_skill._check_ablated_trace(_hist_trace(steps=[1]), "t", "frozen_mean")
    with pytest.raises(ValueError, match="no plain-mode rows"):
        head_skill._check_ablated_trace(_hist_trace(steps=[1, 2]), "t", "frozen_mean")
    nan_early = _hist_trace(steps=[1, 2, 3, 4])
    nan_early["gsp_pred"][1, 0] = np.nan
    with pytest.raises(ValueError, match="no empty-history row with a prediction"):
        head_skill._check_ablated_trace(nan_early, "t", "frozen_mean")


def test_no_rows_with_a_prediction_has_its_own_message():
    tr = _raw_trace("zero", [1], lambda s: "zero", lambda s: 0.0)
    with pytest.raises(ValueError, match="no rows with a prediction"):
        head_skill._check_ablated_trace(tr, "t", "zero")


def test_eval_records_ablate_diff_fraction(tmp_path, monkeypatch):
    out = _ablate_eval(tmp_path, monkeypatch, "zero")
    assert out["ablate_diff_fraction"] == 1.0
    models = _checkpoint(tmp_path / "p", 2000, 50)

    def write(th):
        return {**_ablated_kw(th, "swap"), "used_of": lambda s, i:
                _exact(th)(s, i) + (0.5 if i == 0 else 0.0)}
    monkeypatch.setattr(head_skill, "launch", _fake_launch(
        models, 50, [], ABLATE_LOG.format("swap"), write_kw=write))
    out = evaluate(tmp_path / "e2", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=1, episode_time=None, ablate_pred="swap")
    assert out["ablate_diff_fraction"] == pytest.approx(1 / R)
    models = _checkpoint(tmp_path / "q", 2000, 50)
    monkeypatch.setattr(head_skill, "launch", _fake_launch(models, 50, []))
    out = evaluate(tmp_path / "e3", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=1, episode_time=None)
    assert out["ablate_diff_fraction"] is None


def test_eval_ablate_requires_used_to_differ_from_clean_prediction(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="left the consumed prediction equal"):
        _ablate_eval(tmp_path, monkeypatch, "swap", shift=0.0)


def test_eval_ablate_differing_on_some_rows_is_enough(tmp_path, monkeypatch):
    models = _checkpoint(tmp_path, 2000, 50)

    def write(th):
        kw = _ablated_kw(th, "swap")
        return {**kw, "used_of": lambda s, i: _exact(th)(s, i) + (0.5 if (s, i) == (6, 2) else 0)}
    monkeypatch.setattr(head_skill, "launch", _fake_launch(
        models, 50, [], ABLATE_LOG.format("swap"), write_kw=write))
    out = evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=1, episode_time=None, ablate_pred="swap")
    assert out["n_crashed"] == 0


def test_eval_ablate_zero_needs_exactly_zero_consumed(tmp_path, monkeypatch):
    models = _checkpoint(tmp_path, 2000, 50)
    monkeypatch.setattr(head_skill, "launch", _fake_launch(
        models, 50, [], ABLATE_LOG.format("zero"),
        write_kw=lambda th: {**_ablated_kw(th, "zero"),
                             "used_of": lambda s, i: 1e-12 if (s, i) == (6, 2) else 0.0}))
    with pytest.raises(ValueError, match="not exactly 0 under ablation zero"):
        evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                 n_episodes=1, episode_time=None, ablate_pred="zero")


def test_eval_ablate_engagement_failure_in_main_aborts_once(tmp_path, monkeypatch):
    models = _checkpoint(tmp_path, 2000, 50)
    for text in ("ValueError: Unknown GSP_EVAL_ABLATE_PRED mode 'x'",
                 "ValueError: swap needs at least 2 robots, got 1."):
        calls = []

        def failing(*args, text=text, calls=calls):
            calls.append(args)
            raise RuntimeError(f"Main.py exited 1:\n{text}")
        monkeypatch.setattr(head_skill, "launch", failing)
        with pytest.raises(RuntimeError, match="GSP_EVAL_ABLATE_PRED|swap needs"):
            evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                     n_episodes=3, episode_time=None, ablate_pred="swap")
        assert len(calls) == 1


def test_eval_ablate_ordinary_crash_is_recorded(tmp_path, monkeypatch):
    models = _checkpoint(tmp_path, 2000, 50)

    def crash(*args):
        raise RuntimeError("Main.py exited 1:\nKeyError: x")
    monkeypatch.setattr(head_skill, "launch", crash)
    out = evaluate(tmp_path / "e", BASE, seed=2000, model_dir=models, model_num=50,
                   n_episodes=2, episode_time=None, ablate_pred="zero")
    assert out["n_crashed"] == 2 and out["ablate_pred"] == "zero"


def test_ablated_trace_still_refused_without_the_flag(tmp_path):
    th = _thetas(0)
    for k in range(2):
        _write_episode(TraceWriter(str(tmp_path / f"t{k}"), T), th, _exact(th),
                       **_ablated_kw(th, "zero"))
    dirs = [tmp_path / "t0", tmp_path / "t1"]
    with pytest.raises(ValueError, match="prediction ablation"):
        head_dataset(dirs, T)
    d = head_dataset(dirs, T, ablate="zero")
    assert np.array_equal(d["pred"], d["y"])
    with pytest.raises(ValueError, match="expected 'swap'"):
        head_dataset(dirs, T, ablate="swap")


def _mark_ablate(evals, which, mode):
    for d in which:
        s = json.loads((evals[d] / "eval.json").read_text())
        s["ablate_pred"] = mode
        (evals[d] / "eval.json").write_text(json.dumps(s))


def test_report_scores_clean_head_output_and_labels_the_mode(tmp_path):
    evals, _ = _design(tmp_path, seeds=(2000,), points=(0,), n_episodes=2)
    clean = report(evals, [], n_boot=50, design=False)
    assert "ablate_pred" not in clean
    th = _thetas(1)
    for t in json.loads((evals[0] / "eval.json").read_text())["trace_dirs"]:
        for f in (evals[0] / t).glob("trace_ep*.npz"):
            f.unlink()
        _write_episode(TraceWriter(str(evals[0] / t), T), th, _exact(th),
                       **_ablated_kw(th, "zero"))
    _mark_ablate(evals, [0], "zero")
    r = report(evals, [], n_boot=50, design=False)
    assert r["ablate_pred"] == "zero"
    m = r["curves"]["2000"][0]["metrics"]
    assert m["r2_head"] == pytest.approx(1.0) and m["pred_std"] > 0


def test_report_rejects_ablated_trace_without_mark_and_mixed_marks(tmp_path):
    evals, _ = _design(tmp_path, seeds=(2000, 2001), points=(0,), n_episodes=2)
    _mark_ablate(evals, [0], "zero")
    with pytest.raises(ValueError, match="mix ablate_pred"):
        report(evals, [], n_boot=50, design=False)
    with pytest.raises(ValueError, match="ablation_mode 'none'"):
        _mark_ablate(evals, [1], "zero")
        report(evals, [], n_boot=50, design=False)
