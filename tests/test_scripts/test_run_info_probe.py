import numpy as np

import json
import subprocess

import pytest

from scripts.cert import run_info_probe
from scripts.cert.run_info_probe import (_probe, eval_seed, evaluate, last_saved_episode,
                                         probe_results)


def _dataset(seed, n_ep=8, steps=150):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_ep), steps)
    own = rng.normal(size=(groups.size, 31))
    neigh = rng.normal(size=(groups.size, 2))
    return {"own": own, "neigh": neigh, "groups": groups,
            "y": own[:, 0] + neigh[:, 0] + rng.normal(scale=0.3, size=groups.size),
            "control": own[:, 1] + rng.normal(scale=0.01, size=groups.size)}


def test_probe_results_reports_target_control_null_and_verdict():
    r = probe_results(_dataset(0), crashes={2000: (0, 8)}, n_boot=200, n_perm=200)
    assert set(r) >= {"target", "control", "null", "verdict", "n_rows", "crashes"}
    assert len(r["null"]) == 200
    assert r["target"]["delta"] > 0.2
    assert r["control"]["ci_high"] < 0.02
    assert r["verdict"]["verdict"] == "PASS"


def test_probe_results_invalid_when_too_many_crashed():
    r = probe_results(_dataset(1), crashes={2000: (0, 10), 2001: (2, 10)}, n_boot=100,
                      n_perm=200)
    assert r["verdict"]["verdict"] == "INVALID"


def test_eval_seeds_distinct_across_train_seeds():
    seeds = {eval_seed(s, k) for s in (2000, 2001, 2002) for k in range(50)}
    assert len(seeds) == 150
    assert not seeds & {2000, 2001, 2002}


def test_last_saved_episode_matches_main_save_rule():
    assert last_saved_episode(300) == 290
    assert last_saved_episode(1) == 0
    assert last_saved_episode(11) == 10


@pytest.mark.parametrize("exc", [
    subprocess.CalledProcessError(1, ["generate_argos.py"]),
    subprocess.TimeoutExpired(["argos3"], 10),
    RuntimeError("Main.py exited 1"),
    OSError("no such file"),
])
def test_launch_failures_count_as_crash_and_run_continues(tmp_path, monkeypatch, capsys, exc):
    calls = []

    def fake_launch(*args, **kwargs):
        calls.append(args)
        raise exc

    monkeypatch.setattr(run_info_probe, "launch", fake_launch)
    out = evaluate(tmp_path, {"EPISODE_TIME": 10}, seed=2000, model_dir=tmp_path,
                   model_num=0, n_episodes=3, episode_time=None)
    assert len(calls) == 3
    assert out["n_crashed"] == 3 and len(out["errors"]) == 3
    assert "EVAL CRASHED" in capsys.readouterr().err


def _eval_dir(tmp_path, name, **meta):
    d = tmp_path / name
    d.mkdir()
    summary = {"arm": "IC", "model_num": 290, "episode_time": 4500, "config": "c.yml",
               "seed": 2000, "n_episodes": 1, "n_crashed": 0, "trace_dirs": [], **meta}
    (d / "eval.json").write_text(json.dumps(summary))
    return d


@pytest.mark.parametrize("field,value", [
    ("model_num", 0), ("arm", "GSP-N"), ("episode_time", 300), ("config", "other.yml"),
])
def test_probe_rejects_mixed_eval_runs(tmp_path, field, value):
    a = _eval_dir(tmp_path, "a")
    b = _eval_dir(tmp_path, "b", seed=2001, **{field: value})
    with pytest.raises(ValueError, match=field):
        _probe([a, b], n_boot=10, n_perm=200)


def test_probe_rejects_duplicate_seed(tmp_path):
    a = _eval_dir(tmp_path, "a")
    b = _eval_dir(tmp_path, "b")
    with pytest.raises(ValueError, match="seed"):
        _probe([a, b], n_boot=10, n_perm=200)


def test_probe_output_is_strict_json_with_null(tmp_path, monkeypatch):
    from scripts.cert import run_info_probe
    out = tmp_path / "p.json"
    monkeypatch.setattr(run_info_probe, "_probe",
                        lambda *a: {"x": float("nan"), "null": [float("inf"), 0.5]})
    run_info_probe.main(["probe", "--eval", "d", "--n-boot", "1", "--n-perm", "1",
                         "--out", str(out)])
    assert json.loads(out.read_text()) == {"x": None, "null": [None, 0.5]}


def test_cert_conftest_names_hdf5_extra_when_h5py_missing(monkeypatch):
    import importlib
    import sys
    monkeypatch.delitem(sys.modules, "tests.integration.cert.conftest", raising=False)
    conftest = importlib.import_module("tests.integration.cert.conftest")
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError, match="hdf5"):
        conftest.require_h5py()
