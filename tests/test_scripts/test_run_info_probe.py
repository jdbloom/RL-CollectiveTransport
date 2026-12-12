import numpy as np

from scripts.cert.run_info_probe import eval_seed, last_saved_episode, probe_results


def _dataset(seed, n_ep=8, steps=150):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_ep), steps)
    own = rng.normal(size=(groups.size, 31))
    neigh = rng.normal(size=(groups.size, 2))
    return {"own": own, "neigh": neigh, "groups": groups,
            "y": own[:, 0] + neigh[:, 0] + rng.normal(scale=0.3, size=groups.size),
            "control": own[:, 1] + rng.normal(scale=0.01, size=groups.size)}


def test_probe_results_reports_target_control_null_and_verdict():
    r = probe_results(_dataset(0), n_crashed=0, n_episodes=8, n_boot=200, n_perm=200)
    assert set(r) >= {"target", "control", "null", "verdict", "n_rows", "n_episodes",
                      "n_crashed"}
    assert len(r["null"]) == 200
    assert r["target"]["delta"] > 0.2
    assert r["control"]["ci_high"] < 0.02
    assert r["verdict"]["verdict"] == "PASS"


def test_probe_results_invalid_when_too_many_crashed():
    r = probe_results(_dataset(1), n_crashed=2, n_episodes=10, n_boot=100, n_perm=200)
    assert r["verdict"]["verdict"] == "INVALID"


def test_eval_seeds_distinct_across_train_seeds():
    seeds = {eval_seed(s, k) for s in (2000, 2001, 2002) for k in range(50)}
    assert len(seeds) == 150
    assert not seeds & {2000, 2001, 2002}


def test_last_saved_episode_matches_main_save_rule():
    assert last_saved_episode(300) == 290
    assert last_saved_episode(1) == 0
    assert last_saved_episode(11) == 10
