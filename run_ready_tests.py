"""Run tests for experiments that have finished training (500 episodes).
Launches immediately for ready experiments, checks periodically for newly finished ones.
"""
import sys, os, time, shutil
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT)
RLCODE = os.path.join(PROJECT, "rl_code")

from run_baseline_experiments import make_config, run_experiment, require_checkpoint, TEST_CHECKPOINT_EPISODE

ALL_TESTS = [
    ("dqn_ic_open",         "test_dqn_ic_open",         False, False, False, False, 0, 0, 0, 0, 55590),
    ("dqn_gsp_open",        "test_dqn_gsp_open",        True,  False, False, False, 0, 0, 0, 0, 55591),
    ("dqn_gsp_n_open",      "test_dqn_gsp_n_open",      True,  True,  False, False, 0, 0, 0, 0, 55592),
    ("dqn_ic_2obs",         "test_dqn_ic_2obs",         False, False, False, False, 2, 0, 0, 0, 55593),
    ("dqn_ic_2obs",         "test_dqn_ic_4obs",         False, False, False, False, 4, 0, 0, 0, 55594),
    ("dqn_rgsp_n_2obs",     "test_dqn_rgsp_n_2obs",     True,  True,  True,  False, 2, 0, 0, 0, 55595),
    ("dqn_rgsp_n_2obs",     "test_dqn_rgsp_n_4obs",     True,  True,  True,  False, 4, 0, 0, 0, 55596),
    ("dqn_gsp_n_2obs",      "test_dqn_gsp_n_2obs",      True,  True,  False, False, 2, 0, 0, 0, 55597),
    ("dqn_gsp_n_2obs",      "test_dqn_gsp_n_4obs",      True,  True,  False, False, 4, 0, 0, 0, 55598),
    ("dqn_gsp_n_gate_curr", "test_dqn_gsp_n_gate_nocurr",True, True,  False, False, 0, 1, 0, 0, 55599),
    ("dqn_agsp_n_prism",    "test_dqn_agsp_n_prism",    True,  True,  False, True,  0, 0, 0, 1, 55600),
]


def is_training_done(train_name):
    data_dir = os.path.join(RLCODE, "Data", train_name, "Data")
    if not os.path.isdir(data_dir):
        return False
    return len([f for f in os.listdir(data_dir) if f.endswith(".pkl")]) >= 500


def run_one(args):
    train, test, gsp, nbr, rec, att, obs, gate, gc, prism, port = args
    test_dir = os.path.join(RLCODE, "Data", test)
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
    data_dir = os.path.join(RLCODE, "Data", train, "Data")
    models_dir = os.path.join(RLCODE, "Data", train, "Models")
    best_ep = require_checkpoint(models_dir, TEST_CHECKPOINT_EPISODE)
    model_path = f"Data/{train}/Models/Episode_{best_ep}"
    print(f"[START] {test} (model: Episode_{best_ep})", flush=True)
    cfg = make_config(test, gsp, nbr, obs, gate, gc, prism, port, 100,
                      test=True, model_num=best_ep, recurrent=rec, attention=att)
    td, dur = run_experiment(test, cfg, test_mode=True, model_path=model_path)
    n = len([f for f in os.listdir(td) if f.endswith(".pkl")])
    print(f"[DONE] {test}: {n}/100 in {round(dur)}s", flush=True)
    return test, n, dur


if __name__ == "__main__":
    start = time.time()
    launched = set()
    results = {}
    executor = ThreadPoolExecutor(max_workers=11)
    futures = {}

    while len(results) < len(ALL_TESTS):
        for t in ALL_TESTS:
            test_name = t[1]
            train_name = t[0]
            if test_name in launched:
                continue
            if is_training_done(train_name):
                print(f"[QUEUE] {test_name} — {train_name} training done", flush=True)
                f = executor.submit(run_one, t)
                futures[f] = test_name
                launched.add(test_name)

        # Check for completed tests
        done_futs = [f for f in futures if f.done()]
        for f in done_futs:
            name = futures.pop(f)
            try:
                test, n, dur = f.result()
                results[test] = {"episodes": n, "duration": dur, "status": "PASS" if n == 100 else "INCOMPLETE"}
            except Exception as e:
                results[name] = {"episodes": 0, "duration": 0, "status": f"FAIL: {e}"}
                print(f"[FAIL] {name}: {e}", flush=True)

        if len(results) < len(ALL_TESTS):
            time.sleep(15)

    executor.shutdown()
    total = time.time() - start
    print(f"\n{'='*60}")
    print(f"ALL TESTS COMPLETE — {round(total)}s total")
    print(f"{'='*60}")
    for test in sorted(results):
        r = results[test]
        print(f"  {test:<35} {r['status']:<10} {r['episodes']}/100  {round(r['duration'])}s")
    passed = sum(1 for r in results.values() if r["status"] == "PASS")
    print(f"\n{passed}/{len(results)} passed")
