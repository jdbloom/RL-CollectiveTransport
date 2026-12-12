"""Run the 2 missing R-GSP-N tests in parallel."""
import sys, os, time, shutil
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT)
RLCODE = os.path.join(PROJECT, "rl_code")

from run_baseline_experiments import make_config, run_experiment, require_checkpoint, TEST_CHECKPOINT_EPISODE

tests = [
    ("dqn_rgsp_n_2obs", "test_dqn_rgsp_n_2obs", True, True, True, False, 2, 0, 0, 0, 55595),
    ("dqn_rgsp_n_2obs", "test_dqn_rgsp_n_4obs", True, True, True, False, 4, 0, 0, 0, 55596),
]

def run_one(args):
    train, test, gsp, nbr, rec, att, obs, gate, gc, prism, port = args
    # Clean old data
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

start = time.time()
with ThreadPoolExecutor(max_workers=2) as ex:
    futs = {ex.submit(run_one, t): t[1] for t in tests}
    for f in as_completed(futs):
        try:
            f.result()
        except Exception as e:
            print(f"[FAIL] {futs[f]}: {e}", flush=True)

print(f"\nDone in {round(time.time() - start)}s")
