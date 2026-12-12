"""Task 11 information probe: train/eval the IC arm on real ARGoS + Main.py, then probe.

Run from the repo root:  poetry run python -m scripts.cert.run_info_probe <train|eval|probe> ...
"""
import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rl_code"))

from scripts.cert.info_probe import info_gain, permutation_null, verdict  # noqa: E402
from scripts.cert.launch import launch  # noqa: E402
from scripts.cert.probe_dataset import build_dataset  # noqa: E402

IC_OVERRIDES = {"GSP": False, "INSTRUMENT_TRACE": True}
SAVE_EVERY = 10
EVAL_SEED_STRIDE = 1000
TIMEOUT_PER_EPISODE_S = 3600
NULL_SEED = 0
LEARN_STEPS = re.compile(r"steps: (\d+)")


def eval_seed(train_seed: int, k: int) -> int:
    return train_seed * EVAL_SEED_STRIDE + k


def last_saved_episode(n_episodes: int) -> int:
    return (n_episodes - 1) // SAVE_EVERY * SAVE_EVERY


def _ic_config(base: dict, episode_time: int | None) -> dict:
    config = {**base, **IC_OVERRIDES}
    if episode_time is not None:
        config["EPISODE_TIME"] = episode_time
    return config


def train(out: Path, base: dict, seed: int, episodes: int, untrained: bool,
          episode_time: int | None) -> dict:
    config = {**_ic_config(base, episode_time), "INSTRUMENT_TRACE": False}
    if untrained:
        if episodes != 1:
            raise ValueError("an untrained checkpoint is one episode with learning off")
        config["LEARN_EVERY"] = int(config["EPISODE_TIME"]) + 1
    start = time.monotonic()
    run = launch(out, config, episodes, seed, False, None, None, None, None,
                 episodes * TIMEOUT_PER_EPISODE_S)
    seconds = time.monotonic() - start
    printed = LEARN_STEPS.findall(run.log_text)
    if not printed:
        raise RuntimeError(f"{run.run_dir}: Main printed no learn step counter")
    learn_steps = int(printed[-1])
    if untrained and learn_steps != 0:
        raise RuntimeError(f"untrained checkpoint learned {learn_steps} actor steps")
    return {"run_dir": run.run_dir.name, "seed": seed, "episodes": episodes,
            "untrained": untrained, "episode_time": int(config["EPISODE_TIME"]),
            "model_num": last_saved_episode(episodes), "actor_learn_steps": learn_steps,
            "seconds": seconds, "seconds_per_episode": seconds / episodes}


def evaluate(out: Path, base: dict, seed: int, model_dir: Path, model_num: int,
             n_episodes: int, episode_time: int | None) -> dict:
    config = _ic_config(base, episode_time)
    trace_dirs, errors, seconds = [], [], []
    for k in range(n_episodes):
        start = time.monotonic()
        try:
            run = launch(out, config, 1, eval_seed(seed, k), True, model_num, model_dir,
                         None, None, TIMEOUT_PER_EPISODE_S)
        except (RuntimeError, OSError) as exc:
            errors.append({"episode": k, "seed": eval_seed(seed, k),
                           "error": "".join(traceback.format_exception_only(exc))[-2000:]})
            print(f"EVAL CRASHED episode={k} seed={eval_seed(seed, k)}: {exc}"[:500],
                  file=sys.stderr)
            continue
        if not run.trace or not run.trace["test_mode"].all():
            raise RuntimeError(f"{run.run_dir}: no test-mode trace from a finished run")
        seconds.append(time.monotonic() - start)
        trace_dirs.append(str((run.run_dir / "trace").relative_to(out)))
    return {"seed": seed, "model_dir": str(model_dir), "model_num": model_num,
            "episode_time": int(config["EPISODE_TIME"]), "n_episodes": n_episodes,
            "n_crashed": len(errors), "errors": errors, "trace_dirs": trace_dirs,
            "seconds_per_episode": seconds}


def probe_results(data: dict, n_crashed: int, n_episodes: int, n_boot: int,
                  n_perm: int) -> dict:
    target = info_gain(data["own"], data["neigh"], data["y"], data["groups"], n_boot)
    control = info_gain(data["own"], data["neigh"], data["control"], data["groups"], n_boot)
    null = permutation_null(data["own"], data["neigh"], data["y"], data["groups"], n_perm,
                            np.random.default_rng(NULL_SEED))
    return {"target": target, "control": control, "null": null.tolist(),
            "verdict": verdict(target, null, control, n_crashed, n_episodes),
            "n_rows": int(data["y"].size), "n_episodes": n_episodes,
            "n_crashed": n_crashed}


def _probe(eval_dirs, n_boot: int, n_perm: int) -> dict:
    trace_dirs, n_crashed, n_episodes = [], 0, 0
    for d in map(Path, eval_dirs):
        summary = json.loads((d / "eval.json").read_text())
        trace_dirs += [d / t for t in summary["trace_dirs"]]
        n_crashed += summary["n_crashed"]
        n_episodes += summary["n_episodes"]
    result = probe_results(build_dataset(trace_dirs), n_crashed, n_episodes, n_boot, n_perm)
    result["eval_dirs"] = [str(d) for d in eval_dirs]
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("train", "eval"):
        s = sub.add_parser(name)
        s.add_argument("--config", required=True)
        s.add_argument("--seed", type=int, required=True)
        s.add_argument("--episodes", type=int, required=True)
        s.add_argument("--episode-time", type=int)
        s.add_argument("--out", required=True)
    sub.choices["train"].add_argument("--untrained", action="store_true")
    sub.choices["eval"].add_argument("--model-dir", required=True)
    sub.choices["eval"].add_argument("--model-num", type=int, required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("--eval", nargs="+", required=True)
    pr.add_argument("--n-boot", type=int, required=True)
    pr.add_argument("--n-perm", type=int, required=True)
    pr.add_argument("--out", required=True)
    a = p.parse_args(argv)

    if a.cmd == "probe":
        Path(a.out).write_text(json.dumps(_probe(a.eval, a.n_boot, a.n_perm), indent=2))
        return
    with open(a.config) as f:
        base = yaml.safe_load(f)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "train":
        result = train(out, base, a.seed, a.episodes, a.untrained, a.episode_time)
    else:
        result = evaluate(out, base, a.seed, Path(a.model_dir), a.model_num, a.episodes,
                          a.episode_time)
    result["config"] = str(a.config)
    (out / f"{a.cmd}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
