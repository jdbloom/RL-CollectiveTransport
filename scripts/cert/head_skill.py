"""Task 12: does the GSP-N head learn at offset 1000? Train, evaluate saved checkpoints, report.

Run from the repo root:  poetry run python -m scripts.cert.head_skill <train|eval|report> ...
"""
import argparse
import json
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rl_code"))

from scripts.cert.launch import launch  # noqa: E402
from scripts.cert.probe_dataset import OBS_DIM, gsp_label  # noqa: E402
from src.actor_layout import actor_input_layout  # noqa: E402

ARM = "GSP-N"
OFFSET = 1000
OVERRIDES = {"GSP_LEARNING_FREQUENCY": OFFSET}
EVAL_POINTS = (50, 100, 150, 200, 250, 290)
FINAL_POINT = 290
EVAL_EPISODES = 5
EVAL_SEED_STRIDE = 1000
EVAL_SEED_BASE = 100
N_SEEDS = 3
MIN_BEATING = 2
MIN_EPISODES = 2
BOOT_SEED = 1
TIMEOUT_PER_EPISODE_S = 3600
FAIL_MESSAGE = f"offset {OFFSET} starves the head"
GSP_SLOT = (OBS_DIM, OBS_DIM + 1)
HEAD_UPDATES = re.compile(r"GSP offset=(\d+) head_updates_per_episode=(\d+) attempts=(\d+)")
LEARN_STEPS = re.compile(r"steps: (\d+)")
POOL_META = ("arm", "episode_time", "config")
DIFFS = ("head_minus_const", "head_minus_persist")


def eval_seed(train_seed: int, k: int) -> int:
    return train_seed * EVAL_SEED_STRIDE + EVAL_SEED_BASE + k


def _config(base: dict, episode_time: int | None, trace: bool) -> dict:
    config = {**base, **OVERRIDES, "INSTRUMENT_TRACE": trace}
    if episode_time is not None:
        config["EPISODE_TIME"] = episode_time
    arm, _ = actor_input_layout(config, OBS_DIM, 1)
    if arm != ARM:
        raise ValueError(f"config selects arm {arm}, Task 12 needs {ARM}")
    return config


def head_updates(log_text: str, offset: int) -> list:
    lines = HEAD_UPDATES.findall(log_text)
    if not lines:
        raise RuntimeError("Main logged no 'GSP offset=... head_updates_per_episode=' line")
    if {int(o) for o, _, _ in lines} != {offset}:
        raise RuntimeError(f"logged GSP offset {sorted({o for o, _, _ in lines})} != {offset}")
    return [{"updates": int(u), "attempts": int(a)} for _, u, a in lines]


def _episode_files(trace_dir: Path):
    files = sorted(Path(trace_dir).glob("trace_ep*.npz"),
                   key=lambda p: int(p.stem.replace("trace_ep", "")))
    if not files:
        raise ValueError(f"no trace_ep*.npz files in {trace_dir}")
    return files


def _check_eval(tr: dict, name: str):
    if not tr["test_mode"].all():
        raise ValueError(f"{name}: act rows not in test mode")
    if set(tr["ablation_mode"].tolist()) != {"none"}:
        raise ValueError(f"{name}: prediction ablation {set(tr['ablation_mode'].tolist())}")
    slots = {tuple(s) for s in tr["gsp_slot"]}
    if slots != {GSP_SLOT}:
        raise ValueError(f"{name}: GSP slot {slots} != {GSP_SLOT}")
    if tr["gsp_pred"].ndim != 2 or tr["gsp_pred"].shape[1] != 1:
        raise ValueError(f"{name}: gsp_pred shape {tr['gsp_pred'].shape}, expected (n, 1)")
    seen = np.isfinite(tr["gsp_pred"][:, 0])
    if (tr["pred_noise"][seen] != 0).any():
        raise ValueError(f"{name}: nonzero prediction noise in eval")
    if not np.array_equal(tr["gsp_used"][seen], tr["gsp_pred"][seen]):
        raise ValueError(f"{name}: consumed prediction differs from the clean head output")


def _episode_rows(tr: dict, name: str):
    _check_eval(tr, name)
    theta = dict(zip(tr["env_step"].tolist(), tr["obj_heading"].tolist()))
    pred = {(int(s), int(i)): float(p[0])
            for s, i, p in zip(tr["step"], tr["robot"], tr["gsp_pred"])}
    n_robots = int(tr["robot"].max()) + 1
    rows, y_steps, spread = [], [], []
    for s in range(2, int(tr["step"].max()) + 1):
        for t in (s - 2, s - 1, s):
            if t not in theta:
                raise ValueError(f"{name}: act step {s} has no env row {t}")
        y = gsp_label(theta[s - 1], theta[s])
        persist = gsp_label(theta[s - 2], theta[s - 1])
        preds = []
        for i in range(n_robots):
            p = pred.get((s, i), float("nan"))
            if not np.isfinite(p):
                raise ValueError(f"{name}: no finite prediction at act step {s} robot {i}")
            preds.append(p)
            rows.append((p, y, persist))
        y_steps.append(y)
        spread.append(float(np.std(preds)))
    return rows, y_steps, spread


def head_dataset(trace_dirs) -> dict:
    """Act row s carries P_{s-1}, which predicts y_{s-1} = label(theta_{s-1} -> theta_s).
    Persistence is y_{s-2}; act step 1 (no prediction, no persistence) is dropped."""
    pred, y, persist, groups, y_steps, spread = [], [], [], [], [], []
    episode = 0
    for trace_dir in trace_dirs:
        for f in _episode_files(trace_dir):
            rows, ys, sp = _episode_rows(dict(np.load(f)), str(f))
            for p, label, q in rows:
                pred.append(p)
                y.append(label)
                persist.append(q)
                groups.append(episode)
            y_steps.extend(ys)
            spread.extend(sp)
            episode += 1
    return {"pred": np.asarray(pred, dtype=np.float64),
            "y": np.asarray(y, dtype=np.float64),
            "persist": np.asarray(persist, dtype=np.float64),
            "groups": np.asarray(groups, dtype=np.int64),
            "y_steps": np.asarray(y_steps, dtype=np.float64),
            "robot_spread": np.asarray(spread, dtype=np.float64)}


def _r2(sums, col):
    n, sy, syy = sums[..., 0], sums[..., 1], sums[..., 2]
    return 1.0 - sums[..., col] / (syy - sy * sy / n)


def head_skill_metrics(data: dict, n_boot: int) -> dict:
    y, groups = data["y"], data["groups"]
    episodes, idx = np.unique(groups, return_inverse=True)
    if episodes.size < MIN_EPISODES:
        raise ValueError(f"leave-one-episode-out needs >= {MIN_EPISODES} episodes, "
                         f"got {episodes.size}")
    n_ep = np.bincount(idx, minlength=episodes.size)
    sum_ep = np.bincount(idx, weights=y, minlength=episodes.size)
    const = ((sum_ep.sum() - sum_ep) / (n_ep.sum() - n_ep))[idx]
    cols = (np.ones_like(y), y, y * y, (y - data["pred"]) ** 2, (y - const) ** 2,
            (y - data["persist"]) ** 2)
    sums = np.stack([np.bincount(idx, weights=c, minlength=episodes.size) for c in cols], 1)
    total = sums.sum(0)
    r2 = {name: float(_r2(total, col)) for name, col in (("head", 3), ("const", 4),
                                                         ("persist", 5))}
    pick = np.random.default_rng(BOOT_SEED).integers(0, episodes.size,
                                                       size=(n_boot, episodes.size))
    boot = sums[pick].sum(1)
    out = {"r2_head": r2["head"], "r2_const": r2["const"], "r2_persist": r2["persist"],
           "n_rows": int(y.size), "n_episodes": int(episodes.size), "n_boot": int(n_boot)}
    for name, col in zip(DIFFS, (4, 5)):
        draws = _r2(boot, 3) - _r2(boot, col)
        lo, hi = np.percentile(draws, [2.5, 97.5]) if np.isfinite(draws).all() \
            else (float("nan"), float("nan"))
        out[name] = {"point": r2["head"] - r2[name.split("_")[-1]],
                     "ci_low": float(lo), "ci_high": float(hi)}
    out["saturated_frac"] = float(np.mean(np.abs(data["y_steps"]) >= 1.0))
    out["robot_spread_mean"] = float(np.mean(data["robot_spread"]))
    out["robot_identical_frac"] = float(np.mean(data["robot_spread"] == 0.0))
    return out


def point_status(metrics, n_crashed: int, n_episodes: int) -> dict:
    reasons = []
    if 10 * n_crashed > n_episodes:
        reasons.append(f"{n_crashed}/{n_episodes} eval episodes crashed (> 10%)")
    if metrics is None:
        reasons.append("no metrics")
    else:
        reasons += [f"non-finite {d}.{f}" for d in DIFFS for f in ("point", "ci_low")
                    if not np.isfinite(metrics[d][f])]
    return {"status": "INVALID" if reasons else "VALID", "reasons": reasons}


def verdict12(final: dict) -> dict:
    """final: {seed: {"metrics", "n_crashed", "n_episodes"}} at eval point 290."""
    if len(final) != N_SEEDS:
        raise ValueError(f"pre-registered verdict needs {N_SEEDS} seeds, got {len(final)}")
    seeds, flagged = {}, []
    for seed, point in sorted(final.items()):
        status = point_status(point["metrics"], point["n_crashed"], point["n_episodes"])
        beats = status["status"] == "VALID" and all(
            point["metrics"][d]["point"] > 0 and point["metrics"][d]["ci_low"] > 0
            for d in DIFFS)
        if status["status"] == "INVALID":
            flagged.append(str(seed))
        seeds[str(seed)] = {**status, "beats": bool(beats)}
    n_beating = sum(s["beats"] for s in seeds.values())
    passed = n_beating >= MIN_BEATING
    return {"verdict": "PASS" if passed else "FAIL", "n_beating": n_beating,
            "message": "" if passed else FAIL_MESSAGE, "flagged": flagged, "seeds": seeds}


def train(out: Path, base: dict, seed: int, episodes: int, episode_time: int | None) -> dict:
    config = _config(base, episode_time, False)
    start = time.monotonic()
    run = launch(out, config, episodes, seed, False, None, None, None, None,
                 episodes * TIMEOUT_PER_EPISODE_S)
    seconds = time.monotonic() - start
    if f"GSP ENGAGED arm={ARM}" not in run.log_text:
        raise RuntimeError(f"{run.run_dir}: Main did not log 'GSP ENGAGED arm={ARM}'")
    updates = head_updates(run.log_text, OFFSET)
    if len(updates) != episodes:
        raise RuntimeError(f"{run.run_dir}: {len(updates)} head-update lines for "
                           f"{episodes} episodes")
    printed = LEARN_STEPS.findall(run.log_text)
    if not printed:
        raise RuntimeError(f"{run.run_dir}: Main printed no learn step counter")
    per_ep = [u["updates"] for u in updates]
    return {"run_dir": run.run_dir.name, "seed": seed, "episodes": episodes,
            "episode_time": int(config["EPISODE_TIME"]), "offset": OFFSET,
            "actor_learn_steps": int(printed[-1]), "head_updates": updates,
            "head_updates_total": sum(per_ep),
            "head_updates_per_episode_mean": float(np.mean(per_ep)),
            "seconds": seconds, "seconds_per_episode": seconds / episodes}


def evaluate(out: Path, base: dict, seed: int, model_dir: Path, model_num: int,
             n_episodes: int, episode_time: int | None) -> dict:
    config = _config(base, episode_time, True)
    trace_dirs, errors, seconds = [], [], []
    for k in range(n_episodes):
        start = time.monotonic()
        try:
            run = launch(out, config, 1, eval_seed(seed, k), True, model_num, model_dir,
                         None, None, TIMEOUT_PER_EPISODE_S)
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            errors.append({"episode": k, "seed": eval_seed(seed, k),
                           "error": "".join(traceback.format_exception_only(exc))[-2000:]})
            print(f"EVAL CRASHED episode={k} seed={eval_seed(seed, k)}: {exc}"[:500],
                  file=sys.stderr)
            continue
        if not run.trace or not run.trace["test_mode"].all():
            raise RuntimeError(f"{run.run_dir}: no test-mode trace from a finished run")
        seconds.append(time.monotonic() - start)
        trace_dirs.append(str((run.run_dir / "trace").relative_to(out)))
    return {"arm": ARM, "seed": seed, "model_dir": str(model_dir), "model_num": model_num,
            "episode_time": int(config["EPISODE_TIME"]), "n_episodes": n_episodes,
            "n_crashed": len(errors), "errors": errors, "trace_dirs": trace_dirs,
            "seconds_per_episode": seconds}


def report(eval_dirs, train_dirs, n_boot: int) -> dict:
    summaries = [(Path(d), json.loads((Path(d) / "eval.json").read_text())) for d in eval_dirs]
    for field in POOL_META:
        values = {json.dumps(s[field]) for _, s in summaries}
        if len(values) != 1:
            raise ValueError(f"eval runs disagree on {field}: {sorted(values)}")
    curves, seen = {}, set()
    for d, s in sorted(summaries, key=lambda x: (x[1]["seed"], x[1]["model_num"])):
        key = (s["seed"], s["model_num"])
        if key in seen:
            raise ValueError(f"duplicate eval point seed={key[0]} model_num={key[1]}")
        seen.add(key)
        metrics = None
        if s["n_crashed"] == 0:
            metrics = head_skill_metrics(head_dataset([d / t for t in s["trace_dirs"]]), n_boot)
        curves.setdefault(str(s["seed"]), []).append({
            "model_num": s["model_num"], "n_crashed": s["n_crashed"],
            "n_episodes": s["n_episodes"], "metrics": metrics,
            "status": point_status(metrics, s["n_crashed"], s["n_episodes"]),
            "eval_dir": str(d)})
    final = {}
    for seed, points in curves.items():
        at = [p for p in points if p["model_num"] == FINAL_POINT]
        final[seed] = at[0] if at else {"metrics": None, "n_crashed": 0, "n_episodes": 0}
    if len(final) == N_SEEDS:
        result = verdict12(final)
    else:
        result = {"verdict": "NOT_EVALUATED",
                  "reason": f"pre-registered verdict needs {N_SEEDS} seeds, got {len(final)}"}
    trains = [json.loads((Path(d) / "train.json").read_text()) for d in train_dirs]
    return {"arm": ARM, "offset": OFFSET, "final_point": FINAL_POINT,
            **{f: summaries[0][1][f] for f in POOL_META},
            "curves": curves, "verdict": result,
            "head_updates": {str(t["seed"]): {
                "per_episode_mean": t["head_updates_per_episode_mean"],
                "total": t["head_updates_total"], "episodes": t["episodes"],
                "episode_time": t["episode_time"],
                "actor_learn_steps": t["actor_learn_steps"]} for t in trains}}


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
    sub.choices["eval"].add_argument("--model-dir", required=True)
    sub.choices["eval"].add_argument("--model-num", type=int, required=True)
    rp = sub.add_parser("report")
    rp.add_argument("--eval", nargs="+", required=True)
    rp.add_argument("--train", nargs="*", default=[])
    rp.add_argument("--n-boot", type=int, required=True)
    rp.add_argument("--out", required=True)
    a = p.parse_args(argv)

    if a.cmd == "report":
        if a.n_boot < 1000:
            raise ValueError(f"pre-registered bootstrap needs >= 1000 draws, got {a.n_boot}")
        Path(a.out).write_text(json.dumps(report(a.eval, a.train, a.n_boot), indent=2))
        return
    with open(a.config) as f:
        base = yaml.safe_load(f)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "train":
        result = train(out, base, a.seed, a.episodes, a.episode_time)
    else:
        result = evaluate(out, base, a.seed, Path(a.model_dir), a.model_num, a.episodes,
                          a.episode_time)
    result["config"] = str(a.config)
    (out / f"{a.cmd}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
