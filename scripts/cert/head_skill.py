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

import h5py
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rl_code"))

from scripts.cert.launch import launch  # noqa: E402
from scripts.cert.probe_dataset import OBS_DIM, dump_strict_json, gsp_label  # noqa: E402
from src.act_as_train import train_end_epsilon, train_h5_path  # noqa: E402
from src.actor_weight_avg import (  # noqa: E402
    AVG_INFIX, H5_UPDATES, KEY as AVG_KEY, TEST_KEY as AVG_TEST_KEY, check_decays, check_tag,
    decay_tag)
from src.actor_layout import actor_input_layout  # noqa: E402
from src.instrument_trace import checkpoint_digest  # noqa: E402
from src.pred_ablation import HISTORY_MODES  # noqa: E402
from src.vote_checkpoints import KEY as VOTE_KEY, vote_model_nums  # noqa: E402

ARM = "GSP-N"
OFFSET = 1000
EVAL_POINTS = (50, 100, 150, 200, 250, 290)
FINAL_POINT = 290
EVAL_EPISODES = 5
EVAL_SEED_STRIDE = 1000
EVAL_SEED_BASE = 100
SEEDS = (2000, 2001, 2002)
TRAIN_EPISODES = 300
MIN_BOOT = 1000
MIN_BEATING = 2
MIN_EPISODES = 2
BOOT_SEED = 1
TIMEOUT_PER_EPISODE_S = 3600
PERSIST_MARGIN = 0.1
DESIGN_EPISODE_TIME = 4500
PRIMARY_LABEL = "primary (pre-registered): head beats constant-mean AND persistence"
SECONDARY_LABEL = ("secondary (added before trained data; persistence R\u00b2\u22480.98 makes "
                   "primary uninformative)")
PRE_REGISTERED = "PRE-REGISTERED"
NOT_PRE_REGISTERED = "NOT PRE-REGISTERED"
STATS_SUFFIX = "_feature_stats.npz"
HEAD_PREFIX = "actor_"
GSP_SLOT = (OBS_DIM, OBS_DIM + 1)
HEAD_UPDATES = re.compile(r"GSP offset=(\d+) head_updates_per_episode=(\d+) attempts=(\d+)")
ABLATE_KEY = "GSP_EVAL_ABLATE_PRED"
ABLATE_WARMUP_KEY = "GSP_EVAL_FEATURE_STATS_WARMUP_EPISODES"
ABLATE_MODES = ("zero", "time_shuffle", "frozen_mean", "swap")
ABLATE_EMPTY_STEPS = 2
ABLATE_ENGAGED = re.compile(r"GSP_EVAL_ABLATE_PRED = (\S+) \(")
ABLATE_FAILURE = re.compile(r"^(ValueError|RuntimeError): (?:.*GSP_EVAL_ABLATE_PRED|swap needs)",
                            re.MULTILINE)
ACT_ENGAGED = re.compile(r"TEST_ACT_AS_TRAIN ENGAGED .*?\bepsilon=(\S+)")
ACT_EPSILON = 0.01
ACT_CLAMP = 1.0
ACT_NOISE_STD = (0.08, 0.12)
VOTE_ENGAGED = re.compile(r"TEST_VOTE_MODEL_NUMS ENGAGED nums=\[([^\]]*)\] head=(\d+) "
                          r"digests=(\S+)")
VOTE_ACTOR = "DDQN"
VOTE_FAILURE = re.compile(r"^(ValueError|FileNotFoundError|RuntimeError): "
                          r"TEST_VOTE_MODEL_NUMS(?! ENGAGED)[ :]", re.MULTILINE)
AVG_ENGAGED = re.compile(r"TEST_ACTOR_AVG_TAG ENGAGED tag=(\S+) digest=(\S+) raw_digest=(\S+)")
AVG_FAILURE = re.compile(r"^(ValueError|FileNotFoundError|RuntimeError): "
                         r"TEST_ACTOR_AVG_TAG(?! ENGAGED)[ :]", re.MULTILINE)
AVG_DECAYS_ENGAGED = re.compile(r"ACTOR_WEIGHT_AVG_DECAYS ENGAGED decays=\[([^\]]*)\]")
LEARN_STEPS = re.compile(r"^Agent \d+ reward \S+ epsilon:\S+ steps: (\d+)$", re.MULTILINE)
POOL_META = ("arm", "episode_time", "config")
DIFFS = ("head_minus_const", "head_minus_persist")


def fail_message(offset: int) -> str:
    return f"offset {offset} starves the head"


def eval_seed(train_seed: int, k: int) -> int:
    return train_seed * EVAL_SEED_STRIDE + EVAL_SEED_BASE + k


def _config(base: dict, episode_time: int | None, trace: bool, offset: int,
            act_as_train: bool = False, vote_nums=None, avg_decays=None,
            avg_tag=None, ablate_pred=None) -> dict:
    config = {**base, "GSP_LEARNING_FREQUENCY": offset, "INSTRUMENT_TRACE": trace}
    if ablate_pred is not None:
        config[ABLATE_KEY] = ablate_pred
    if act_as_train:
        config["TEST_ACT_AS_TRAIN"] = True
    if vote_nums is not None:
        config[VOTE_KEY] = list(vote_nums)
    if avg_decays is not None:
        config[AVG_KEY] = list(avg_decays)
    if avg_tag is not None:
        config[AVG_TEST_KEY] = avg_tag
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


def _check_ablated_trace(tr: dict, name: str, mode: str):
    """Returns (n_differing, n_plain): finite-prediction rows labelled with the plain mode, and
    those whose consumed value differs from the clean head output.

    Main records 'none' for burn-in episodes (< GSP_EVAL_FEATURE_STATS_WARMUP_EPISODES). For
    history modes the label is '<mode>_empty' while the episode's prediction history is empty
    (Main.py:1123 initial mode, :851-855 applied_mode before append): act step 1 (no prediction
    yet) and act step 2 (first ablation call), and the consumed value there is the zero init."""
    empty = f"{mode}_empty" if mode in HISTORY_MODES else None
    steps = tr["step"]
    first = int(steps.min())
    window = steps < first + ABLATE_EMPTY_STEPS
    seen = np.isfinite(tr["gsp_pred"][:, 0])
    modes = tr["ablation_mode"]
    for m, step in zip(modes.tolist(), steps.tolist()):
        if m != mode and not (m == empty and step < first + ABLATE_EMPTY_STEPS):
            raise ValueError(f"{name}: ablation_mode {m!r} at act step {step}, expected "
                             f"{mode!r}")
    if not seen.any():
        raise ValueError(f"{name}: no rows with a prediction")
    if mode == "zero" and (tr["gsp_used"][seen] != 0).any():
        raise ValueError(f"{name}: consumed prediction not exactly 0 under ablation zero")
    if empty is not None:
        early = seen & window
        if not (modes[early] == empty).all():
            raise ValueError(f"{name}: act row with a prediction inside the empty-history "
                             f"window is not labelled {empty!r}")
        if not (tr["gsp_used"][early] == 0).all():
            raise ValueError(f"{name}: consumed prediction not exactly 0 in the empty-history "
                             f"window of ablation {mode}")
        if not early.any() and int(steps.max()) - first + 1 >= ABLATE_EMPTY_STEPS:
            raise ValueError(f"{name}: no empty-history row with a prediction under ablation "
                             f"{mode}")
    plain = seen & (modes == mode)
    if not plain.any():
        raise ValueError(f"{name}: no plain-mode rows with a prediction under ablation {mode}")
    n_diff = int((tr["gsp_used"][plain] != tr["gsp_pred"][plain]).sum())
    if n_diff == 0:
        raise ValueError(f"{name}: ablation {mode} left the consumed prediction equal to the "
                         "clean head output on every row")
    return n_diff, int(plain.sum())


def _check_eval(tr: dict, name: str, act_as_train: bool = False, ablate=None):
    if not tr["test_mode"].all():
        raise ValueError(f"{name}: act rows not in test mode")
    if ablate is None and set(tr["ablation_mode"].tolist()) != {"none"}:
        raise ValueError(f"{name}: prediction ablation {set(tr['ablation_mode'].tolist())}")
    slots = {tuple(s) for s in tr["gsp_slot"]}
    if slots != {GSP_SLOT}:
        raise ValueError(f"{name}: GSP slot {slots} != {GSP_SLOT}")
    if tr["gsp_pred"].ndim != 2 or tr["gsp_pred"].shape[1] != 1:
        raise ValueError(f"{name}: gsp_pred shape {tr['gsp_pred'].shape}, expected (n, 1)")
    seen = np.isfinite(tr["gsp_pred"][:, 0])
    if ablate is not None:
        if (tr["pred_noise"][seen] != 0).any():
            raise ValueError(f"{name}: nonzero prediction noise in eval")
        _check_ablated_trace(tr, name, ablate)
        return
    if act_as_train:
        if not (tr["pred_noise"][seen] != 0).any():
            raise ValueError(f"{name}: act-as-train eval has no prediction noise")
        if not np.allclose(tr["gsp_used"][seen], tr["gsp_pred"][seen] + tr["pred_noise"][seen],
                           rtol=0.0, atol=1e-9):
            raise ValueError(f"{name}: consumed prediction != clean head output + noise")
        if not (tr["actor_action"] != tr["actor_greedy"]).any():
            raise ValueError(f"{name}: act-as-train eval actor never explored "
                             "(actor_action == actor_greedy on every row)")
        inside = seen & (np.abs(tr["gsp_used"][:, 0]) < ACT_CLAMP)
        if not inside.any():
            raise ValueError(f"{name}: act-as-train eval has no unclamped prediction rows")
        std = float(np.std(tr["pred_noise"][inside, 0]))
        if not ACT_NOISE_STD[0] <= std <= ACT_NOISE_STD[1]:
            raise ValueError(f"{name}: act-as-train prediction noise std {std} outside "
                             f"{list(ACT_NOISE_STD)}")
        return
    if (tr["pred_noise"][seen] != 0).any():
        raise ValueError(f"{name}: nonzero prediction noise in eval")
    if not np.array_equal(tr["gsp_used"][seen], tr["gsp_pred"][seen]):
        raise ValueError(f"{name}: consumed prediction differs from the clean head output")


def _unique_map(keys, values, what: str, name: str) -> dict:
    out = dict(zip(keys, values))
    if len(out) != len(keys):
        raise ValueError(f"{name}: duplicate {what} rows")
    return out


def _episode_rows(tr: dict, name: str, episode_time: int, act_as_train: bool = False,
                  ablate=None):
    _check_eval(tr, name, act_as_train, ablate)
    if tr["env_step"].size == 0:
        raise ValueError(f"{name}: no env rows")
    theta = _unique_map(tr["env_step"].tolist(), tr["obj_heading"].tolist(), "env_step", name)
    pred = _unique_map([(int(s), int(i)) for s, i in zip(tr["step"], tr["robot"])],
                       [float(p[0]) for p in tr["gsp_pred"]], "(step, robot) act", name)
    n_robots = int(tr["robot"].max()) + 1
    last = int(tr["step"].max())
    if last > episode_time:
        raise ValueError(f"{name}: act step {last} > EPISODE_TIME {episode_time}")
    if max(theta) != last:
        raise ValueError(f"{name}: last env row {max(theta)} != last act step {last}")
    if last < episode_time:
        print(f"EARLY END {name}: last act step {last} < EPISODE_TIME {episode_time}; "
              f"final transition kept (Main records env row {last} before the loop exits)",
              file=sys.stderr)
    rows, y_steps, spread = [], [], []
    for s in range(2, last + 1):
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
    return rows, y_steps, spread, last


def head_dataset(trace_dirs, episode_time: int, act_as_train: bool = False,
                 ablate=None) -> dict:
    """Act row s carries P_{s-1}, which predicts y_{s-1} = label(theta_{s-1} -> theta_s).
    Persistence is y_{s-2}; act step 1 (no prediction, no persistence) is dropped."""
    pred, y, persist, groups, y_steps, spread, lengths = [], [], [], [], [], [], []
    episode = 0
    for trace_dir in trace_dirs:
        for f in _episode_files(trace_dir):
            rows, ys, sp, last = _episode_rows(dict(np.load(f)), str(f), episode_time,
                                               act_as_train, ablate)
            for p, label, q in rows:
                pred.append(p)
                y.append(label)
                persist.append(q)
                groups.append(episode)
            y_steps.extend(ys)
            spread.extend(sp)
            lengths.append(last)
            episode += 1
    return {"pred": np.asarray(pred, dtype=np.float64),
            "y": np.asarray(y, dtype=np.float64),
            "persist": np.asarray(persist, dtype=np.float64),
            "groups": np.asarray(groups, dtype=np.int64),
            "y_steps": np.asarray(y_steps, dtype=np.float64),
            "robot_spread": np.asarray(spread, dtype=np.float64),
            "episode_len": np.asarray(lengths, dtype=np.int64),
            "episode_time": int(episode_time)}


def _r2(sums, col):
    n, sy, syy = sums[..., 0], sums[..., 1], sums[..., 2]
    return 1.0 - sums[..., col] / (syy - sy * sy / n)


def head_skill_metrics(data: dict, n_boot: int) -> dict:
    """Bootstrap resamples whole episodes with each episode's LOEO constant held fixed: the
    constant is a held-out prediction like the head's, and the CI is over evaluation episodes,
    not over refits."""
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
    label_std, pred_std = float(np.std(y)), float(np.std(data["pred"]))
    out["label_std"] = label_std
    out["pred_std"] = pred_std
    out["pred_label_corr"] = None if label_std == 0 or pred_std == 0 \
        else float(np.corrcoef(data["pred"], y)[0, 1])
    out["saturated_frac"] = float(np.mean(np.abs(data["y_steps"]) >= 1.0))
    out["robot_spread_mean"] = float(np.mean(data["robot_spread"]))
    out["robot_identical_frac"] = float(np.mean(data["robot_spread"] == 0.0))
    out["n_early_end"] = int(np.sum(data["episode_len"] < data["episode_time"]))
    return out


def point_status(metrics, n_crashed: int, n_episodes: int) -> dict:
    reasons = []
    if 10 * n_crashed > n_episodes:
        reasons.append(f"{n_crashed}/{n_episodes} eval episodes crashed (> 10%)")
    if metrics is None:
        reasons.append("no metrics")
    else:
        reasons += [f"non-finite {d}.{f}" for d in DIFFS for f in ("point", "ci_low")
                    if metrics[d][f] is None or not np.isfinite(metrics[d][f])]
    return {"status": "INVALID" if reasons else "VALID", "reasons": reasons}


def _verdict(final: dict, diffs, label: str, fail_message: str, design: bool) -> dict:
    """final: {seed: {"metrics", "n_crashed", "n_episodes"}} at eval point 290."""
    given = sorted(int(seed) for seed in final)
    if design and given != list(SEEDS):
        raise ValueError(f"pre-registered verdict needs seeds {list(SEEDS)}, got {given}")
    seeds, flagged = {}, []
    for seed, point in sorted(final.items(), key=lambda x: int(x[0])):
        status = point_status(point["metrics"], point["n_crashed"], point["n_episodes"])
        beats = status["status"] == "VALID" and all(
            point["metrics"][d]["point"] > 0 and point["metrics"][d]["ci_low"] > 0
            for d in diffs)
        if status["status"] == "INVALID":
            flagged.append(str(seed))
        seeds[str(seed)] = {**status, "beats": bool(beats)}
    n_beating = sum(s["beats"] for s in seeds.values())
    if not design:
        verdict, message = NOT_PRE_REGISTERED, "design check off: no verdict"
    elif n_beating >= MIN_BEATING:
        verdict, message = "PASS", ""
    else:
        verdict, message = "FAIL", fail_message
    return {"label": label, "verdict": verdict, "n_beating": n_beating, "message": message,
            "flagged": flagged, "seeds": seeds}


def _primary_fail_message(final: dict, seeds: dict) -> str:
    parts, by_construction = [], []
    for seed, point in sorted(final.items(), key=lambda x: int(x[0])):
        if seeds[str(seed)]["status"] != "VALID":
            parts.append(f"{seed}: no valid point {FINAL_POINT}")
            continue
        head, persist = point["metrics"]["r2_head"], point["metrics"]["r2_persist"]
        parts.append(f"{seed}: persistence R\u00b2 {persist:.3f} vs head R\u00b2 {head:.3f}")
        if not seeds[str(seed)]["beats"]:
            by_construction.append(persist >= head + PERSIST_MARGIN)
    detail = "; ".join(parts)
    all_valid = all(seeds[str(seed)]["status"] == "VALID" for seed in final)
    if all_valid and by_construction and all(by_construction):
        return (f"FAIL expected by construction: persistence is an oracle the robots never "
                f"observe and its measured R\u00b2 is >= head R\u00b2 + {PERSIST_MARGIN} on every "
                f"failing seed ({detail}); see secondary for whether the head learns")
    return f"FAIL: {detail}"


def verdict12(final: dict, design: bool = True) -> dict:
    v = _verdict(final, DIFFS, PRIMARY_LABEL, "", design)
    if v["verdict"] == "FAIL":
        v["message"] = _primary_fail_message(final, v["seeds"])
    return v


def verdict12_secondary(final: dict, design: bool = True, offset: int = OFFSET) -> dict:
    return _verdict(final, ("head_minus_const",), SECONDARY_LABEL, fail_message(offset), design)


def train(out: Path, base: dict, seed: int, episodes: int, episode_time: int | None,
          offset: int = OFFSET, actor_avg_decays=None) -> dict:
    config = _config(base, episode_time, False, offset, avg_decays=actor_avg_decays)
    start = time.monotonic()
    run = launch(out, config, episodes, seed, False, None, None, None, None,
                 episodes * TIMEOUT_PER_EPISODE_S)
    seconds = time.monotonic() - start
    if f"GSP ENGAGED arm={ARM}" not in run.log_text:
        raise RuntimeError(f"{run.run_dir}: Main did not log 'GSP ENGAGED arm={ARM}'")
    updates = head_updates(run.log_text, offset)
    if len(updates) != episodes:
        raise RuntimeError(f"{run.run_dir}: {len(updates)} head-update lines for "
                           f"{episodes} episodes")
    printed = LEARN_STEPS.findall(run.log_text)
    if not printed:
        raise RuntimeError(f"{run.run_dir}: Main printed no learn step counter")
    if actor_avg_decays is not None:
        logged = [[float(x) for x in m.split(",")]
                  for m in AVG_DECAYS_ENGAGED.findall(run.log_text)]
        if logged != [list(actor_avg_decays)]:
            raise RuntimeError(f"{run.run_dir}: ACTOR_WEIGHT_AVG_DECAYS ENGAGED lines {logged} != "
                               f"[{list(actor_avg_decays)}]")
        avg_updates = _check_avg_outputs(run, actor_avg_decays)
    per_ep = [u["updates"] for u in updates]
    return {"run_dir": run.run_dir.name, "seed": seed, "episodes": episodes,
            "episode_time": int(config["EPISODE_TIME"]), "offset": offset,
            "actor_learn_steps": int(printed[-1]), "head_updates": updates,
            "head_updates_total": sum(per_ep),
            "head_updates_per_episode_mean": float(np.mean(per_ep)),
            "seconds": seconds, "seconds_per_episode": seconds / episodes,
            **({"actor_avg_decays": list(actor_avg_decays), "actor_avg_updates": avg_updates}
               if actor_avg_decays is not None else {})}


def _check_avg_outputs(run, decays) -> int:
    """Every raw Episode_<k>_DDQN has its averaged copy per decay, and the run h5 recorded a
    positive average-update count. Returns the count."""
    raws = sorted(Path(run.model_dir).glob(f"Episode_*_{VOTE_ACTOR}"))
    if not raws:
        raise RuntimeError(f"{run.model_dir}: no raw actor checkpoint Episode_*_{VOTE_ACTOR}")
    missing = [f"{p.name}{AVG_INFIX}{decay_tag(d)}" for p in raws for d in decays
               if not Path(f"{p}{AVG_INFIX}{decay_tag(d)}").is_file()]
    if missing:
        raise RuntimeError(f"{run.model_dir}: averaged actor checkpoints missing: {missing}")
    with h5py.File(run.h5_path, "r") as f:
        if H5_UPDATES not in f.attrs:
            raise RuntimeError(f"{run.h5_path}: no {H5_UPDATES} attr")
        updates = int(f.attrs[H5_UPDATES])
    if updates <= 0:
        raise RuntimeError(f"{run.h5_path}: {H5_UPDATES} {updates} is not above 0")
    return updates


def _train_seed(model_dir: Path) -> int:
    cfg = Path(model_dir).parent / "agent_config.yml"
    if not cfg.exists():
        raise ValueError(f"no train run metadata {cfg}")
    meta = yaml.safe_load(cfg.read_text())
    if meta["TEST"] is not False:
        raise ValueError(f"{cfg}: not a training run (TEST={meta['TEST']!r})")
    return int(meta["SEED"])


def checkpoint_digests(model_dir: Path, model_num: int, avg_tag=None):
    """Digest of the networks Main acts with: the raw checkpoint files, with the actor replaced
    by its averaged copy when avg_tag is given. Averaged files are never part of a checkpoint."""
    prefix = f"Episode_{model_num}_"
    files = sorted(p for p in Path(model_dir).glob(prefix + "*")
                   if not p.name.endswith(STATS_SUFFIX) and AVG_INFIX not in p.name)
    if not files:
        raise ValueError(f"no checkpoint {prefix}* in {model_dir}")
    heads = [p for p in files if p.name[len(prefix):].startswith(HEAD_PREFIX)]
    if len(heads) != 1:
        raise ValueError(f"expected one GSP head file {prefix}{HEAD_PREFIX}* in {model_dir}, "
                         f"got {[p.name for p in heads]}")
    sds = {p.name[len(prefix):]: torch.load(p, map_location="cpu") for p in files}
    if avg_tag is not None:
        sds[VOTE_ACTOR] = torch.load(_avg_path(model_dir, model_num, avg_tag), map_location="cpu")
    full = checkpoint_digest(sds)
    head = checkpoint_digest({"actor": torch.load(heads[0], map_location="cpu")})
    return full, head


def _check_provenance(run, full: str, head: str):
    weights = set(run.trace["weights_digest"].tolist())
    if weights != {full}:
        raise ValueError(f"{run.run_dir}: trace weights digest {weights} != checkpoint {full}")
    heads = set(run.trace["gsp_head_digest"].tolist())
    if heads != {head}:
        raise ValueError(f"{run.run_dir}: trace GSP head digest {heads} != checkpoint head "
                         f"{head}")


def vote_digests(model_dir: Path, nums, model_num: int) -> dict:
    if max(nums) != model_num:
        raise ValueError(f"vote checkpoints {nums}: max {max(nums)} != model_num {model_num}")
    digests = {}
    for k in nums:
        path = Path(model_dir) / f"Episode_{k}_{VOTE_ACTOR}"
        if not path.is_file():
            raise ValueError(f"no vote actor checkpoint {path}")
        digests[k] = checkpoint_digest({VOTE_ACTOR: torch.load(path, map_location="cpu")})
    if len(set(digests.values())) != len(digests):
        raise ValueError(f"vote checkpoints {nums} include identical actor weights")
    return digests


def _avg_path(model_dir: Path, model_num: int, tag: str) -> Path:
    return Path(model_dir) / f"Episode_{model_num}_{VOTE_ACTOR}{AVG_INFIX}{tag}"


def avg_digests(model_dir: Path, model_num: int, tag: str):
    raw_path = Path(model_dir) / f"Episode_{model_num}_{VOTE_ACTOR}"
    path = _avg_path(model_dir, model_num, tag)
    if not path.is_file():
        raise ValueError(f"no averaged actor checkpoint {path}")
    avg = checkpoint_digest({VOTE_ACTOR: torch.load(path, map_location="cpu")})
    raw = checkpoint_digest({VOTE_ACTOR: torch.load(raw_path, map_location="cpu")})
    if avg == raw:
        raise ValueError(f"{path} has the same weights as the raw checkpoint {raw_path}")
    return avg, raw


def episode_success(h5_path) -> bool:
    """Main's per-episode h5 attr `success` (any step with reached_goal), counted as a failure
    when the obstacle-contact rule logically terminated the episode (contact_terminated)."""
    with h5py.File(h5_path, "r") as f:
        groups = [k for k in f if k.startswith("episode_")]
        if len(groups) != 1:
            raise ValueError(f"{h5_path}: expected exactly one episode group, got {groups}")
        attrs = f[groups[0]].attrs
        if "success" not in attrs:
            raise ValueError(f"{h5_path}/{groups[0]}: no 'success' attr")
        return bool(attrs["success"]) and not bool(attrs.get("contact_terminated", False))


def evaluate(out: Path, base: dict, seed: int, model_dir: Path, model_num: int,
             n_episodes: int, episode_time: int | None, offset: int = OFFSET,
             act_as_train: bool = False, first_episode_index: int = 0,
             vote_model_nums=None, actor_avg_tag=None, ablate_pred=None) -> dict:
    if ablate_pred is not None:
        if ablate_pred not in ABLATE_MODES:
            raise ValueError(f"ablate_pred {ablate_pred!r} not in {ABLATE_MODES}")
        if act_as_train:
            raise ValueError("ablate_pred cannot be combined with act_as_train")
        warmup = base.get(ABLATE_WARMUP_KEY)
        if warmup is not None and int(warmup) > 0:
            raise ValueError(f"{ABLATE_WARMUP_KEY}={warmup}: every one-episode eval launch is "
                             "burn-in, Main would record ablation_mode none")
    if act_as_train and vote_model_nums is not None:
        raise ValueError("vote_model_nums cannot be combined with act_as_train")
    if actor_avg_tag is not None and (act_as_train or vote_model_nums is not None):
        raise ValueError("actor_avg_tag cannot be combined with act_as_train or vote_model_nums")
    config = _config(base, episode_time, True, offset, act_as_train, vote_model_nums,
                     avg_tag=actor_avg_tag, ablate_pred=ablate_pred)
    train_seed = _train_seed(model_dir)
    if train_seed != seed:
        raise ValueError(f"{model_dir}: train seed {train_seed} != --seed {seed}")
    avgs = None
    if actor_avg_tag is not None:
        avgs = avg_digests(model_dir, model_num, actor_avg_tag)
    full, head = checkpoint_digests(model_dir, model_num, actor_avg_tag)
    if act_as_train:
        train_end_epsilon(train_h5_path(str(Path(model_dir) / f"Episode_{model_num}")),
                          model_num, ACT_EPSILON)
    votes = None
    if vote_model_nums is not None:
        votes = vote_digests(model_dir, vote_model_nums, model_num)
    trace_dirs, eval_seeds, errors, seconds, success = [], [], [], [], []
    n_rows = n_disagree = top_sum = diff_rows = plain_rows = 0
    for k in range(first_episode_index, first_episode_index + n_episodes):
        start = time.monotonic()
        try:
            run = launch(out, config, 1, eval_seed(seed, k), True, model_num, model_dir,
                         None, None, TIMEOUT_PER_EPISODE_S)
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            if act_as_train and "TEST_ACT_AS_TRAIN" in str(exc):
                raise
            if votes is not None and VOTE_FAILURE.search(str(exc)):
                raise
            if avgs is not None and AVG_FAILURE.search(str(exc)):
                raise
            if ablate_pred is not None and ABLATE_FAILURE.search(str(exc)):
                raise
            errors.append({"episode": k, "seed": eval_seed(seed, k),
                           "error": "".join(traceback.format_exception_only(exc))[-2000:]})
            print(f"EVAL CRASHED episode={k} seed={eval_seed(seed, k)}: {exc}"[:500],
                  file=sys.stderr)
            continue
        if not run.trace or not run.trace["test_mode"].all():
            raise RuntimeError(f"{run.run_dir}: no test-mode trace from a finished run")
        _check_provenance(run, full, head)
        if act_as_train:
            _check_act_engaged(run)
        if votes is not None:
            _check_vote_engaged(run, vote_model_nums, model_num, votes)
            n_rows += run.trace["actor_action"].size
            n_disagree += int(np.sum(run.trace["actor_action"] != run.trace["actor_greedy"]))
            top_sum += int(np.sum(run.trace["vote_top_count"]))
        if avgs is not None:
            _check_avg_engaged(run, actor_avg_tag, *avgs)
        if ablate_pred is not None:
            n_diff, n_plain = _check_ablate_engaged(run, ablate_pred)
            diff_rows += n_diff
            plain_rows += n_plain
        success.append(episode_success(run.h5_path))
        seconds.append(time.monotonic() - start)
        trace_dirs.append(str((run.run_dir / "trace").relative_to(out)))
        eval_seeds.append(eval_seed(seed, k))
    return {"arm": ARM, "seed": seed, "train_seed": train_seed, "model_dir": str(model_dir),
            "model_num": model_num, "checkpoint_digest": full, "checkpoint_head_digest": head,
            "episode_time": int(config["EPISODE_TIME"]), "offset": offset,
            "n_episodes": n_episodes,
            "n_crashed": len(errors), "errors": errors, "trace_dirs": trace_dirs,
            "eval_seeds": eval_seeds, "episode_success": success,
            "seconds_per_episode": seconds,
            **({"act_as_train": True} if act_as_train else {}),
            **({"vote_model_nums": list(vote_model_nums),
                "vote_digests": {str(k): d for k, d in votes.items()},
                "vote_disagree_frac": n_disagree / n_rows if n_rows else None,
                "vote_top_count_mean": top_sum / n_rows if n_rows else None}
               if votes is not None else {}),
            "ablate_pred": ablate_pred,
            "ablate_diff_fraction": diff_rows / plain_rows if plain_rows else None,
            **({"actor_avg_tag": actor_avg_tag, "actor_avg_digest": avgs[0],
                "actor_avg_raw_digest": avgs[1]} if avgs is not None else {}),
            **({"first_episode_index": first_episode_index} if first_episode_index else {})}


def _check_act_engaged(run):
    found = ACT_ENGAGED.findall(run.log_text)
    if not found:
        raise RuntimeError(f"{run.run_dir}: no 'TEST_ACT_AS_TRAIN ENGAGED' line in the run log")
    for value in found:
        if float(value) != ACT_EPSILON:
            raise RuntimeError(f"{run.run_dir}: TEST_ACT_AS_TRAIN ENGAGED epsilon {value} != "
                               f"{ACT_EPSILON}")


def _check_vote_engaged(run, nums, model_num: int, digests: dict):
    found = VOTE_ENGAGED.findall(run.log_text)
    if not found:
        raise RuntimeError(f"{run.run_dir}: no 'TEST_VOTE_MODEL_NUMS ENGAGED' line in the run log")
    for listed, head, logged in found:
        got = [int(x) for x in listed.split(",")]
        if got != list(nums):
            raise RuntimeError(f"{run.run_dir}: ENGAGED nums {got} != {list(nums)}")
        if int(head) != model_num:
            raise RuntimeError(f"{run.run_dir}: ENGAGED head {head} != {model_num}")
        pairs = dict(kv.split(":") for kv in logged.split(","))
        if {int(k): d for k, d in pairs.items()} != digests:
            raise RuntimeError(f"{run.run_dir}: ENGAGED actor digests differ from the "
                               "checkpoint files")
    if "vote_top_count" not in run.trace:
        raise RuntimeError(f"{run.run_dir}: vote run trace has no vote_top_count")


def _check_avg_engaged(run, tag: str, avg: str, raw: str):
    found = AVG_ENGAGED.findall(run.log_text)
    if not found:
        raise RuntimeError(f"{run.run_dir}: no 'TEST_ACTOR_AVG_TAG ENGAGED' line in the run log")
    for got_tag, got_avg, got_raw in found:
        if got_tag != tag:
            raise RuntimeError(f"{run.run_dir}: ENGAGED tag {got_tag} != {tag}")
        if got_avg != avg:
            raise RuntimeError(f"{run.run_dir}: ENGAGED digest {got_avg} != averaged file {avg}")
        if got_raw != raw:
            raise RuntimeError(f"{run.run_dir}: ENGAGED raw_digest {got_raw} != raw file {raw}")


def _check_ablate_engaged(run, mode: str):
    found = ABLATE_ENGAGED.findall(run.log_text)
    if not found:
        raise RuntimeError(f"{run.run_dir}: no 'GSP_EVAL_ABLATE_PRED = ' line in the run log")
    for got in found:
        if got != mode:
            raise RuntimeError(f"{run.run_dir}: logged GSP_EVAL_ABLATE_PRED {got} != {mode}")
    return _check_ablated_trace(run.trace, str(run.run_dir), mode)


def _check_design(summaries, trains):
    seeds = sorted({s["seed"] for _, s in summaries})
    if seeds != list(SEEDS):
        raise ValueError(f"pre-registered design needs seeds {list(SEEDS)}, got {seeds}")
    for seed in SEEDS:
        points = sorted(s["model_num"] for _, s in summaries if s["seed"] == seed)
        if points != list(EVAL_POINTS):
            raise ValueError(f"seed {seed}: eval points {points} != pre-registered "
                             f"{list(EVAL_POINTS)}")
    for d, s in summaries:
        if s["n_episodes"] != EVAL_EPISODES:
            raise ValueError(f"{d}: {s['n_episodes']} episodes, pre-registered design needs "
                             f"{EVAL_EPISODES} episodes")
    by_seed = {t["seed"]: t for t in trains}
    if len(trains) != len(SEEDS) or sorted(by_seed) != list(SEEDS):
        raise ValueError(f"pre-registered design needs one train run per seed {list(SEEDS)}, "
                         f"got {[t['seed'] for t in trains]}")
    eval_time = summaries[0][1]["episode_time"]
    times = sorted({eval_time} | {t["episode_time"] for t in trains})
    if times != [DESIGN_EPISODE_TIME]:
        raise ValueError(f"pre-registered design needs train and eval EPISODE_TIME == "
                         f"{DESIGN_EPISODE_TIME}, got eval {eval_time} and train "
                         f"{[t['episode_time'] for t in trains]}")
    for t in trains:
        if t["episodes"] != TRAIN_EPISODES:
            raise ValueError(f"train seed {t['seed']}: {t['episodes']} episodes, pre-registered "
                             f"design needs {TRAIN_EPISODES} episodes")
    for d, s in summaries:
        run_dir = by_seed[s["seed"]]["path"]
        if s["train_seed"] != s["seed"] or str(Path(s["model_dir"]).parent.resolve()) != run_dir:
            raise ValueError(f"{d}: model_dir {s['model_dir']} is not seed {s['seed']}'s train "
                             f"run {run_dir}")


def report(eval_dirs, train_dirs, n_boot: int, design: bool = True,
           offset: int = OFFSET) -> dict:
    summaries = [(Path(d), json.loads((Path(d) / "eval.json").read_text())) for d in eval_dirs]
    trains = [json.loads((Path(d) / "train.json").read_text()) for d in train_dirs]
    for d, t in zip(train_dirs, trains):
        t["path"] = str((Path(d) / t["run_dir"]).resolve())
    for field in POOL_META:
        values = {json.dumps(s[field]) for _, s in summaries}
        if len(values) != 1:
            raise ValueError(f"eval runs disagree on {field}: {sorted(values)}")
    seen = set()
    for d, s in summaries:
        key = (s["seed"], s["model_num"])
        if key in seen:
            raise ValueError(f"duplicate eval point seed={key[0]} model_num={key[1]}")
        seen.add(key)
        if len(s["trace_dirs"]) != s["n_episodes"] - s["n_crashed"]:
            raise ValueError(f"{d}: {len(s['trace_dirs'])} trace dirs for {s['n_episodes']} "
                             f"episodes with {s['n_crashed']} crashed")
    for d, s in summaries:
        if "offset" not in s:
            if offset != OFFSET:
                raise ValueError(f"{d}: eval summary has no offset (pre-offset output is "
                                 f"offset {OFFSET}), report offset is {offset}")
        elif s["offset"] != offset:
            raise ValueError(f"{d}: eval offset {s['offset']} != {offset}")
    for t in trains:
        if t["offset"] != offset:
            raise ValueError(f"train seed {t['seed']}: offset {t['offset']} != {offset}")
    act_values = {bool(s.get("act_as_train", False)) for _, s in summaries}
    if len(act_values) != 1:
        raise ValueError("eval summaries mix act_as_train values")
    act_as_train = act_values.pop()
    vote_values = {json.dumps(s.get("vote_model_nums")) for _, s in summaries}
    if len(vote_values) != 1:
        raise ValueError(f"eval summaries mix vote_model_nums settings: {sorted(vote_values)}")
    vote_nums = json.loads(vote_values.pop())
    avg_values = {json.dumps(s.get("actor_avg_tag")) for _, s in summaries}
    if len(avg_values) != 1:
        raise ValueError(f"eval summaries mix actor_avg_tag settings: {sorted(avg_values)}")
    avg_tag = json.loads(avg_values.pop())
    ablate_values = {json.dumps(s.get("ablate_pred")) for _, s in summaries}
    if len(ablate_values) != 1:
        raise ValueError(f"eval summaries mix ablate_pred settings: {sorted(ablate_values)}")
    ablate = json.loads(ablate_values.pop())
    if design:
        _check_design(summaries, trains)
    episode_time = int(summaries[0][1]["episode_time"])
    curves = {}
    for d, s in sorted(summaries, key=lambda x: (x[1]["seed"], x[1]["model_num"])):
        metrics = None
        if s["n_crashed"] == 0:
            data = head_dataset([d / t for t in s["trace_dirs"]], episode_time, act_as_train,
                                ablate)
            metrics = head_skill_metrics(data, n_boot)
        curves.setdefault(str(s["seed"]), []).append({
            "model_num": s["model_num"], "n_crashed": s["n_crashed"],
            "n_episodes": s["n_episodes"], "metrics": metrics,
            "status": point_status(metrics, s["n_crashed"], s["n_episodes"]),
            "eval_dir": str(d)})
    final = {}
    for seed, points in curves.items():
        at = [p for p in points if p["model_num"] == FINAL_POINT]
        final[seed] = at[0] if at else {"metrics": None, "n_crashed": 0, "n_episodes": 0}
    return {"design": PRE_REGISTERED if design else NOT_PRE_REGISTERED,
            "arm": ARM, "offset": offset, "final_point": FINAL_POINT,
            **({"act_as_train": True} if act_as_train else {}),
            **({"vote_model_nums": vote_nums} if vote_nums is not None else {}),
            **({"actor_avg_tag": avg_tag} if avg_tag is not None else {}),
            **({"ablate_pred": ablate} if ablate is not None else {}),
            **{f: summaries[0][1][f] for f in POOL_META},
            "curves": curves,
            "primary": verdict12(final, design),
            "secondary": verdict12_secondary(final, design, offset),
            "head_updates": {str(t["seed"]): {
                "per_episode_mean": t["head_updates_per_episode_mean"],
                "total": t["head_updates_total"], "episodes": t["episodes"],
                "episode_time": t["episode_time"],
                "actor_learn_steps": t["actor_learn_steps"]} for t in trains}}


def _offset(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"offset must be >= 1, got {value}")
    return value


def _first_index(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"first episode index must be >= 0, got {value}")
    return value


def _vote_nums(text: str):
    try:
        return vote_model_nums({VOTE_KEY: [int(x) for x in text.split(",")]})
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))


def _avg_decays(text: str):
    try:
        return check_decays([float(x) for x in text.split(",")])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))


def _avg_tag(text: str):
    try:
        return check_tag(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))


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
        s.add_argument("--offset", type=_offset, default=OFFSET)
    sub.choices["eval"].add_argument("--model-dir", required=True)
    sub.choices["eval"].add_argument("--model-num", type=int, required=True)
    sub.choices["eval"].add_argument("--act-as-train", action="store_true")
    sub.choices["eval"].add_argument("--first-episode-index", type=_first_index, default=0)
    sub.choices["eval"].add_argument("--vote-model-nums", type=_vote_nums, default=None)
    sub.choices["eval"].add_argument("--actor-avg-tag", type=_avg_tag, default=None)
    sub.choices["eval"].add_argument("--ablate-pred", choices=ABLATE_MODES, default=None)
    sub.choices["train"].add_argument("--actor-avg-decays", type=_avg_decays, default=None)
    rp = sub.add_parser("report")
    rp.add_argument("--eval", nargs="+", required=True)
    rp.add_argument("--train", nargs="*", default=[])
    rp.add_argument("--n-boot", type=int, required=True)
    rp.add_argument("--design-check", choices=("on", "off"), default="on",
                    help="off only for smoke/integration runs; output is NOT PRE-REGISTERED")
    rp.add_argument("--out", required=True)
    rp.add_argument("--offset", type=_offset, default=OFFSET)
    a = p.parse_args(argv)

    if a.cmd == "report":
        design = a.design_check == "on"
        if design and not a.train:
            rp.error("--train is required with --design-check on")
        if a.n_boot < MIN_BOOT:
            raise ValueError(f"pre-registered bootstrap needs >= {MIN_BOOT} draws, "
                             f"got {a.n_boot}")
        dump_strict_json(report(a.eval, a.train, a.n_boot, design, offset=a.offset), a.out)
        return
    with open(a.config) as f:
        base = yaml.safe_load(f)
    if a.cmd == "eval" and a.ablate_pred is not None and a.act_as_train:
        sub.choices["eval"].error("--ablate-pred cannot be combined with --act-as-train")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "train":
        result = train(out, base, a.seed, a.episodes, a.episode_time, offset=a.offset,
                       actor_avg_decays=a.actor_avg_decays)
    else:
        result = evaluate(out, base, a.seed, Path(a.model_dir), a.model_num, a.episodes,
                          a.episode_time, offset=a.offset, act_as_train=a.act_as_train,
                          first_episode_index=a.first_episode_index,
                          vote_model_nums=a.vote_model_nums, actor_avg_tag=a.actor_avg_tag,
                          ablate_pred=a.ablate_pred)
    result["config"] = str(a.config)
    dump_strict_json(result, out / f"{a.cmd}.json")


if __name__ == "__main__":
    main()
