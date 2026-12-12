import json
from pathlib import Path

import numpy as np

from src.env import calculate_gsp_reward

OBS_DIM = 31
GOAL_BEARING_INDEX = 1


def _nulled(obj):
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _nulled(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_nulled(v) for v in obj]
    return obj


def dump_strict_json(obj, path) -> None:
    Path(path).write_text(json.dumps(_nulled(obj), indent=2, allow_nan=False))


def gsp_label(theta_old_deg: float, theta_new_deg: float) -> float:
    return float(calculate_gsp_reward(True, theta_old_deg, theta_new_deg, [], 0)[1])


def _episode_files(trace_dir: Path):
    files = sorted(Path(trace_dir).glob("trace_ep*.npz"),
                   key=lambda p: int(p.stem.replace("trace_ep", "")))
    if not files:
        raise ValueError(f"no trace_ep*.npz files in {trace_dir}")
    return files


def _episode_rows(tr: dict, name: str):
    episode = int(tr["episode"][0]) if tr["episode"].size else -1
    env_step = tr["env_step"]
    if env_step.size == 0:
        raise ValueError(f"{name}: episode {episode}: no env rows")
    theta = dict(zip(env_step.tolist(), tr["obj_heading"].tolist()))
    pbar = dict(zip(env_step.tolist(), tr["prox_filtered"]))
    n_robots = int(tr["robot"].max()) + 1
    if tr["prox_filtered"].shape[1] != n_robots:
        raise ValueError(f"{name}: prox_filtered has {tr['prox_filtered'].shape[1]} columns "
                         f"but act rows have {n_robots} robots")
    no_slot = (tr["gsp_slot"] == -1).all(axis=1)
    if no_slot.any() and tr["actor_input"].shape[1] != OBS_DIM:
        raise ValueError(f"{name}: IC actor_input width {tr['actor_input'].shape[1]} "
                         f"!= {OBS_DIM}; own would drop actor features")
    obs = {(int(s), int(i)): x[:OBS_DIM]
           for s, i, x in zip(tr["step"], tr["robot"], tr["actor_input"])}
    last = int(tr["step"].max())
    rows = []
    for s in range(int(tr["step"].min()), last):
        for i in range(n_robots):
            for step in (s, s + 1):
                if (step, i) not in obs:
                    raise ValueError(f"{name}: episode {episode}: no act row at step {step} "
                                     f"for robot {i}")
            t = s - 1
            if t not in theta or s not in theta:
                raise ValueError(f"{name}: episode {episode}: act step {s} has no env row "
                                 f"{t} or {s}")
            rows.append((obs[(s, i)],
                         (pbar[t][(i - 1) % n_robots], pbar[t][(i + 1) % n_robots]),
                         gsp_label(theta[t], theta[s]),
                         obs[(s + 1, i)][GOAL_BEARING_INDEX]))
    return rows


def build_dataset(trace_dirs) -> dict:
    own, neigh, y, control, groups = [], [], [], [], []
    episode = 0
    for trace_dir in trace_dirs:
        for f in _episode_files(trace_dir):
            tr = dict(np.load(f))
            slots = {tuple(s) for s in tr["gsp_slot"]}
            if not slots <= {(-1, -1), (OBS_DIM, OBS_DIM + 1)}:
                raise ValueError(f"{f}: GSP slot {slots} is not after the {OBS_DIM}-d obs")
            for o, n, label, c in _episode_rows(tr, str(f)):
                own.append(o)
                neigh.append(n)
                y.append(label)
                control.append(c)
                groups.append(episode)
            episode += 1
    return {"own": np.asarray(own, dtype=np.float64),
            "neigh": np.asarray(neigh, dtype=np.float64),
            "y": np.asarray(y, dtype=np.float64),
            "control": np.asarray(control, dtype=np.float64),
            "groups": np.asarray(groups, dtype=np.int64)}
