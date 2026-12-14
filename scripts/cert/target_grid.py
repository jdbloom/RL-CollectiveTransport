import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.cert.info_probe import (BOOT_SEED, _episode_sums, _r2, _ridge_predict,
                                     permute_across_episodes, split_episodes)
from scripts.cert.probe_dataset import (GOAL_BEARING_INDEX, OBS_DIM, _episode_files,
                                        dump_strict_json, gsp_label)

HORIZONS = (1, 10, 50, 100)
RET_HORIZONS = (10, 50, 100)
MAX_K = max(HORIZONS)
TARGETS = ([f"dtheta_{k}" for k in HORIZONS] + [f"disp_{k}" for k in HORIZONS]
           + [f"ret_{k}" for k in RET_HORIZONS] + ["label_now", "control"])
THRESHOLD = 0.05
CONTROL_CI_HIGH = 0.02
MIN_PERMS = 200
N_BOOT = 1000
MLP_HIDDEN = 512
MLP_EPOCHS = 5
MLP_BATCH = 4096
MLP_LR = 1e-3
MLP_SEED = 0


def wrap_rad(deg_new, deg_old):
    d = np.radians(deg_new - deg_old)
    return (d + np.pi) % (2 * np.pi) - np.pi


def episode_arrays(tr: dict, name: str) -> dict:
    env_step = tr["env_step"]
    if not np.array_equal(env_step, np.arange(env_step.size)):
        raise ValueError(f"{name}: env_step is not 0..n-1")
    n_robots = int(tr["robot"].max()) + 1
    if tr["actor_input"].shape[1] != OBS_DIM:
        raise ValueError(f"{name}: actor_input width {tr['actor_input'].shape[1]} != {OBS_DIM}")
    last_act = int(tr["step"].max())
    obs = np.full((last_act + 1, n_robots, OBS_DIM), np.nan)
    obs[tr["step"], tr["robot"]] = tr["actor_input"]
    rew = np.full((last_act + 1, n_robots), np.nan)
    rew[tr["rew_step"], tr["rew_robot"]] = tr["env_reward"]
    theta, xy, pbar = tr["obj_heading"], tr["obj_xy"], tr["prox_filtered"]
    if pbar.shape[1] != n_robots:
        raise ValueError(f"{name}: prox_filtered has {pbar.shape[1]} columns but act rows "
                         f"have {n_robots} robots")
    last_env = int(env_step[-1])
    steps = np.arange(1, min(last_act - 1, last_env - MAX_K + 1) + 1)
    if steps.size == 0:
        print(f"SHORT EPISODE dropped (fewer than {MAX_K + 2} steps): {name}")
        return None
    t = steps - 1
    team_rew = rew.mean(axis=1)
    if np.isnan(obs[1:last_act + 1]).any() or np.isnan(team_rew[1:last_act + 1]).any():
        raise ValueError(f"{name}: missing act or reward rows")
    cum = np.concatenate([[0.0], np.cumsum(team_rew[1:])])
    cum_own = np.concatenate([np.zeros((1, n_robots)), np.cumsum(rew[1:], axis=0)])
    ret_own = np.full((steps.size, n_robots, len(RET_HORIZONS)), np.nan)
    y = {}
    for k in HORIZONS:
        y[f"dtheta_{k}"] = wrap_rad(theta[t + k], theta[t])
        y[f"disp_{k}"] = np.linalg.norm(xy[t + k] - xy[t], axis=1)
    for k in RET_HORIZONS:
        hi = steps + k - 1
        ok = hi <= last_act
        r = np.full(steps.size, np.nan)
        r[ok] = cum[hi[ok]] - cum[steps[ok] - 1]
        y[f"ret_{k}"] = r
        ret_own[ok, :, RET_HORIZONS.index(k)] = cum_own[hi[ok]] - cum_own[steps[ok] - 1]
    y["label_now"] = np.array([gsp_label(a, b) for a, b in zip(theta[t], theta[t + 1])])
    keep = np.all([np.isfinite(v) for v in y.values()], axis=0)
    if not keep.all():
        print(f"ROWS DROPPED beyond the t+{MAX_K} rule: {int((~keep).sum())} steps in {name}")
    out = {"a": [], "b": [], "c": [], "y": [], "y_own": []}
    for i in range(n_robots):
        left, right = (i - 1) % n_robots, (i + 1) % n_robots
        out["a"].append(np.stack([pbar[t, i], pbar[t, left], pbar[t, right]], axis=1)[keep])
        out["b"].append(obs[steps, i][keep])
        out["c"].append(np.hstack([obs[steps, left], obs[steps, right]])[keep])
        cols = [y[name][keep] for name in TARGETS[:-1]]
        cols.append(obs[steps + 1, i, GOAL_BEARING_INDEX][keep])
        out["y"].append(np.stack(cols, axis=1))
        out["y_own"].append(ret_own[:, i][keep])
    return {k: np.concatenate(v) for k, v in out.items()}


def build_grid_dataset(trace_dirs) -> dict:
    parts = {"a": [], "b": [], "c": [], "y": [], "y_own": [], "groups": []}
    episode = 0
    for trace_dir in trace_dirs:
        for f in _episode_files(trace_dir):
            arrays = episode_arrays(dict(np.load(f)), str(f))
            if arrays is not None:
                for k in ("a", "b", "c", "y", "y_own"):
                    parts[k].append(arrays[k])
                parts["groups"].append(np.full(len(arrays["y"]), episode))
            episode += 1
    data = {k: np.concatenate(v) for k, v in parts.items()}
    for k in ("a", "b", "c", "y", "y_own"):
        if not np.isfinite(data[k]).all():
            raise ValueError(f"non-finite values in {k}")
    return data


def _standardise(train, test):
    mean, std = train.mean(axis=0), train.std(axis=0)
    std[std == 0] = 1.0
    return (train - mean) / std, (test - mean) / std, mean, std


def mlp_predict(x_train, y_train, x_test):
    torch.manual_seed(MLP_SEED)
    a, b, _, _ = _standardise(x_train, x_test)
    ya, _, y_mean, y_std = _standardise(y_train, y_train)
    a_t = torch.tensor(a, dtype=torch.float32)
    y_t = torch.tensor(ya, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(a.shape[1], MLP_HIDDEN), torch.nn.ReLU(),
                              torch.nn.Linear(MLP_HIDDEN, MLP_HIDDEN), torch.nn.ReLU(),
                              torch.nn.Linear(MLP_HIDDEN, y_train.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=MLP_LR)
    gen = torch.Generator().manual_seed(MLP_SEED)
    for _ in range(MLP_EPOCHS):
        order = torch.randperm(len(a_t), generator=gen)
        for start in range(0, len(order), MLP_BATCH):
            idx = order[start:start + MLP_BATCH]
            loss = ((net(a_t[idx]) - y_t[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = torch.cat([net(torch.tensor(b[s:s + 65536], dtype=torch.float32))
                          for s in range(0, len(b), 65536)]).numpy()
    return pred * y_std + y_mean


def ridge_predict(x_train, y_train, x_test):
    return np.stack([_ridge_predict(x_train, y_train[:, j], x_test)
                     for j in range(y_train.shape[1])], axis=1)


def _sums(y, pred, groups):
    return [_episode_sums(y[:, j], pred[:, j], groups) for j in range(y.shape[1])]


def _delta(s_b, s_c, floor):
    base = _r2(s_b)
    return _r2(s_c) - (np.maximum(base, 0.0) if floor else base)


def _gain(s_b, s_c, n_boot, floor=False):
    pick = np.random.default_rng(BOOT_SEED).integers(0, s_b.shape[0],
                                                     size=(n_boot, s_b.shape[0]))
    boot = _delta(s_b[pick].sum(1), s_c[pick].sum(1), floor)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    r2_b, r2_c = float(_r2(s_b.sum(0))), float(_r2(s_c.sum(0)))
    return {"r2_b": r2_b, "r2_c": r2_c, "gain": float(_delta(s_b.sum(0), s_c.sum(0), floor)),
            "ci_low": float(lo), "ci_high": float(hi)}


def _null(fit, data, bc_b, train, test, n_perm, floor, n_targets):
    groups, y = data["groups"], data["y"]
    rng = np.random.default_rng(BOOT_SEED)
    s_b = _sums(y[test], fit(bc_b[train], y[train], bc_b[test]), groups[test])
    null = np.empty((n_perm, n_targets))
    for p in range(n_perm):
        shuffled = np.hstack([bc_b, permute_across_episodes(data["c"], groups, rng)])
        s_c = _sums(y[test], fit(shuffled[train], y[train], shuffled[test]), groups[test])
        null[p] = [_delta(s_b[j].sum(0), s_c[j].sum(0), floor) for j in range(n_targets)]
    return null


def evaluate(data: dict, n_boot: int, n_perm: int, models=("ridge", "mlp"),
             allow_n_boot: bool = False, targets=None, floor: bool = False,
             n_perm_mlp: int = 0) -> dict:
    targets = TARGETS if targets is None else targets
    if data["y"].shape[1] != len(targets):
        raise ValueError(f"y has {data['y'].shape[1]} columns for {len(targets)} targets")
    if n_perm < MIN_PERMS:
        raise ValueError(f"pre-registered grid needs >= {MIN_PERMS} permutations, got {n_perm}")
    if n_boot != N_BOOT and not allow_n_boot:
        raise ValueError(f"pre-registered grid needs exactly {N_BOOT} bootstraps, got {n_boot}")
    groups, y = data["groups"], data["y"]
    train, test = split_episodes(groups)
    bc = np.hstack([data["b"], data["c"]])
    fits = {"ridge": ridge_predict, "mlp": mlp_predict}
    result = {"n_rows": int(len(y)), "n_episodes": int(np.unique(groups).size), "models": {}}
    for model in models:
        fit = fits[model]
        sums = {name: _sums(y[test], fit(x[train], y[train], x[test]), groups[test])
                for name, x in (("a", data["a"]), ("b", data["b"]), ("c", bc))}
        cells = {}
        for j, target in enumerate(targets):
            cell = _gain(sums["b"][j], sums["c"][j], n_boot, floor)
            cell["r2_a"] = float(_r2(sums["a"][j].sum(0)))
            cells[target] = cell
        result["models"][model] = cells
    if "ridge" in result["models"]:
        null = _null(ridge_predict, data, data["b"], train, test, n_perm, floor, len(targets))
        for j, target in enumerate(targets):
            result["models"]["ridge"][target]["null_p95"] = float(np.percentile(null[:, j], 95))
    if "mlp" in result["models"] and n_perm_mlp:
        null = _null(mlp_predict, data, data["b"], train, test, n_perm_mlp, floor, len(targets))
        for j, target in enumerate(targets):
            result["models"]["mlp"][target]["null_max"] = float(null[:, j].max())
    return result


def cell_pass(cell: dict) -> bool:
    ok = cell["gain"] >= THRESHOLD and cell["ci_low"] > 0
    if "null_p95" in cell:
        ok = ok and cell["gain"] > cell["null_p95"]
    return bool(ok)


def grid_verdict(discovery: dict, confirmation: dict) -> dict:
    reasons = []
    for label, res in (("discovery", discovery), ("confirmation", confirmation)):
        for model, cells in res["models"].items():
            for target, cell in cells.items():
                bad = [k for k, v in cell.items() if not np.isfinite(v)]
                if bad:
                    reasons.append(f"non-finite {label}.{model}.{target}.{bad}")
        control = res["models"]["ridge"]["control"]
        if control["ci_high"] >= CONTROL_CI_HIGH:
            reasons.append(f"{label} ridge control ci_high {control['ci_high']:.4f} "
                           f">= {CONTROL_CI_HIGH}")
    if reasons:
        return {"verdict": "INVALID", "reasons": reasons, "worth_sharing": []}
    worth = []
    for target in TARGETS[:-1]:
        for model in discovery["models"]:
            d = discovery["models"][model][target]
            c = confirmation["models"][model][target]
            if cell_pass(d) and c["gain"] >= THRESHOLD and c["ci_low"] > 0:
                worth.append({"target": target, "model": model,
                              "discovery_gain": d["gain"], "confirmation_gain": c["gain"]})
    return {"verdict": "PASS" if worth else "FAIL", "reasons": [], "worth_sharing": worth}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--discovery", nargs="+", required=True)
    ap.add_argument("--confirmation", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, required=True)
    ap.add_argument("--n-perm", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if ({Path(p).resolve() for p in args.discovery}
            & {Path(p).resolve() for p in args.confirmation}):
        raise ValueError("discovery and confirmation trace dirs overlap")
    results = {}
    for label, dirs in (("discovery", args.discovery), ("confirmation", args.confirmation)):
        trace_dirs = sorted(str(p) for d in dirs for p in Path(d).glob("*/trace"))
        if not trace_dirs:
            raise ValueError(f"no */trace dirs under {dirs}")
        results[label] = evaluate(build_grid_dataset(trace_dirs), args.n_boot, args.n_perm)
        results[label]["trace_dirs"] = trace_dirs
    results["verdict"] = grid_verdict(results["discovery"], results["confirmation"])
    results["targets"] = TARGETS
    dump_strict_json(results, args.out)
    print(results["verdict"])


if __name__ == "__main__":
    main()
