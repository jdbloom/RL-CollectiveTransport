import argparse
from pathlib import Path

import numpy as np

from scripts.cert.probe_dataset import dump_strict_json
from scripts.cert import target_grid as tg
from scripts.cert.target_grid import (CONTROL_CI_HIGH, HORIZONS, RET_HORIZONS, TARGETS,
                                      THRESHOLD, build_grid_dataset)

TARGETS_B = ([f"dtheta_{k}" for k in HORIZONS] + [f"disp_{k}" for k in HORIZONS]
             + [f"ret_own_{k}" for k in RET_HORIZONS] + ["label_now", "control"])
N_PERM_RIDGE = 200
N_PERM_MLP = 20
N_SEEDS = 3
NULL_KEY = {"ridge": "null_p95", "mlp": "null_max"}


def own_return_dataset(trace_dirs) -> dict:
    data = build_grid_dataset(trace_dirs)
    cols = [TARGETS.index(f"ret_{k}") for k in RET_HORIZONS]
    y = data["y"].copy()
    y[:, cols] = data["y_own"]
    return {**data, "y": y}


def cell_pass_b(cell: dict, model: str) -> bool:
    return bool(cell["gain"] >= THRESHOLD and cell["ci_low"] > 0
                and cell["gain"] > cell[NULL_KEY[model]])


def verdict_b(per_seed: dict) -> dict:
    if len(per_seed) != N_SEEDS:
        raise ValueError(f"pre-registered rule needs exactly {N_SEEDS} seeds, got {len(per_seed)}")
    reasons = []
    for seed, res in per_seed.items():
        for model, cells in res["models"].items():
            for target, cell in cells.items():
                bad = [k for k, v in cell.items() if not np.isfinite(v)]
                if bad:
                    reasons.append(f"non-finite {seed}.{model}.{target}.{bad}")
        control = res["models"]["ridge"]["control"]
        if control["ci_high"] >= CONTROL_CI_HIGH:
            reasons.append(f"{seed} ridge control ci_high {control['ci_high']:.4f} "
                           f">= {CONTROL_CI_HIGH}")
    if reasons:
        return {"verdict": "INVALID", "reasons": reasons, "robust": [], "passes": {}}
    passes, robust = {}, []
    for target in TARGETS_B[:-1]:
        for model in NULL_KEY:
            won = [seed for seed, res in per_seed.items()
                   if cell_pass_b(res["models"][model][target], model)]
            passes[f"{target}.{model}"] = won
            if len(won) == len(per_seed):
                robust.append({"target": target, "model": model,
                               "gains": {seed: res["models"][model][target]["gain"]
                                         for seed, res in per_seed.items()}})
    return {"verdict": "PASS" if robust else "FAIL", "reasons": [], "robust": robust,
            "passes": passes}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, required=True)
    ap.add_argument("--n-perm", type=int, required=True)
    ap.add_argument("--n-perm-mlp", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.n_perm_mlp != N_PERM_MLP:
        raise ValueError(f"pre-registered rule needs exactly {N_PERM_MLP} MLP permutations, "
                         f"got {args.n_perm_mlp}")
    if args.n_perm != N_PERM_RIDGE:
        raise ValueError(f"pre-registered rule needs exactly {N_PERM_RIDGE} ridge permutations, "
                         f"got {args.n_perm}")
    if len(args.seeds) != N_SEEDS:
        raise ValueError(f"pre-registered rule needs exactly {N_SEEDS} seeds, "
                         f"got {len(args.seeds)}")
    if len({Path(p).resolve().name for p in args.seeds}) != len(args.seeds):
        raise ValueError("two seed directories share a name")
    per_seed = {}
    for d in args.seeds:
        trace_dirs = sorted(str(p) for p in Path(d).glob("*/trace"))
        if not trace_dirs:
            raise ValueError(f"no */trace dirs under {d}")
        res = tg.evaluate(own_return_dataset(trace_dirs), args.n_boot, args.n_perm,
                          targets=TARGETS_B, floor=True, n_perm_mlp=args.n_perm_mlp)
        res["trace_dirs"] = trace_dirs
        per_seed[Path(d).name] = res
        print(f"done {Path(d).name}", flush=True)
    out = {"per_seed": per_seed, "verdict": verdict_b(per_seed), "targets": TARGETS_B}
    dump_strict_json(out, args.out)
    print(out["verdict"])


if __name__ == "__main__":
    main()
