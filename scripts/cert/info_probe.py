import numpy as np

RIDGE_ALPHA = 1.0
SPLIT_SEED = 0
BOOT_SEED = 1
MIN_PERMS = 200


def split_episodes(groups: np.ndarray):
    episodes = np.unique(groups)
    if episodes.size < 4:
        raise ValueError(f"need >= 4 episodes for a held-out split, got {episodes.size}")
    test_eps = np.random.default_rng(SPLIT_SEED).permutation(episodes)[: episodes.size // 2]
    test = np.isin(groups, test_eps)
    return ~test, test


def _ridge_predict(x_train, y_train, x_test):
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0] = 1.0
    a = (x_train - mean) / std
    b = (x_test - mean) / std
    y_mean = y_train.mean()
    w = np.linalg.solve(a.T @ a + RIDGE_ALPHA * np.eye(a.shape[1]), a.T @ (y_train - y_mean))
    return b @ w + y_mean


def _episode_sums(y, pred, groups):
    episodes, idx = np.unique(groups, return_inverse=True)
    sums = np.zeros((episodes.size, 4))
    for col, values in enumerate((np.ones_like(y), y, y * y, (y - pred) ** 2)):
        sums[:, col] = np.bincount(idx, weights=values, minlength=episodes.size)
    return sums


def _r2(sums):
    n, sy, syy, sse = sums[..., 0], sums[..., 1], sums[..., 2], sums[..., 3]
    return 1.0 - sse / (syy - sy * sy / n)


def _fit(own, neigh, y, groups):
    train, test = split_episodes(groups)
    full = np.hstack([own, neigh])
    p_own = _ridge_predict(own[train], y[train], own[test])
    p_full = _ridge_predict(full[train], y[train], full[test])
    return (_episode_sums(y[test], p_own, groups[test]),
            _episode_sums(y[test], p_full, groups[test]))


def info_gain(own: np.ndarray, neigh: np.ndarray, y: np.ndarray, groups: np.ndarray,
              n_boot: int = 1000) -> dict:
    s_own, s_full = _fit(own, neigh, y, groups)
    r2_own, r2_full = float(_r2(s_own.sum(0))), float(_r2(s_full.sum(0)))
    pick = np.random.default_rng(BOOT_SEED).integers(0, s_own.shape[0],
                                                       size=(n_boot, s_own.shape[0]))
    boot = _r2(s_full[pick].sum(1)) - _r2(s_own[pick].sum(1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"r2_own": r2_own, "r2_full": r2_full, "delta": r2_full - r2_own,
            "ci_low": float(lo), "ci_high": float(hi)}


def permute_across_episodes(neigh: np.ndarray, groups: np.ndarray,
                            rng: np.random.Generator) -> np.ndarray:
    episodes = np.unique(groups)
    if episodes.size < 2:
        raise ValueError("permutation across episodes needs >= 2 episodes")
    shift = rng.integers(1, episodes.size)
    donors = rng.permutation(episodes)
    donor_of = dict(zip(donors, np.roll(donors, shift)))
    out = np.empty_like(neigh)
    for ep in episodes:
        rows = np.flatnonzero(groups == ep)
        source = neigh[groups == donor_of[ep]]
        out[rows] = source[np.arange(rows.size) % len(source)]
    return out


def permutation_null(own: np.ndarray, neigh: np.ndarray, y: np.ndarray, groups: np.ndarray,
                     n_perm: int, rng: np.random.Generator) -> np.ndarray:
    null = np.empty(n_perm)
    for k in range(n_perm):
        s_own, s_full = _fit(own, permute_across_episodes(neigh, groups, rng), y, groups)
        null[k] = _r2(s_full.sum(0)) - _r2(s_own.sum(0))
    return null


def _finite(x) -> bool:
    return x is not None and bool(np.isfinite(x))


def verdict(target: dict, null: np.ndarray, control: dict, crashes: dict,
            threshold: float = 0.05) -> dict:
    """crashes: {seed: (n_crashed, n_episodes)}; any seed above 10% crashed is INVALID."""
    if not crashes:
        raise ValueError("verdict needs crashes for every seed; an empty dict would skip "
                         "the crash rule")
    if len(null) < MIN_PERMS:
        raise ValueError(f"pre-registered verdict needs >= {MIN_PERMS} permutations, "
                         f"got {len(null)}")
    reasons = [f"non-finite {where}.{field}"
               for where, res in (("target", target), ("control", control))
               for field in ("delta", "ci_low", "ci_high") if not _finite(res[field])]
    if not np.all(np.isfinite(null)):
        reasons.append("non-finite null")
    null_p95 = float(np.percentile(null, 95)) if np.all(np.isfinite(null)) else float("nan")
    if _finite(control["ci_high"]) and control["ci_high"] >= 0.02:
        reasons.append(f"control ci_high {control['ci_high']:.4f} >= 0.02")
    for seed, (n_crashed, n_episodes) in sorted(crashes.items()):
        if 10 * n_crashed > n_episodes:
            reasons.append(f"seed {seed}: {n_crashed}/{n_episodes} episodes crashed (> 10%)")
    if reasons:
        return {"verdict": "INVALID", "reasons": reasons, "null_p95": null_p95}
    checks = {"delta >= threshold": target["delta"] >= threshold,
              "ci_low > 0": target["ci_low"] > 0,
              "delta > null p95": target["delta"] > null_p95}
    failed = [k for k, ok in checks.items() if not ok]
    return {"verdict": "FAIL" if failed else "PASS", "reasons": failed, "null_p95": null_p95}
