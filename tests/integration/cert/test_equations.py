from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml

from src.instrument_trace import checkpoint_digest

pytestmark = pytest.mark.integration

BASE_GATE = Path(__file__).resolve().parents[3] / "cert" / "base_gate.yml"

OVERRIDES = {"INSTRUMENT_TRACE": True, "GSP_BATCH_SIZE": 64, "EPISODE_TIME": 1500}
PROX_ANGLES = np.array([7.5 + 15.0 * k for k in range(12)] + [-172.5 + 15.0 * k for k in range(12)])
FILTER_DEG = 60.0
LABEL_BINS = np.linspace(-1.0, 1.0, 41)
EQ7_PERTURB_STD = 1e-6
EQ7_N_PERTURBED = 3
EQ7_NULL_SEEDS = (2001, 2002)

_RUNS = {}


@pytest.fixture
def eq_run(run_main):
    if "run" not in _RUNS:
        _RUNS["run"] = run_main(OVERRIDES, episodes=1)
    return _RUNS["run"]


def _wrap_deg(d):
    return (d + 180.0) % 360.0 - 180.0


def labels_from_heading(theta_deg):
    d = _wrap_deg(np.diff(np.mod(theta_deg, 360.0)))
    return np.clip(np.radians(d) * 100.0, -1.0, 1.0)


def _env(trace):
    steps = trace["env_step"]
    assert (steps == np.arange(steps.size)).all()
    return {k: trace[k] for k in ("obj_heading", "prox_filtered", "prox_raw", "angle_to_cyl",
                                  "robot_xy", "obj_xy", "force_stat")}


def _act(trace, n):
    steps = trace["step"].reshape(-1, n)
    assert (steps == np.arange(1, steps.shape[0] + 1)[:, None]).all()
    assert (trace["robot"].reshape(-1, n) == np.arange(n)).all()
    return (trace["gsp_used"][:, 0].reshape(-1, n),
            trace["gsp_head_input"].reshape(steps.shape[0], n, -1))


def head_inputs(prox, prev_pred):
    n = prox.shape[1]
    idx = np.arange(n)
    return np.stack([prox, prev_pred, prox[:, idx - 1], prev_pred[:, idx - 1],
                     prox[:, (idx + 1) % n], prev_pred[:, (idx + 1) % n]], axis=-1)


def _prev_pred(used):
    return np.vstack([np.zeros((1, used.shape[1])), used])


def test_eq1_label_from_object_heading(eq_run):
    env = _env(eq_run.trace)
    y = labels_from_heading(env["obj_heading"])
    with h5py.File(eq_run.h5_path, "r") as f:
        logged = np.asarray(f["episode_0000"]["gsp_target"], dtype=np.float64)
    assert logged.shape == (y.size, 4)
    np.testing.assert_allclose(logged, np.repeat(y[:, None], 4, axis=1), atol=1e-9)

    stored = eq_run.trace["store_label"][:, 0]
    assert stored.size > 0
    np.testing.assert_allclose(stored, y[eq_run.trace["store_step"] - 1], atol=1e-6)

    raw = np.radians(_wrap_deg(np.diff(np.mod(env["obj_heading"], 360.0))))
    print(f"MEASURE eq1 steps={y.size} saturated_frac={np.mean(np.abs(raw) >= 0.01):.4f} "
          f"max_abs_dtheta_rad={np.abs(raw).max():.4f} label_mean={y.mean():.4f} "
          f"label_std={y.std():.4f}")


def test_eq2_head_input_is_ring_neighbour_messages(eq_run):
    env = _env(eq_run.trace)
    prox = env["prox_filtered"]
    facing = np.abs(_wrap_deg(PROX_ANGLES[None, None, :] - env["angle_to_cyl"][:, :, None])) \
        < FILTER_DEG
    other = np.where(facing, 0.0, env["prox_raw"]).sum(axis=-1)
    np.testing.assert_allclose(prox, other / facing.sum(axis=-1), atol=1e-5)

    used, head = _act(eq_run.trace, 4)
    assert np.isnan(head[0]).all()
    expected = head_inputs(prox[:-1], _prev_pred(used)[:-1])
    np.testing.assert_allclose(head[1:], expected[1:used.shape[0]], atol=1e-6)

    rel = env["robot_xy"] - env["obj_xy"][:, None, :]
    order = np.argsort(np.arctan2(rel[..., 1], rel[..., 0]), axis=1)
    ring = np.array([np.roll(np.arange(4), k) for k in range(4)])
    cyclic = [any((o == r).all() or (o == r[::-1]).all() for r in ring) for o in order]
    seen = other > 0
    mean_ratio = np.median(prox[seen] / (other[seen] / (24 - facing.sum(axis=-1))[seen])) \
        if seen.any() else float("nan")
    print(f"MEASURE eq2 ring_frac={np.mean(cyclic):.4f} facing_counts="
          f"{sorted(set(facing.sum(axis=-1).ravel().tolist()))} prox_over_true_mean_median="
          f"{mean_ratio:.4f} prox_nonzero_frac={np.mean(prox > 0):.4f}")
    assert all(cyclic)


def test_eq5_stored_pair_alignment_and_filter(eq_run):
    with open(BASE_GATE) as f:
        assert yaml.safe_load(f)["GSP_STORE_FORCE_THRESHOLD"] == 0.0
    trace = eq_run.trace
    env = _env(trace)
    prox = env["prox_filtered"]
    used, _ = _act(trace, 4)
    x = head_inputs(prox, _prev_pred(used))
    y = labels_from_heading(env["obj_heading"])
    n = 4
    flat = np.stack([prox, prox[:, np.arange(n) - 1], prox[:, (np.arange(n) + 1) % n]],
                    axis=-1).reshape(prox.shape[0], -1)[:, :n]

    exp_step, exp_input, exp_label, old_index_disagree = [], [], [], 0
    for s in range(1, prox.shape[0]):
        for i in range(n):
            chosen = prox[s - 1, i] > 0 and env["force_stat"][s, i, 0] > 0.0
            old_index_disagree += (flat[s - 1, i] > 0) != (prox[s - 1, i] > 0)
            if chosen:
                exp_step.append(s)
                exp_input.append(x[s - 1, i])
                exp_label.append(y[s - 1])
    np.testing.assert_array_equal(trace["store_step"], exp_step)
    np.testing.assert_allclose(trace["store_input"], np.array(exp_input), atol=1e-6)
    np.testing.assert_allclose(trace["store_label"][:, 0], exp_label, atol=1e-6)

    xy, stat = env["robot_xy"], env["force_stat"]
    np.testing.assert_allclose(
        stat[..., 0], np.hypot(xy[..., 0] - stat[..., 1], xy[..., 1] - stat[..., 2]), atol=1e-3)
    origin = np.abs(stat[..., 0] - np.hypot(xy[..., 0], xy[..., 1]))
    print(f"MEASURE eq5 stored={len(exp_step)} of {n * (prox.shape[0] - 1)} "
          f"old_index_filter_disagreements={old_index_disagree} "
          f"force_stat_minus_dist_origin_max={origin.max():.4f} "
          f"force_stat_min={stat[..., 0].min():.4f}")


def test_logged_pred_target_corr_is_aligned(eq_run):
    env = _env(eq_run.trace)
    y = labels_from_heading(env["obj_heading"])
    used, _ = _act(eq_run.trace, 4)
    pred = used[1:]
    target = np.repeat(y[1:used.shape[0]][:, None], 4, axis=1)
    expected = np.corrcoef(pred.ravel(), target.ravel())[0, 1]
    with h5py.File(eq_run.h5_path, "r") as f:
        attrs = f["episode_0000"].attrs
        logged = float(attrs["production_pred_vs_deltatheta_corr"])
        assert float(attrs["gsp_pred_target_corr"]) == logged
    misaligned = np.corrcoef(pred.ravel(), np.repeat(y[:-1][:, None], 4, 1).ravel())[0, 1]
    print(f"MEASURE c40 aligned_corr={expected:.4f} old_misaligned_corr={misaligned:.4f}")
    assert logged == pytest.approx(expected, abs=1e-6)


def _head_file(model_dir, episode):
    files = [p for p in model_dir.glob(f"Episode_{episode}_*intention*")
             if "target" not in p.name and "critic" not in p.name
             and not p.name.endswith("_feature_stats.npz")]
    assert len(files) == 1, files
    return files[0]


def _rollout_labels(result):
    trace = result.trace
    labels = []
    for ep in np.unique(trace["env_episode"]):
        labels.append(labels_from_heading(trace["obj_heading"][trace["env_episode"] == ep]))
    return np.concatenate(labels)


def _kl(p_samples, q_samples):
    p = np.histogram(p_samples, LABEL_BINS)[0] + 0.5
    q = np.histogram(q_samples, LABEL_BINS)[0] + 0.5
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def _perturbed_head(src, path, seed):
    gen = torch.Generator().manual_seed(seed)
    state = {k: v + EQ7_PERTURB_STD * torch.randn(v.shape, generator=gen, dtype=v.dtype)
             if v.is_floating_point() else v
             for k, v in torch.load(src, map_location="cpu").items()}
    torch.save(state, path)
    return path


def _random_update_head(src, update_src, path, seed):
    """src + a random-direction step with the same per-tensor L2 norm as update_src - src."""
    gen = torch.Generator().manual_seed(seed)
    base = torch.load(src, map_location="cpu")
    upd = torch.load(update_src, map_location="cpu")
    state = {}
    for k, v in base.items():
        if not v.is_floating_point():
            state[k] = v
            continue
        direction = torch.randn(v.shape, generator=gen, dtype=v.dtype)
        state[k] = v + direction * (torch.linalg.vector_norm(upd[k] - v)
                                    / torch.linalg.vector_norm(direction))
    torch.save(state, path)
    return path


def test_eq7_self_reference_label_shift_after_one_head_update(run_main, tmp_path):
    train = run_main({**OVERRIDES, "GSP_CHECKPOINT_EVERY": 1}, episodes=2)
    tr = train.trace
    end = [tr["gsp_step"][tr["learn_episode"] == ep][-1] for ep in (0, 1)]
    assert end[0] >= 1 and end[1] - end[0] == 1, end

    before = _head_file(train.model_dir, 0)
    after = train.model_dir / "gsp_snapshots" / "gsp_ep0001.pt"
    perturbed = [_perturbed_head(before, tmp_path / f"perturbed_{k}.pt", k)
                 for k in range(EQ7_N_PERTURBED)]
    random_update = [_random_update_head(before, after, tmp_path / f"random_update_{k}.pt", k)
                     for k in range(EQ7_N_PERTURBED)]
    digests = {p: checkpoint_digest({"actor": torch.load(p, map_location="cpu")})
               for p in [before, after, *perturbed, *random_update]}
    assert len(set(digests.values())) == len(digests)
    assert tr["gsp_head_digest"][tr["learn_episode"] == 0][-1] == digests[before]
    assert tr["gsp_head_digest"][tr["learn_episode"] == 1][-1] == digests[after]

    def rollout(head, seed=2000):
        extra = None if head is None else ["--best_gsp_ckpt", str(head)]
        return run_main(OVERRIDES, episodes=2, seed=seed, test=True, model_num=0,
                        model_dir=train.model_dir, extra_args=extra)

    arms = {"before": (None, before, 2000), "after": (after, after, 2000),
            "determinism_repeat": (None, before, 2000)}
    arms.update({f"null_perturbed_{k}": (p, p, 2000) for k, p in enumerate(perturbed)})
    arms.update({f"null_seed_{sd}": (None, before, sd) for sd in EQ7_NULL_SEEDS})
    arms.update({f"null_random_update_{k}": (p, p, 2000) for k, p in enumerate(random_update)})
    y = {}
    for name, (head, expect, seed) in arms.items():
        res = rollout(head, seed)
        assert (res.trace["gsp_head_digest"] == digests[expect]).all(), name
        assert res.trace["test_mode"].all()
        y[name] = _rollout_labels(res)
        assert y[name].size == 3000, (name, y[name].size)

    kl = {name: _kl(v, y["before"]) for name, v in y.items() if name != "before"}
    assert all(np.isfinite(v) for v in kl.values()), kl
    diverged = {name: float(np.mean(v != y["before"])) for name, v in y.items()
                if name.startswith(("null_perturbed", "null_random")) or name == "after"}
    nulls = [v for k, v in kl.items() if k.startswith("null_")]
    print(f"MEASURE eq7 head_steps={end} "
          + " ".join(f"KL({k}||before)={v:.5f}" for k, v in kl.items())
          + f" null_max={max(nulls):.5f} after_above_all_nulls={kl['after'] > max(nulls)} "
          + " ".join(f"diff_frac({k})={v:.4f}" for k, v in diverged.items()) + " "
          + " ".join(f"{k}:mean={v.mean():.5f},std={v.std():.5f}" for k, v in y.items()))


BANNED = [({"GSP_STORE_FORCE_THRESHOLD": 4.0}, "C-18/C-19"),
          ({"GSP_INPUT_TEMPORAL_STACK_K": 2}, "C-24"),
          ({"RECURRENT": True}, "C-24")] + [
    ({flag: True}, "C-24") for flag in (
        "GSP_INPUT_INCLUDE_GOAL", "GSP_INPUT_INCLUDE_CYL_REL", "GSP_INPUT_FULL_PROX",
        "GSP_INPUT_INCLUDE_CYL_BEARING_DELTA", "GSP_INPUT_INCLUDE_PAYLOAD_STATE",
        "GSP_INPUT_INCLUDE_SELF_DYNAMICS")]


@pytest.mark.parametrize("overrides,audit_ref", BANNED, ids=[next(iter(o)) for o, _ in BANNED])
def test_banned_gsp_config_fails_at_startup(run_main, overrides, audit_ref):
    with pytest.raises(RuntimeError, match=audit_ref):
        run_main(overrides, episodes=1)
