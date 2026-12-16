import hashlib
import os

import numpy as np

NO_SLOT = (-1, -1)
_ACT_DTYPES = {"policy_id": np.int64, "ablation_mode": np.str_,
               "actor_action": np.int64, "actor_greedy": np.int64,
               "vote_top_count": np.int64}
NO_ACTION = -1
ENV_KEYS = ("env_step", "obj_heading", "prox_filtered", "prox_raw", "angle_to_cyl",
            "robot_xy", "obj_xy", "force_stat")


class TraceWriter:
    def __init__(self, path: str, max_steps: int, vote: bool = False):
        self.path = path
        self.max_steps = int(max_steps)
        self.vote = vote
        self.episode = 0
        os.makedirs(path, exist_ok=True)
        self._reset()

    def _reset(self):
        self._act = {k: [] for k in ("step", "robot", "policy_id", "actor_input", "gsp_pred",
                                     "gsp_slot", "test_mode", "pred_noise", "gsp_used",
                                     "ablation_mode", "actor_action", "actor_greedy",
                                     "feature_stats", "gsp_head_input")}
        if self.vote:
            self._act["vote_top_count"] = []
        self._learn = {k: [] for k in ("actor_step", "gsp_step", "gsp_attempt",
                                        "gsp_head_digest")}
        self._reward = {k: [] for k in ("rew_step", "rew_robot", "env_reward", "shaping",
                                       "gsp_reward")}
        self._env = {k: [] for k in ENV_KEYS}
        self._store = {k: [] for k in ("store_step", "store_input", "store_label")}

    def record_act(self, step: int, robot: int, policy_id: int, actor_input: np.ndarray,
                   gsp_pred, gsp_slot, test_mode: bool, pred_noise, gsp_used,
                   ablation_mode: str, actor_action=None, actor_greedy=None,
                   feature_stats=None, gsp_head_input=None, vote_top_count=None):
        if step > self.max_steps:
            raise RuntimeError(
                f"INSTRUMENT_TRACE: step {step} exceeds max_steps {self.max_steps}")
        if self.vote != (vote_top_count is not None):
            raise ValueError(f"INSTRUMENT_TRACE: vote_top_count={vote_top_count!r} with "
                             f"vote={self.vote}")
        self._act["step"].append(int(step))
        self._act["robot"].append(int(robot))
        self._act["policy_id"].append(int(policy_id))
        self._act["actor_input"].append(np.array(actor_input, copy=True))
        self._act["gsp_pred"].append(_vector(gsp_pred))
        self._act["gsp_slot"].append(NO_SLOT if gsp_slot is None else (gsp_slot.start, gsp_slot.stop))
        self._act["test_mode"].append(bool(test_mode))
        self._act["pred_noise"].append(_vector(pred_noise))
        self._act["gsp_used"].append(_vector(gsp_used))
        self._act["ablation_mode"].append(str(ablation_mode))
        self._act["actor_action"].append(NO_ACTION if actor_action is None else int(actor_action))
        self._act["actor_greedy"].append(NO_ACTION if actor_greedy is None else int(actor_greedy))
        self._act["feature_stats"].append(_vector(feature_stats))
        self._act["gsp_head_input"].append(_vector(gsp_head_input))
        if self.vote:
            self._act["vote_top_count"].append(int(vote_top_count))

    def record_env(self, step: int, obj_heading: float, prox_filtered, prox_raw,
                   angle_to_cyl, robot_xy, obj_xy, force_stat):
        """Post-step environment state at observation index `step` (0 = episode start)."""
        if step > self.max_steps:
            raise RuntimeError(
                f"INSTRUMENT_TRACE: step {step} exceeds max_steps {self.max_steps}")
        row = (int(step), float(obj_heading), prox_filtered, prox_raw, angle_to_cyl,
               robot_xy, obj_xy, force_stat)
        for key, value in zip(ENV_KEYS, row):
            self._env[key].append(value if key in ("env_step", "obj_heading")
                                  else np.array(value, dtype=np.float64, copy=True))

    def record_gsp_store(self, step: int, state, label):
        """One (input, label) pair exactly as written to the GSP replay."""
        self._store["store_step"].append(int(step))
        self._store["store_input"].append(np.array(state, copy=True))
        self._store["store_label"].append(np.array(label, copy=True).ravel())

    def record_learn(self, actor_step: int, gsp_step: int, gsp_attempt: int,
                     gsp_head_digest: str = ""):
        self._learn["actor_step"].append(int(actor_step))
        self._learn["gsp_step"].append(int(gsp_step))
        self._learn["gsp_attempt"].append(int(gsp_attempt))
        self._learn["gsp_head_digest"].append(str(gsp_head_digest))

    def record_reward(self, step: int, robot: int, env_reward: float, shaping: float,
                      gsp_reward: float):
        """env_reward: environment reward + per-robot proximity penalty (reward_env_raw
        component). shaping: every learner-side term added on top (final reward - env_reward)."""
        self._reward["rew_step"].append(int(step))
        self._reward["rew_robot"].append(int(robot))
        self._reward["env_reward"].append(float(env_reward))
        self._reward["shaping"].append(float(shaping))
        self._reward["gsp_reward"].append(float(gsp_reward))

    def close(self, weights_digest: str | None = None) -> str:
        arrays = {k: np.asarray(v, dtype=_ACT_DTYPES.get(k))
                  for k, v in self._act.items()}
        arrays["weights_digest"] = np.array(["" if weights_digest is None else weights_digest])
        arrays.update({k: np.asarray(v, dtype=np.str_ if k == "gsp_head_digest" else np.int64)
                       for k, v in self._learn.items()})
        arrays.update({k: np.asarray(v, dtype=np.int64 if k in ("rew_step", "rew_robot")
                                     else np.float64) for k, v in self._reward.items()})
        arrays.update({k: np.asarray(v, dtype=np.int64 if k == "env_step" else np.float64)
                       for k, v in self._env.items()})
        arrays.update({k: np.asarray(v, dtype=np.int64 if k == "store_step" else None)
                       for k, v in self._store.items()})
        arrays["env_episode"] = np.full(len(self._env["env_step"]), self.episode, dtype=np.int64)
        arrays["store_episode"] = np.full(len(self._store["store_step"]), self.episode,
                                          dtype=np.int64)
        arrays["rew_episode"] = np.full(len(self._reward["rew_step"]), self.episode,
                                        dtype=np.int64)
        arrays["episode"] = np.full(len(self._act["step"]), self.episode, dtype=np.int64)
        arrays["learn_episode"] = np.full(len(self._learn["actor_step"]), self.episode,
                                          dtype=np.int64)
        out = os.path.join(self.path, f"trace_ep{self.episode}.npz")
        np.savez(out, **arrays)
        self.episode += 1
        self._reset()
        return out


class CallCounter:
    def __init__(self, obj, method_name: str):
        self.count = 0
        original = getattr(obj, method_name)

        def counted(*args, **kwargs):
            self.count += 1
            return original(*args, **kwargs)

        setattr(obj, method_name, counted)


def checkpoint_digest(state_dicts) -> str:
    h = hashlib.sha256()
    for name in sorted(state_dicts):
        h.update(name.encode())
        sd = state_dicts[name]
        for key in sorted(sd):
            t = sd[key].detach().cpu().contiguous()
            h.update(f"{key}|{t.dtype}|{tuple(t.shape)}".encode())
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def stats_snapshot(stats):
    if stats is None:
        return None
    return np.concatenate(([float(stats.count)], stats.mean, stats.std))


def _vector(x) -> np.ndarray:
    if x is None:
        return np.zeros(0, dtype=np.float64)
    return np.array(x, dtype=np.float64, copy=True).ravel()
