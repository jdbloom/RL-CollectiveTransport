import os

import numpy as np

NO_SLOT = (-1, -1)
_ACT_DTYPES = {"policy_id": np.int64, "ablation_mode": np.str_}


class TraceWriter:
    def __init__(self, path: str, max_steps: int):
        self.path = path
        self.max_steps = int(max_steps)
        self.episode = 0
        os.makedirs(path, exist_ok=True)
        self._reset()

    def _reset(self):
        self._act = {k: [] for k in ("step", "robot", "policy_id", "actor_input", "gsp_pred",
                                     "gsp_slot", "test_mode", "pred_noise", "gsp_used",
                                     "ablation_mode")}
        self._learn = {k: [] for k in ("actor_step", "gsp_step", "gsp_attempt")}

    def record_act(self, step: int, robot: int, policy_id: int, actor_input: np.ndarray,
                   gsp_pred, gsp_slot, test_mode: bool, pred_noise, gsp_used,
                   ablation_mode: str):
        if step > self.max_steps:
            raise RuntimeError(
                f"INSTRUMENT_TRACE: step {step} exceeds max_steps {self.max_steps}")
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

    def record_learn(self, actor_step: int, gsp_step: int, gsp_attempt: int):
        self._learn["actor_step"].append(int(actor_step))
        self._learn["gsp_step"].append(int(gsp_step))
        self._learn["gsp_attempt"].append(int(gsp_attempt))

    def close(self) -> str:
        arrays = {k: np.asarray(v, dtype=_ACT_DTYPES.get(k))
                  for k, v in self._act.items()}
        arrays.update({k: np.asarray(v, dtype=np.int64) for k, v in self._learn.items()})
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


def _vector(x) -> np.ndarray:
    if x is None:
        return np.zeros(0, dtype=np.float64)
    return np.array(x, dtype=np.float64, copy=True).ravel()
