"""ORACLE_STATE_MODE: K extra actor inputs that carry the simulator's global state.

Absent or None is off. Otherwise the K inputs are filled by one of:

zeros     all 0.0.
oracle    the global state vector at the current tick.
shuffled  the oracle vector recorded at a uniformly random tick of the PREVIOUS episode
          (one tick drawn per step from a seeded RNG owned by OracleState; each robot gets
          the row that belongs to its own index). Zeros during the first episode.

The vector is built per receiving robot i with every 2-D quantity rotated into robot i's body
frame. Robot i's heading is used only for that rotation and for the payload-relative angle.

Layout (K = 15):
  0,1    sin, cos of (payload heading - robot i heading)
  2,3    payload linear velocity (vx, vy) in body frame / VEL_SCALE
  4      payload angular velocity / OMEGA_SCALE
  5,6    payload -> goal vector in body frame / POS_SCALE
  7,8    payload -> gate centre vector in body frame / POS_SCALE
  9..14  robots i+1, i+2, i+3 (mod R) relative to the payload, body frame, / RING_SCALE
"""

from __future__ import annotations

import math
import os

import numpy as np

KEY = "ORACLE_STATE_MODE"
MODES = ("zeros", "oracle", "shuffled")
K = 15
NUM_ROBOTS = 4

POS_SCALE = 15.0     # m. Largest payload-to-goal / payload-to-gate distance in the 20x10 play area is about 15.
RING_SCALE = 1.0     # m. Robots sit 0.6 m from the payload centre; the far robot is about 1.2 m away.
VEL_SCALE = 0.1      # m/s. Footbot wheel limit is about 0.1 m/s, which bounds payload speed.
OMEGA_SCALE = 0.5    # rad/s. A payload turned by two wheels moving 0.1 m/s at 0.3 m lever arm is about 0.3.
TICK_S = 0.1         # s. ARGoS ticks_per_second=10 (argos template), one Python step per tick.
PLAY_Y = (-5.0, 5.0)  # m. Copy of PlayLimits() y range in argos/collectiveRlTransport.cpp.

_INCOMPATIBLE_TRUTHY = (
    "GSP_E2E_ENABLED", "GSP_JEPA_ENABLED", "GSP_ACTION_CONDITIONED", "GSP_ACTOR_LATENT_PRIMARY",
    "GSP_SF_ENABLED", "GSP_SPLICE_ADVANTAGE_ONLY", "RECURRENT", "ATTENTION",
)
_INCOMPATIBLE_PRESENT = ("RESTORE_SPLICE_SOURCE_INDEX",)


def resolve_oracle_mode(config):
    value = config.get(KEY)
    if value is None:
        return None
    if not isinstance(value, str) or value not in MODES:
        raise ValueError(f"Unknown {KEY} {value!r}; expected one of {MODES} or absent/None.")
    return value


def validate_oracle_state(mode, config, independent_learning=False, global_knowledge=False,
                          share_prox_values=False, use_gate=1, num_robots=NUM_ROBOTS,
                          extra_inputs_before=0) -> None:
    if mode is None:
        return
    problems = []
    if int(num_robots) != NUM_ROBOTS:
        problems.append(f"needs {NUM_ROBOTS} robots (K={K}), got {num_robots}")
    if int(use_gate) != 1:
        problems.append("needs the gate task (use_gate=1): the gate centre comes from gate_stats")
    if independent_learning:
        problems.append("needs the shared policy, not --independent_learning")
    if global_knowledge:
        problems.append("is not verified with --global_knowledge")
    if share_prox_values:
        problems.append("is not verified with --share_prox_values")
    if extra_inputs_before:
        problems.append("is not verified with other extra actor inputs")
    for key in _INCOMPATIBLE_TRUTHY:
        if config.get(key):
            problems.append(f"is not verified with {key}")
    for key in _INCOMPATIBLE_PRESENT:
        if config.get(key) is not None:
            problems.append(f"is not verified with {key}")
    if int(config.get("OBS_DELAY_K") or 0) != 0:
        problems.append("is not verified with OBS_DELAY_K")
    if config.get("OBS_MASK_INDICES"):
        problems.append("is not verified with OBS_MASK_INDICES")
    scheme = config.get("LEARNING_SCHEME")
    if scheme not in ("DQN", "DDQN"):
        problems.append(f"is only verified with DQN/DDQN, got LEARNING_SCHEME={scheme!r}")
    if problems:
        raise ValueError(f"{KEY}={mode!r} " + "; ".join(problems) + ".")


def oracle_engaged_line(mode, width=None) -> str:
    if mode is None:
        return f"{KEY} off"
    return f"{KEY} = {mode} (ENGAGED: K={K} extra actor inputs, actor_input_width={width})"


def _to_body(vec, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * vec[0] + s * vec[1], -s * vec[0] + c * vec[1]], dtype=np.float64)


def _wrap(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def gate_centre(gate_stats):
    g = np.asarray(gate_stats, dtype=np.float64).ravel()
    if g.shape != (4,):
        raise ValueError(f"gate_stats must have 4 entries, got shape {g.shape}")
    lower_edge = PLAY_Y[0] + g[1]
    upper_edge = PLAY_Y[1] - g[3]
    return np.array([g[0], 0.5 * (lower_edge + upper_edge)], dtype=np.float64)


def world_inputs(robot_stats, obj_stats, env_observations, gate_stats):
    robots = np.asarray([np.asarray(r, dtype=np.float64)[[0, 1, 5]] for r in robot_stats])
    obj = np.asarray(obj_stats, dtype=np.float64)
    goal_dist = float(env_observations[0][6])
    goal_angle = math.radians(float(obj[6]))
    return {
        "robot_xy": robots[:, :2],
        "robot_yaw": np.radians(robots[:, 2]),
        "payload_xy": obj[:2].copy(),
        "payload_yaw": math.radians(float(obj[5])),
        "goal_vec": np.array([goal_dist * math.cos(goal_angle), goal_dist * math.sin(goal_angle)]),
        "gate_centre": gate_centre(gate_stats),
    }


def oracle_vectors(robot_xy, robot_yaw, payload_xy, payload_yaw, payload_vel, payload_omega,
                   goal_vec, gate_centre_xy):
    """(R, K) float32. Every 2-D quantity is rotated into the receiving robot's body frame."""
    robot_xy = np.asarray(robot_xy, dtype=np.float64)
    payload_xy = np.asarray(payload_xy, dtype=np.float64)
    r = len(robot_xy)
    to_gate = np.asarray(gate_centre_xy, dtype=np.float64) - payload_xy
    out = np.zeros((r, K), dtype=np.float64)
    for i in range(r):
        yaw = float(robot_yaw[i])
        rel = payload_yaw - yaw
        out[i, 0], out[i, 1] = math.sin(rel), math.cos(rel)
        out[i, 2:4] = _to_body(payload_vel, yaw) / VEL_SCALE
        out[i, 4] = payload_omega / OMEGA_SCALE
        out[i, 5:7] = _to_body(goal_vec, yaw) / POS_SCALE
        out[i, 7:9] = _to_body(to_gate, yaw) / POS_SCALE
        for slot, step in enumerate((1, 2, 3)):
            other = (i + step) % r
            out[i, 9 + 2 * slot:11 + 2 * slot] = _to_body(robot_xy[other] - payload_xy, yaw) / RING_SCALE
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{KEY}: non-finite oracle vector")
    return out.astype(np.float32)


def bank_path(model_dir, model_num) -> str:
    return os.path.join(str(model_dir), f"oracle_bank_ep{int(model_num)}.npy")


def load_bank_file(path) -> np.ndarray:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{KEY}=shuffled in test mode needs the oracle bank saved with the checkpoint: {path} is missing")
    bank = np.load(path, allow_pickle=False)
    if bank.ndim != 3 or bank.shape[1:] != (NUM_ROBOTS, K):
        raise ValueError(f"{path}: oracle bank shape {bank.shape} != (ticks, {NUM_ROBOTS}, {K})")
    if bank.shape[0] == 0:
        raise ValueError(f"{path}: oracle bank has zero ticks")
    if not np.all(np.isfinite(bank)):
        raise ValueError(f"{path}: oracle bank has non-finite values")
    return bank.astype(np.float32)


class OracleState:
    def __init__(self, mode, seed):
        self.mode = mode
        self._rng = np.random.default_rng([int(seed), 0x0AC1E])
        self._current = []
        self._previous = []
        self._prev_xy = None
        self._prev_yaw = None
        self._vectors = None

    @property
    def extra_actor_inputs(self) -> int:
        return 0 if self.mode is None else K

    def start_episode(self):
        if self._current:
            self._previous = self._current
        self._current = []
        self._prev_xy = None
        self._prev_yaw = None

    def step(self, robot_stats, obj_stats, env_observations, gate_stats):
        """Call exactly once per tick, including the episode's first observation."""
        if self.mode is None:
            return None
        if self.mode == "zeros":
            self._vectors = np.zeros((NUM_ROBOTS, K), dtype=np.float32)
            return self._vectors
        w = world_inputs(robot_stats, obj_stats, env_observations, gate_stats)
        if self._prev_xy is None:
            vel, omega = np.zeros(2), 0.0
        else:
            vel = (w["payload_xy"] - self._prev_xy) / TICK_S
            omega = _wrap(w["payload_yaw"] - self._prev_yaw) / TICK_S
        self._prev_xy, self._prev_yaw = w["payload_xy"], w["payload_yaw"]
        vecs = oracle_vectors(w["robot_xy"], w["robot_yaw"], w["payload_xy"], w["payload_yaw"],
                              vel, omega, w["goal_vec"], w["gate_centre"])
        self._current.append(vecs)
        if self.mode == "oracle":
            self._vectors = vecs
        elif not self._previous:
            self._vectors = np.zeros_like(vecs)
        else:
            self._vectors = self._previous[int(self._rng.integers(len(self._previous)))].copy()
        return self._vectors

    def extend_state(self, state, robot_index):
        if self.mode is None:
            return state
        if self._vectors is None:
            raise RuntimeError(f"{KEY}: extend_state called before step()")
        return np.concatenate((np.asarray(state), self._vectors[robot_index]))

    def bank(self) -> np.ndarray:
        """Vectors of the most recently completed episode, (ticks, R, K) float32."""
        done = self._current if self._current else self._previous
        if not done:
            return np.zeros((0, NUM_ROBOTS, K), dtype=np.float32)
        return np.stack(done).astype(np.float32)

    def save_bank(self, path) -> int:
        bank = self.bank()
        np.save(path, bank, allow_pickle=False)
        return int(bank.shape[0])

    def load_bank(self, path) -> int:
        bank = load_bank_file(path)
        self._previous = [row.copy() for row in bank]
        return int(bank.shape[0])
