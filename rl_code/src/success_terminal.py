"""SUCCESS_TERMINAL_REWARD: store the true success tick as a done=True row.

Absent or None is off. Any number, including 0.0, engages it: the tick where the simulator
reports success is stored with done=True and the value added to each robot's raw reward.
The time-out tick stays dropped.
"""

from __future__ import annotations

import math

KEY = "SUCCESS_TERMINAL_REWARD"


def resolve_success_terminal_reward(config):
    value = config.get(KEY)
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{KEY} must be a number, got bool {value}.")
    return float(value)


def validate_success_terminal(value, config) -> None:
    if value is None:
        return
    if not math.isfinite(value):
        raise ValueError(f"{KEY} must be finite, got {value}.")
    bonus = config.get("GOAL_BONUS")
    if bonus is not None and float(bonus) != 0.0:
        raise ValueError(f"{KEY}={value} with GOAL_BONUS={bonus}: two terminals for one success.")
    if config.get("GSP_E2E_ENABLED"):
        raise ValueError(
            f"{KEY}={value} with GSP_E2E_ENABLED: the delayed E2E store path does not support the success tick.")


def success_terminal_startup_line(value) -> str:
    if value is None:
        return f"{KEY}: off"
    return f"{KEY} = {value} (ENGAGED: success tick stored with done=True)"


def terminal_store_decision(engaged, episode_done, reached_goal, done):
    if not engaged:
        return (not episode_done), done
    if not episode_done:
        return True, done
    if reached_goal:
        return True, True
    return False, done


class SuccessTerminal:
    def __init__(self, reward):
        self.reward = reward
        self.engaged = reward is not None


def build_success_terminal(config) -> SuccessTerminal:
    value = resolve_success_terminal_reward(config)
    validate_success_terminal(value, config)
    return SuccessTerminal(value)
