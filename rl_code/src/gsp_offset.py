def gsp_learning_offset(config) -> int:
    value = config.get("GSP_LEARNING_FREQUENCY")
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"GSP_LEARNING_FREQUENCY must be a positive int (actor learn steps per GSP "
            f"head update), got {value!r}")
    return value


class EpisodeOffsetMeter:
    def __init__(self, offset: int, models, attempts_of):
        self.offset = offset
        self.models = models
        self.attempts_of = attempts_of
        self._start = (0, 0)

    def _totals(self):
        return (sum(m.gsp_networks["learn_step_counter"] for m in self.models),
                sum(self.attempts_of(m) for m in self.models))

    def start_episode(self):
        self._start = self._totals()

    def end_episode(self) -> str:
        steps, attempts = self._totals()
        return (f"GSP offset={self.offset} head_updates_per_episode={steps - self._start[0]} "
                f"attempts={attempts - self._start[1]}")
