LEAKING_ENRICHMENT_FLAGS = (
    "GSP_INPUT_INCLUDE_GOAL", "GSP_INPUT_INCLUDE_CYL_REL", "GSP_INPUT_FULL_PROX",
    "GSP_INPUT_INCLUDE_CYL_BEARING_DELTA", "GSP_INPUT_INCLUDE_PAYLOAD_STATE",
    "GSP_INPUT_INCLUDE_SELF_DYNAMICS",
)
_C24 = ("C-24: the GSP history ring is appended at predict and twice at store, and the "
        "stored input is rebuilt from next-step data; banned until the ring is fixed")


def reject_banned_gsp_config(config) -> None:
    threshold = config.get("GSP_STORE_FORCE_THRESHOLD")
    if threshold is not None and threshold != 0:
        raise ValueError(
            f"GSP_STORE_FORCE_THRESHOLD={threshold!r} is banned (C-18/C-19): stats[i][0] is "
            "the robot's distance from the world origin, not a force; use 0 or omit it")
    stack_k = config.get("GSP_INPUT_TEMPORAL_STACK_K")
    if stack_k is not None and int(stack_k) != 1:
        raise ValueError(f"GSP_INPUT_TEMPORAL_STACK_K={stack_k!r} is banned ({_C24})")
    if config.get("RECURRENT") and config.get("NEIGHBORS"):
        raise ValueError(f"R-GSP-N (RECURRENT with NEIGHBORS) is banned ({_C24})")
    enabled = [flag for flag in LEAKING_ENRICHMENT_FLAGS if config.get(flag)]
    if enabled:
        raise ValueError(f"{', '.join(enabled)} banned ({_C24}; these inputs leak "
                         "next-step features into the stored head input)")
