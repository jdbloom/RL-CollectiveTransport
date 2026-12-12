# Known Non-Determinism

Updated alongside `rl_code/src/determinism.py`.

## Seeding contract

`Main.py` requires `SEED` and calls `apply_determinism_settings(SEED, DETERMINISM_ENABLED)`
before any network is built. Python `random`, NumPy's global RandomState (`SEED + 1`),
and torch (CPU, CUDA, MPS) are always seeded. `DETERMINISM_ENABLED: true` adds
`torch.use_deterministic_algorithms(True)`, cuDNN determinism, one ATen thread and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. cuBLAS reads that variable when its handle is
created on the first CUDA matmul, which happens after the call; this is untested on CUDA.

## ARGoS physics: not bit-reproducible (macOS, arm64)

`tests/integration/cert/test_determinism_production.py` runs the production path
(ARGoS + `Main.py`) twice with the same seed. The Python side is deterministic for
identical inputs (`tests/test_agent/test_trace_forward_side_effects.py`,
`tests/test_agent/test_determinism.py`), but ARGoS returns values that differ by
1-2 float32 ULP between runs, in both the GSP-N and IC arms: payload `comY` and
`cyl_angle` (raw object stats) from about step 14-75 of episode 0, while robot
positions are still bit-identical. The noise reaches rewards and GSP labels, then
learning, and from episode 1 the trajectories themselves. Root cause inside ARGoS
(dynamics2d / loop functions) is not yet identified. Until it is, the same-seed and
trace-on/off integration tests fail and name the earliest diverging array.

## DataLoader workers

The codebase does not use `torch.utils.data.DataLoader`. If one is added, use
`num_workers=0` when `DETERMINISM_ENABLED` is true.
