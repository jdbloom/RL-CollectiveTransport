# Known Non-Determinism

Updated alongside `rl_code/src/determinism.py`.

## Seeding contract

`Main.py` requires `SEED` and calls `apply_determinism_settings(SEED, DETERMINISM_ENABLED)`
before any network is built. Python `random`, NumPy's global RandomState (`SEED + 1`),
and torch (CPU, CUDA, MPS) are always seeded. `DETERMINISM_ENABLED: true` adds
`torch.use_deterministic_algorithms(True)`, cuDNN determinism, one ATen thread and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. cuBLAS reads that variable when its handle is
created on the first CUDA matmul, which happens after the call; this is untested on CUDA.

## ARGoS dynamics2d: post-step callback order (fixed by patch)

Chipmunk (bundled in ARGoS dynamics2d) runs post-step callbacks by iterating a hash
set keyed on the callback object's pointer (`cpSpaceStep.c`). Gripper lock/unlock
uses these callbacks, so when several robots grip in the same tick the grip
constraints are added in an order set by heap addresses. On macOS those addresses
vary between runs with thread/core scheduling, and the solver's constraint order
changes the payload state by 1-2 float32 ULP; the noise reaches rewards, GSP labels,
learning and then trajectories.

`argos/patches/argos3-chipmunk-poststep-insertion-order.patch` runs the callbacks in
insertion order. ARGoS must be rebuilt and reinstalled with it on every machine;
without it `tests/integration/cert/test_determinism_production.py` fails and names
the earliest diverging array.

## DataLoader workers

The codebase does not use `torch.utils.data.DataLoader`. If one is added, use
`num_workers=0` when `DETERMINISM_ENABLED` is true.
