"""Seed every RNG Main.py consumes and optionally force deterministic kernels.

Call before any network is built. Seeding is unconditional: a run with a SEED
is a seeded run. ``enabled`` (config ``DETERMINISM_ENABLED``) adds the costly
settings: deterministic algorithms, cuDNN determinism, one ATen thread, and
``CUBLAS_WORKSPACE_CONFIG`` (read by cuBLAS at handle creation, which happens
lazily on the first CUDA matmul, so setting it here precedes it).

NumPy's global RandomState gets ``seed + 1``; ``ReplayBuffer.sample_buffer``
draws from it via ``np.random.choice``.
"""
import os
import random

import numpy as np
import torch as T


def apply_determinism_settings(seed: int, enabled: bool) -> None:
    random.seed(seed)
    np.random.seed(seed + 1)
    T.manual_seed(seed)
    if T.cuda.is_available():
        T.cuda.manual_seed_all(seed)
    if T.backends.mps.is_available():
        T.mps.manual_seed(seed)

    if enabled:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        T.use_deterministic_algorithms(True)
        T.backends.cudnn.deterministic = True
        T.backends.cudnn.benchmark = False
        T.set_num_threads(1)

    print(
        f"[determinism] seeded seed={seed} replay_seed={seed + 1} "
        f"deterministic_algorithms={enabled} torch_threads={T.get_num_threads()} "
        f"cublas_ws={os.environ.get('CUBLAS_WORKSPACE_CONFIG')}",
        flush=True,
    )
