from pathlib import Path

import pytest
import yaml

from scripts.cert.launch import ARGOS_BIN, RunResult, launch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASE_GATE = PROJECT_ROOT / "cert" / "base_gate.yml"
HDF5_MISSING = ("h5py is not installed; the cert integration tests read h5 logs. "
                "Install the poetry extra: poetry install -E hdf5")


def require_h5py():
    try:
        import h5py  # noqa: F401
    except ImportError as exc:
        raise ImportError(HDF5_MISSING) from exc


require_h5py()

TEST_EPISODE_TIME = 400
RUN_TIMEOUT_S = 1800


@pytest.fixture
def run_main(tmp_path):
    if ARGOS_BIN is None:
        pytest.skip("ARGoS3 not installed")

    def _run(overrides: dict, episodes: int = 2, seed: int = 2000,
             test: bool = False, model_num: int | None = None,
             model_dir: Path | None = None,
             extra_args: list | None = None,
             path_model_num: int | None = None) -> RunResult:
        with open(BASE_GATE) as f:
            config = yaml.safe_load(f)
        config["EPISODE_TIME"] = TEST_EPISODE_TIME
        config.update(overrides)
        return launch(tmp_path, config, episodes, seed, test, model_num, model_dir,
                      extra_args, path_model_num, RUN_TIMEOUT_S)

    return _run
