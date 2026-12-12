import shutil
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RL_CODE = PROJECT_ROOT / "rl_code"
BASE_GATE = PROJECT_ROOT / "cert" / "base_gate.yml"
ARGOS_BIN = shutil.which("argos3")
TEST_EPISODE_TIME = 400
RUN_TIMEOUT_S = 1800
ARGOS_EXIT_GRACE_S = 60

ARGOS_ARGS = {
    "NUM_OBSTACLES": "--num_obstacles",
    "NUM_ROBOTS": "--num_robots",
    "MAX_NUM_ROBOT_FAILURES": "--max_num_robot_failures",
    "CHANCE_FAILURE": "--chance_failure",
    "NUM_EPISODES": "--num_episodes",
    "PORT": "--pytorch_port",
    "USE_GATE": "--use_gate",
    "GATE_CURRICULUM": "--gate_curriculum",
    "SEED": "--seed",
    "GATE_MIN": "--gate_minimum",
    "USE_PRISMS": "--use_prisms",
    "RANDOM_OBJECTS": "--random_objs",
    "TEST_PRISM": "--test_prism",
    "ARENA_X": "--arena_x",
    "ARENA_Y": "--arena_y",
    "WALL_NS_Y": "--wall_ns_y",
    "WALL_EW_X": "--wall_ew_x",
    "EPISODE_TIME": "--episode_time",
}

LAUNCH_MAIN = (
    "import logging, runpy, sys\n"
    "exp_name, log_path = sys.argv[1], sys.argv[2]\n"
    "handler = logging.FileHandler(log_path)\n"
    "handler.setFormatter(logging.Formatter('%(asctime)s %(name)s %(levelname)s %(message)s'))\n"
    "logging.getLogger('stelaris.' + exp_name).addHandler(handler)\n"
    "sys.argv = ['Main.py'] + sys.argv[3:]\n"
    "runpy.run_path('Main.py', run_name='__main__')\n"
)


@dataclass
class RunResult:
    trace: dict
    h5_path: Path
    log_text: str
    model_dir: Path
    run_dir: Path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _wait(main_proc, argos_proc, argos_log: Path):
    deadline = time.monotonic() + RUN_TIMEOUT_S
    argos_exit = None
    while main_proc.poll() is None:
        now = time.monotonic()
        if now > deadline:
            raise RuntimeError(f"Main.py did not finish within {RUN_TIMEOUT_S}s")
        rc = argos_proc.poll()
        if rc is not None:
            argos_exit = now if argos_exit is None else argos_exit
            if rc != 0 or now - argos_exit > ARGOS_EXIT_GRACE_S:
                raise RuntimeError(
                    f"ARGoS exited (rc={rc}) while Main.py was still running:\n"
                    f"{argos_log.read_text()[-4000:]}")
        time.sleep(0.5)


def _load_trace(trace_dir: Path) -> dict:
    files = sorted(trace_dir.glob("trace_ep*.npz"),
                   key=lambda p: int(p.stem.replace("trace_ep", "")))
    if not files:
        return {}
    parts = [dict(np.load(f)) for f in files]
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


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
        exp_name = f"cert_{uuid.uuid4().hex[:12]}"
        run_dir = tmp_path / exp_name
        for sub in ("Data", "Models", "plots"):
            (run_dir / sub).mkdir(parents=True)
        argos_file = run_dir / f"{exp_name}.argos"
        config.update({
            "EXP_NAME": exp_name,
            "ARGOS_FILE_NAME": argos_file.name,
            "NUM_EPISODES": episodes,
            "SEED": seed,
            "PORT": _free_port(),
            "TEST": test,
        })
        if model_num is not None:
            config["MODEL_NUM"] = model_num
        with open(run_dir / "agent_config.yml", "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)

        gen_cmd = [sys.executable, str(PROJECT_ROOT / "argos" / "generate_argos.py"),
                   "--argos_filename", str(argos_file)]
        for key, flag in ARGOS_ARGS.items():
            gen_cmd += [flag, str(config[key])]
        subprocess.run(gen_cmd, cwd=PROJECT_ROOT / "argos", check=True,
                       capture_output=True, text=True, timeout=60)

        main_args = [str(run_dir)]
        if test:
            main_args.append("--test")
            if model_num is not None:
                if model_dir is None:
                    raise ValueError("model_dir is required when model_num is given")
                path_num = model_num if path_model_num is None else path_model_num
                main_args += ["--model_path", str(Path(model_dir) / f"Episode_{path_num}")]

        main_args += [] if extra_args is None else list(extra_args)

        py_log = run_dir / "python_log.txt"
        with open(run_dir / "argos_out.txt", "w") as argos_out, \
                open(run_dir / "main_out.txt", "w") as main_out:
            argos_proc = subprocess.Popen([ARGOS_BIN, "-c", str(argos_file)],
                                          cwd=PROJECT_ROOT, stdout=argos_out,
                                          stderr=subprocess.STDOUT)
            main_proc = subprocess.Popen(
                [sys.executable, "-c", LAUNCH_MAIN, exp_name, str(py_log)] + main_args,
                cwd=RL_CODE, stdout=main_out, stderr=subprocess.STDOUT)
            try:
                _wait(main_proc, argos_proc, run_dir / "argos_out.txt")
            finally:
                for proc in (main_proc, argos_proc):
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=10)

        log_text = py_log.read_text() if py_log.exists() else ""
        log_text += (run_dir / "main_out.txt").read_text()
        if main_proc.returncode != 0:
            raise RuntimeError(f"Main.py exited {main_proc.returncode}:\n{log_text[-4000:]}")
        return RunResult(
            trace=_load_trace(run_dir / "trace"),
            h5_path=run_dir / f"{exp_name}.h5",
            log_text=log_text,
            model_dir=run_dir / "Models",
            run_dir=run_dir,
        )

    return _run
