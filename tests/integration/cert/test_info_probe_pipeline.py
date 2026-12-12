import json

import numpy as np
import pytest
import yaml

from scripts.cert.launch import ARGOS_BIN
from scripts.cert.run_info_probe import evaluate, main, train

from .conftest import BASE_GATE

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(ARGOS_BIN is None, reason="ARGoS3 not installed")]
EPISODE_TIME = 300


def _config():
    with open(BASE_GATE) as f:
        return yaml.safe_load(f)


def test_untrained_checkpoint_never_learns(tmp_path):
    run = train(tmp_path, _config(), seed=2000, episodes=1, untrained=True,
                episode_time=EPISODE_TIME)
    assert run["model_num"] == 0
    assert run["actor_learn_steps"] == 0
    assert list((tmp_path / run["run_dir"]).glob("Models/Episode_0_*"))


def test_trained_checkpoint_learns(tmp_path):
    run = train(tmp_path, _config(), seed=2000, episodes=1, untrained=False,
                episode_time=EPISODE_TIME)
    assert run["actor_learn_steps"] > 0


def test_missing_checkpoint_counts_as_crashed(tmp_path):
    out = evaluate(tmp_path, _config(), seed=2000, model_dir=tmp_path / "nope",
                   model_num=0, n_episodes=2, episode_time=EPISODE_TIME)
    assert out["n_crashed"] == 2 and out["trace_dirs"] == []
    assert len(out["errors"]) == 2


def test_pipeline_end_to_end(tmp_path):
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(yaml.safe_dump(_config()))
    common = ["--config", str(cfg), "--episode-time", str(EPISODE_TIME)]
    main(["train", *common, "--seed", "2000", "--episodes", "1", "--untrained",
          "--out", str(tmp_path / "train")])
    train_json = json.loads((tmp_path / "train" / "train.json").read_text())
    main(["eval", *common, "--seed", "2000", "--episodes", "4",
          "--model-dir", str(tmp_path / "train" / train_json["run_dir"] / "Models"),
          "--model-num", str(train_json["model_num"]), "--out", str(tmp_path / "eval")])
    main(["probe", "--eval", str(tmp_path / "eval"), "--n-boot", "100", "--n-perm", "200",
          "--out", str(tmp_path / "probe.json")])
    r = json.loads((tmp_path / "probe.json").read_text())
    assert r["crashes"] == {"2000": [0, 4]} and r["seeds"] == [2000]
    assert r["arm"] == "IC" and r["model_num"] == 0
    assert r["n_rows"] == 4 * (EPISODE_TIME - 1) * 4
    assert r["verdict"]["verdict"] in {"PASS", "FAIL", "INVALID"}
    assert np.isfinite(r["target"]["delta"]) and np.isfinite(r["control"]["delta"])
