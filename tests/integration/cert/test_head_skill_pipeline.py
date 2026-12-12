import json

import numpy as np
import pytest
import yaml

from scripts.cert.head_skill import checkpoint_digests, head_dataset, main
from scripts.cert.launch import ARGOS_BIN

from .conftest import BASE_GATE

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(ARGOS_BIN is None, reason="ARGoS3 not installed")]
EPISODE_TIME = 300
EVAL_EPISODES = 2


def test_pipeline_end_to_end(tmp_path):
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(yaml.safe_dump(yaml.safe_load(BASE_GATE.read_text())))
    common = ["--config", str(cfg), "--episode-time", str(EPISODE_TIME), "--seed", "2000"]
    main(["train", *common, "--episodes", "1", "--out", str(tmp_path / "train")])
    tr = json.loads((tmp_path / "train" / "train.json").read_text())
    assert tr["offset"] == 1000 and len(tr["head_updates"]) == 1
    assert tr["actor_learn_steps"] > 0
    main(["eval", *common, "--episodes", str(EVAL_EPISODES),
          "--model-dir", str(tmp_path / "train" / tr["run_dir"] / "Models"),
          "--model-num", "0", "--out", str(tmp_path / "eval")])
    ev = json.loads((tmp_path / "eval" / "eval.json").read_text())
    assert ev["n_crashed"] == 0 and ev["arm"] == "GSP-N"
    assert ev["train_seed"] == 2000 and ev["eval_seeds"] == [2000100, 2000101]
    models = tmp_path / "train" / tr["run_dir"] / "Models"
    assert (ev["checkpoint_digest"], ev["checkpoint_head_digest"]) == \
        checkpoint_digests(models, 0)

    d = head_dataset([tmp_path / "eval" / t for t in ev["trace_dirs"]], EPISODE_TIME)
    assert d["y"].size == EVAL_EPISODES * (EPISODE_TIME - 1) * 4
    assert np.isfinite(d["pred"]).all()

    main(["report", "--eval", str(tmp_path / "eval"), "--train", str(tmp_path / "train"),
          "--n-boot", "1000", "--design-check", "off", "--out", str(tmp_path / "report.json")])
    r = json.loads((tmp_path / "report.json").read_text())
    point = r["curves"]["2000"][0]
    assert point["status"]["status"] == "VALID"
    m = point["metrics"]
    assert np.isfinite([m["r2_head"], m["r2_const"], m["r2_persist"]]).all()
    assert r["design"] == "NOT PRE-REGISTERED"
    assert r["primary"]["verdict"] == r["secondary"]["verdict"] == "NOT PRE-REGISTERED"
    assert m["n_early_end"] == 0
    assert r["head_updates"]["2000"]["total"] == tr["head_updates_total"]
    print(f"\nHEAD-SKILL r2_head={m['r2_head']:.4f} r2_const={m['r2_const']:.4f} "
          f"r2_persist={m['r2_persist']:.4f} saturated={m['saturated_frac']:.4f} "
          f"head_updates={tr['head_updates']}")
