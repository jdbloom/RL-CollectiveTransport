import re

import pytest
import torch

from .test_eval_mode import SAVED_EP, _checkpoint

pytestmark = pytest.mark.integration

LOADED = re.compile(r"LOADED checkpoint=(\S+) sha=([0-9a-f]{64})")
HEAD_LOADED = re.compile(r"LOADED gsp_head_checkpoint=(\S+) sha=([0-9a-f]{64})")


def test_test_mode_without_model_num_raises(run_main):
    with pytest.raises(RuntimeError, match="MODEL_NUM required in test mode"):
        run_main({}, episodes=1, test=True, model_num=None)


def test_loaded_weights_match_file(run_main):
    train = run_main({}, episodes=2)
    test = run_main({}, episodes=1, test=True, model_num=SAVED_EP,
                    model_dir=train.model_dir)
    m = LOADED.search(test.log_text)
    assert m, test.log_text[-2000:]
    assert m.group(1).endswith(f"Models/Episode_{SAVED_EP}")
    assert m.group(2) == _checkpoint(train.model_dir, SAVED_EP)
    assert not HEAD_LOADED.search(test.log_text)


def test_model_num_must_match_model_path(run_main):
    train = run_main({}, episodes=2)
    with pytest.raises(RuntimeError, match="MODEL_NUM 7 does not match"):
        run_main({}, episodes=1, test=True, model_num=7, path_model_num=SAVED_EP,
                 model_dir=train.model_dir)


def test_gsp_head_checkpoint_logged_separately(run_main, tmp_path):
    train = run_main({}, episodes=2)
    head_files = [p for p in train.model_dir.glob(f"Episode_{SAVED_EP}_*intention*")
                  if not p.name.endswith("_feature_stats.npz")]
    actor = [p for p in head_files if "target" not in p.name and "critic" not in p.name]
    assert len(actor) == 1, head_files
    snap = tmp_path / "head.pt"
    torch.save(torch.load(actor[0], map_location="cpu"), snap)
    test = run_main({}, episodes=1, test=True, model_num=SAVED_EP,
                    model_dir=train.model_dir, extra_args=["--best_gsp_ckpt", str(snap)])
    assert LOADED.search(test.log_text)
    h = HEAD_LOADED.search(test.log_text)
    assert h and h.group(1) == str(snap)


def test_gsp_head_checkpoint_missing_file_fails_loud(run_main, tmp_path):
    train = run_main({}, episodes=2)
    with pytest.raises(RuntimeError, match="best_gsp_ckpt .* does not exist"):
        run_main({}, episodes=1, test=True, model_num=SAVED_EP, model_dir=train.model_dir,
                 extra_args=["--best_gsp_ckpt", str(tmp_path / "nope.pt")])


def test_gsp_head_checkpoint_outside_test_mode_fails_loud(run_main, tmp_path):
    snap = tmp_path / "head.pt"
    snap.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="best_gsp_ckpt requires test mode"):
        run_main({}, episodes=1, extra_args=["--best_gsp_ckpt", str(snap)])
