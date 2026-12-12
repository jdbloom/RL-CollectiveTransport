import pytest

import run_baseline_experiments


def test_find_best_model_raises_with_brief_message(tmp_path):
    with pytest.raises(NotImplementedError) as exc:
        run_baseline_experiments.find_best_model(str(tmp_path), str(tmp_path))
    assert str(exc.value) == "best-of-K selection is banned; pass explicit episodes"


def test_make_config_requires_explicit_model_num():
    with pytest.raises(ValueError, match="MODEL_NUM required in test mode"):
        run_baseline_experiments.make_config(
            "x", 0, 0, 0, 0, 0, 0, 5555, 1, test=True)
