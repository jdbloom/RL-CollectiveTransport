import ast
import math
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.integration

MAIN = Path(__file__).resolve().parents[3] / "rl_code" / "Main.py"
TRACED = {"INSTRUMENT_TRACE": True}
WALL_CLOCK = {"run_time"}
ARGOS_PATCH = "argos/patches/argos3-chipmunk-poststep-insertion-order.patch"
LEARN_KEYS = {"actor_step", "gsp_step", "gsp_attempt", "learn_episode"}


def _mismatch(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    if a.shape != b.shape:
        return None
    if a.dtype.kind in "fc":
        return ~((a == b) | (np.isnan(a) & np.isnan(b)))
    return a != b


def _describe(a: np.ndarray, b: np.ndarray, first: tuple) -> str:
    if a.dtype.kind in "fc":
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        d[np.isnan(a) & np.isnan(b)] = 0
        d[np.isnan(d)] = np.inf
        return f"max|diff|={d.max():.3e} first at {first}: {a[first]!r} vs {b[first]!r}"
    return f"first at {first}: {a[first]!r} vs {b[first]!r}"


def _divergences(x: dict, y: dict, what: str, when) -> list[tuple[tuple, str]]:
    out = [((-1, -1), f"{what}: keys only on one side: {sorted(x.keys() ^ y.keys())}")] \
        if x.keys() != y.keys() else []
    for k in sorted(x.keys() & y.keys()):
        a, b = np.asarray(x[k]), np.asarray(y[k])
        ne = _mismatch(a, b)
        if ne is None:
            out.append(((-1, -1), f"{what}[{k}] shape {a.shape} vs {b.shape}"))
        elif ne.any():
            first = tuple(int(i) for i in np.argwhere(ne)[0])
            t = when(k, first[0] if first else 0)
            out.append((t, f"{what}[{k}] at (episode, step)={t}: {_describe(a, b, first)}"))
    return out


def _trace_when(trace):
    def when(k, row):
        if k in LEARN_KEYS:
            return int(trace["learn_episode"][row]), math.inf
        return int(trace["episode"][row]), int(trace["step"][row])
    return when


def _h5_when(k, row):
    return int(k.split("/")[0].removeprefix("episode_")), row


def _canon_trace(trace: dict) -> dict:
    t = dict(trace)
    t["policy_id"] = np.unique(t["policy_id"], return_inverse=True)[1]
    return t


def _weights(model_dir: Path) -> dict:
    files = sorted(p for p in model_dir.iterdir() if p.is_file())
    assert files, f"no saved models under {model_dir}"
    out = {}
    for f in files:
        for name, t in torch.load(f, map_location="cpu").items():
            out[f"{f.name}:{name}"] = t.detach().cpu().numpy()
    assert any("intention" in k for k in out), f"no GSP head weights in {[f.name for f in files]}"
    return out


def _h5(path: Path) -> dict:
    out = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and name.split("/")[-1] not in WALL_CLOCK:
            out[name] = obj[()]

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    assert out, f"no datasets in {path}"
    return out


def _run_divergences(a, b, with_trace: bool) -> list[tuple[tuple, str]]:
    found = []
    if with_trace:
        ta, tb = _canon_trace(a.trace), _canon_trace(b.trace)
        found += _divergences(ta, tb, "trace", _trace_when(ta))
    found += _divergences(_h5(a.h5_path), _h5(b.h5_path), "h5", _h5_when)
    found += _divergences(_weights(a.model_dir), _weights(b.model_dir), "weights",
                          lambda k, row: (math.inf, math.inf))
    return sorted(found, key=lambda f: f[0])


def _assert_identical(a, b, with_trace: bool):
    found = _run_divergences(a, b, with_trace)
    assert not found, (f"{len(found)} arrays diverge; earliest: {found[0][1]}\n"
                       f"(is ARGoS built with {ARGOS_PATCH}?)\n"
                       + "\n".join(msg for _, msg in found))


def test_same_seed_identical(run_main):
    a = run_main(TRACED, episodes=2, seed=2000)
    b = run_main(TRACED, episodes=2, seed=2000)
    assert a.trace and b.trace
    assert "[determinism] seeded seed=2000 " in a.log_text
    _assert_identical(a, b, with_trace=True)


def test_different_seed_differs(run_main):
    a = _canon_trace(run_main(TRACED, episodes=2, seed=2000).trace)
    b = _canon_trace(run_main(TRACED, episodes=2, seed=2001).trace)
    assert _divergences(a, b, "trace", _trace_when(a))


def test_trace_does_not_change_run(run_main):
    on = run_main(TRACED, episodes=2, seed=2000)
    off = run_main({"INSTRUMENT_TRACE": False}, episodes=2, seed=2000)
    assert on.trace and not off.trace
    _assert_identical(on, off, with_trace=False)


def _call_line(tree: ast.Module, name: str) -> int | None:
    for node in tree.body:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                f = sub.func
                callee = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
                if callee == name:
                    return node.lineno
    return None


def test_main_calls_apply_determinism():
    tree = ast.parse(MAIN.read_text())
    imported = any(
        isinstance(n, ast.ImportFrom) and n.module == "src.determinism"
        and any(a.name == "apply_determinism_settings" for a in n.names)
        for n in tree.body)
    assert imported, "Main.py must import apply_determinism_settings from src.determinism"
    seeded = _call_line(tree, "apply_determinism_settings")
    built = _call_line(tree, "Agent")
    assert seeded is not None, "Main.py never calls apply_determinism_settings"
    assert built is not None
    assert seeded < built, f"seeding at line {seeded} must precede Agent construction at {built}"


def test_determinism_enabled_must_be_bool(run_main):
    with pytest.raises(RuntimeError, match="DETERMINISM_ENABLED must be a bool, got 'false'"):
        run_main({"DETERMINISM_ENABLED": "false"}, episodes=1)
