"""Resolve the local implementation and fingerprint its reproducible source."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def configure_imports():
    hrp = ROOT / "HRP"
    paths = [hrp, hrp / "impls", HERE.parent / "cuda_5090"]
    sys.path[:0] = [str(path) for path in paths if str(path) not in sys.path]


def source_files():
    """Read only the public code, configuration, and dependency declarations."""
    for name in ("pilot.py", "hrm300k.py", "sweep.py", "sweep_profiles.py", "play_eval.py", "package.py"):
        path = HERE / name
        yield path.relative_to(ROOT).as_posix(), path
    for name in ("prepare_data.py", "requirements.txt", "requirements-cpu.txt"):
        path = HERE.parent / "cuda_5090" / name
        yield path.relative_to(ROOT).as_posix(), path
    hrp = ROOT / "HRP"
    for name in ("joint_planner_v0_antmaze_giant.json", "navigation_hrm_action.json"):
        path = hrp / "configs" / name
        yield path.relative_to(ROOT).as_posix(), path
    for folder in ("impls/agents", "impls/utils", "impls/networks", "ogbench"):
        for path in sorted((hrp / folder).rglob("*")):
            if path.is_file() and path.suffix in (".py", ".xml") and not path.is_symlink():
                yield path.relative_to(ROOT).as_posix(), path
