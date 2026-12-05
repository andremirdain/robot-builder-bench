"""Load the real Isaac Lab and Isaac Lab-Arena configuration code on a machine without Isaac Sim.

Both projects import lazily, so their config classes, Arena's environment builder and Arena's
progress tracker run anywhere once the libraries that only exist next to a simulator or a GPU are
replaced by mocks. Nothing loaded this way spawns a scene or steps physics: these tests cover how
the environment is *composed and scored*, not how it behaves in simulation.

Point the two environment variables at source checkouts of the pinned versions::

    WETLAB_ARENA_SRC=/path/to/IsaacLab-Arena WETLAB_ISAACLAB_SRC=/path/to/IsaacLab pytest tests
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

ARENA_SRC = os.environ.get("WETLAB_ARENA_SRC")
ISAACLAB_SRC = os.environ.get("WETLAB_ISAACLAB_SRC")

# Simulator-, GPU- or robot-controller-only packages. None of them is called while composing a config.
MOCKED_PACKAGES = (
    "isaacsim",
    "omni",
    "carb",
    "curobo",
    "newton",
    "pink",
    "pinocchio",
    "onnx",
    "onnxruntime",
    "rsl_rl",
    "tensordict",
    "usdrt",
)

_activated = False


class _MockFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serve a mock module for any import below one of the mocked packages."""

    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in MOCKED_PACKAGES:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        module = MagicMock(name=spec.name)
        module.__name__, module.__path__, module.__spec__, module.__loader__ = spec.name, [], spec, self
        return module

    def exec_module(self, module):
        pass


def unavailable_reason() -> str | None:
    """Why the offline Arena tests cannot run here, or None if they can."""
    if not ARENA_SRC or not ISAACLAB_SRC:
        return "set WETLAB_ARENA_SRC and WETLAB_ISAACLAB_SRC to source checkouts of Arena and Isaac Lab"
    if not Path(ARENA_SRC, "isaaclab_arena").is_dir() or not Path(ISAACLAB_SRC, "source", "isaaclab").is_dir():
        return "WETLAB_ARENA_SRC or WETLAB_ISAACLAB_SRC does not point at a source checkout"
    if not _activated and importlib.util.find_spec("isaacsim") is not None:
        return "Isaac Sim is installed here; run tests/test_in_simulator.py instead"
    for package in ("lazy_loader", "warp", "gymnasium", "yaml", "hydra", "trimesh", "scipy", "pydantic", "pxr"):
        if importlib.util.find_spec(package) is None:
            return f"the offline Arena tests need the '{package}' package"
    return None


def activate() -> None:
    """Put the checkouts on the import path and mock what cannot exist without a simulator."""
    global _activated
    if _activated:
        return
    assert unavailable_reason() is None, unavailable_reason()
    sources = sorted(str(path) for path in Path(ISAACLAB_SRC, "source").iterdir() if path.is_dir())
    sys.path[:0] = [*sources, ARENA_SRC, str(Path(ARENA_SRC, "isaaclab_arena_embodiments"))]
    sys.meta_path.append(_MockFinder())
    import pxr

    if not hasattr(pxr, "PhysxSchema"):  # only Isaac Sim's USD build ships the PhysX schema
        pxr.PhysxSchema = MagicMock(name="pxr.PhysxSchema")
        sys.modules["pxr.PhysxSchema"] = pxr.PhysxSchema
    _activated = True
