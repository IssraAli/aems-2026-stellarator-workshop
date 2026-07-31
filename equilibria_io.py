"""Save/load known equilibria as free-DOF .npy arrays with a JSON sidecar.

The DOF vector's length and meaning depend on the exact spline_kwargs it was
built with (axis_points, points_per_cs, n_cs, nfp, ... are all
student-configurable now, not just nfp), so the sidecar records the *whole*
kwargs dict, not just nfp -- loading rebuilds the model with that exact
config before assigning the DOF vector, so a saved equilibrium is portable
regardless of whatever config the app is currently showing.
"""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from spline_model import DEFAULT_SPLINE_KWARGS, SplineModel

EQUILIBRIA_DIR = Path(__file__).parent / "equilibria"

_SAFE_NAME = re.compile(r"[^A-Za-z0-9_-]+")


def _slugify(name: str) -> str:
    slug = _SAFE_NAME.sub("_", name.strip())
    if not slug:
        raise ValueError("name must contain at least one alphanumeric character")
    return slug


def save(model: SplineModel, name: str):
    slug = _slugify(name)
    EQUILIBRIA_DIR.mkdir(exist_ok=True)
    np.save(EQUILIBRIA_DIR / f"{slug}.npy", model.to_free_vector())
    sidecar = {
        "spline_kwargs": model.spline_kwargs,
        "label": name,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    (EQUILIBRIA_DIR / f"{slug}.json").write_text(json.dumps(sidecar, indent=2))


def list_saved() -> list[dict]:
    entries = []
    for path in sorted(EQUILIBRIA_DIR.glob("*.json")):
        sidecar = json.loads(path.read_text())
        entries.append({"slug": path.stem, **sidecar})
    return entries


def load(model: SplineModel, slug: str):
    sidecar = json.loads((EQUILIBRIA_DIR / f"{slug}.json").read_text())
    dof_vector = np.load(EQUILIBRIA_DIR / f"{slug}.npy")
    model.rebuild(sidecar["spline_kwargs"])
    model.from_free_vector(dof_vector)


def ensure_starter_equilibrium():
    """Ships one default (circular) equilibrium so the load dropdown isn't
    empty on first run."""
    if (EQUILIBRIA_DIR / "default_circular.json").exists():
        return
    model = SplineModel(DEFAULT_SPLINE_KWARGS)
    save(model, "default_circular")
