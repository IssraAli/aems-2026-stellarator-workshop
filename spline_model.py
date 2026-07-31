"""Wraps a simsopt SurfaceBSpline instance with a UI-friendly handle registry.

A "handle" is one draggable-in-spirit control point: an axis point, a
cross-section point, or a cross-section's position along the axis
(cs_zeta). Each handle maps to an owning Optimizable sub-object and a list
of its free (not fixed) local DOF names -- what ends up free/fixed, and
whether a free DOF reads as a plain (r, theta)/(r, z) point position at all,
depends on the exact spline_kwargs combination (nurbs, cs_global_angle_free,
axis_angles_fixed, cs_equispaced, ...), which is now student-configurable
(see app.py's "Spline representation" section) rather than fixed -- the
handle registry adapts to whatever's actually free on the constructed
surface rather than assuming a specific combination.
"""

from dataclasses import dataclass

import numpy as np
from simsopt.geo.surfacespline import SurfaceBSpline

# The app's starting configuration -- students can override any of these
# via the "Spline representation" section, which rebuilds the model with a
# whole new kwargs dict (see rebuild() below). This also happens to match a
# known-working QA stellarator's kwargs (see equilibria/qa_stellarator.json),
# so loading that equilibrium doesn't require a config change first.
DEFAULT_SPLINE_KWARGS = dict(
    axis_points=3,
    points_per_cs=4,
    n_cs=5,
    nfp=2,
    M=9,
    N=4,
    p_u=3,
    p_v=3,
    cs_equispaced=False,
    rays_equispaced=False,
    cs_global_angle_free=False,
    axis_angles_fixed=True,
    cs_basis="polar",
    nurbs=False,
    use_bishop_frame=True,
)

HANDLE_KIND_AXIS = "axis"
HANDLE_KIND_CS_POINT = "cs_point"
HANDLE_KIND_CS_ZETA = "cs_zeta"


def is_distance_dof(name: str) -> bool:
    """True for DOFs that are physical distances (r_axis_i, z_axis_i, r_j
    within a cross section) as opposed to angles (theta_j, the cs_zeta_i
    toroidal position, zeta_axis_i if ever free) or NURBS weights (w_j).
    Multiplying an angle or a weight by a scale factor doesn't mean
    anything geometrically, so the global distance-scale slider (app.py)
    only touches DOFs this returns True for.

    Relies on the naming convention _name_dofs() in surfacespline.py uses
    (r_axis_i/z_axis_i/zeta_axis_i for the axis, r_i/theta_i/w_i within a
    cross section) -- checked directly that this cleanly separates
    distances from angles/weights, including the "zeta_axis" case, which
    starts with "z" but not "z_".
    """
    return name.startswith(("r_", "z_"))


@dataclass
class Handle:
    id: str
    kind: str
    owner: object
    dof_names: list[str]


class SplineModel:
    def __init__(self, spline_kwargs: dict | None = None):
        self.spline_kwargs: dict = {}
        self.surface: SurfaceBSpline | None = None
        self.handles: dict[str, Handle] = {}
        self.rebuild(spline_kwargs if spline_kwargs is not None else DEFAULT_SPLINE_KWARGS)

    @property
    def nfp(self) -> int:
        return self.spline_kwargs["nfp"]

    def rebuild(self, spline_kwargs: dict):
        # Build into a local first -- if SurfaceBSpline(...) rejects the
        # kwargs (e.g. a bad combination from the config form), nothing on
        # self gets mutated, so the model is left in its previous, still
        # -valid state rather than a half-updated one (spline_kwargs saying
        # one thing, surface/handles reflecting another).
        surface = SurfaceBSpline(**spline_kwargs)
        self.spline_kwargs = dict(spline_kwargs)
        self.surface = surface
        self.handles = self._build_handles()

    def _build_handles(self) -> dict[str, Handle]:
        surf = self.surface
        handles: dict[str, Handle] = {}

        axis = surf.axis
        for i in range(axis.n_ctrl_pts):
            candidates = [f"r_axis_{i}", f"z_axis_{i}"]
            free = [n for n in candidates if not axis.is_fixed(n)]
            if free:
                hid = f"axis:{i}"
                handles[hid] = Handle(hid, HANDLE_KIND_AXIS, axis, free)

        for i, cs in enumerate(surf.cs_list):
            for j in range(cs.n_pts):
                candidates = [f"r_{j}", f"theta_{j}"]
                free = [n for n in candidates if not cs.is_fixed(n)]
                if free:
                    hid = f"cs:{i}:pt:{j}"
                    handles[hid] = Handle(hid, HANDLE_KIND_CS_POINT, cs, free)

        for i in range(surf.n_cs):
            name = f"cs_zeta{i}"
            if not surf.is_fixed(name):
                hid = f"cszeta:{i}"
                handles[hid] = Handle(hid, HANDLE_KIND_CS_ZETA, surf, [name])

        return handles

    def get_point_xyz(self, handle_id: str) -> np.ndarray:
        """Position of a handle's representative point, for rendering.

        cs_zeta handles don't own a single 3D point (they slide a whole
        cross-section along the axis) -- callers should skip them for
        marker placement and only use them to populate the slider panel.
        """
        handle = self.handles[handle_id]
        surf = self.surface
        if handle.kind == HANDLE_KIND_AXIS:
            idx = int(handle_id.split(":")[1])
            return surf.axis._get_control_points_xyz()[idx]
        if handle.kind == HANDLE_KIND_CS_POINT:
            _, cs_idx, _, pt_idx = handle_id.split(":")
            cs_idx, pt_idx = int(cs_idx), int(pt_idx)
            return surf._get_control_points_xyz()[cs_idx][pt_idx]
        raise ValueError(f"handle {handle_id!r} has no single point position")

    def get_all_point_xyz(self) -> dict[str, np.ndarray]:
        """Same as calling get_point_xyz() for every point handle, but
        computes each of the two underlying control-point arrays once and
        reuses them, instead of recomputing the whole array from scratch
        per point -- _get_control_points_xyz() re-walks every cross section
        each time it's called, so calling it once per marker (as
        get_point_xyz does) made rendering the point cloud scale with the
        number of markers for no reason.
        """
        surf = self.surface
        axis_xyz = surf.axis._get_control_points_xyz()
        cs_xyz = surf._get_control_points_xyz()
        out = {}
        for hid, handle in self.handles.items():
            if handle.kind == HANDLE_KIND_AXIS:
                idx = int(hid.split(":")[1])
                out[hid] = axis_xyz[idx]
            elif handle.kind == HANDLE_KIND_CS_POINT:
                _, cs_idx, _, pt_idx = hid.split(":")
                out[hid] = cs_xyz[int(cs_idx)][int(pt_idx)]
        return out

    def set_dof(self, handle_id: str, dof_name: str, value: float):
        handle = self.handles[handle_id]
        handle.owner.set(dof_name, value)

    def dof_value(self, handle_id: str, dof_name: str) -> float:
        handle = self.handles[handle_id]
        return handle.owner.get(dof_name)

    def dof_bounds(self, handle_id: str, dof_name: str) -> tuple[float, float]:
        handle = self.handles[handle_id]
        owner = handle.owner
        idx = owner.local_dof_names.index(dof_name)
        return float(owner.lower_bounds[idx]), float(owner.upper_bounds[idx])

    def distance_dof_handles(self) -> list[tuple[str, str]]:
        """(handle_id, dof_name) for every currently free distance DOF --
        see is_distance_dof. Used for the global distance-scale slider.
        """
        return [
            (hid, name)
            for hid, handle in self.handles.items()
            for name in handle.dof_names
            if is_distance_dof(name)
        ]

    def to_free_vector(self) -> np.ndarray:
        return np.array(self.surface.x)

    def from_free_vector(self, arr: np.ndarray):
        self.surface.x = np.asarray(arr)
