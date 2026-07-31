"""Writes a closed, watertight binary STL mesh directly from the surface's
own control-point-defined shape -- no CAD library needed. STL is just a flat
list of triangles + normals, unlike STEP's proper B-spline surface entities,
so there's no lossy mesh-reconstruction step to worry about, and (unlike
SurfaceBSpline.to_vtk(), which needs gammadash1/2_impl that this class
doesn't implement -- see app.py's to_RZFourier() workaround for VTK) no
analytic-derivative dependency either: normals here are computed numerically
from the triangles themselves, straight off gamma_lin() point evaluations.
"""

import struct

import numpy as np

# Higher than mesh_view.py's live-render resolution on purpose -- this only
# runs once per export click, not on every interaction, so there's no
# responsiveness cost to spend on a smoother printed surface.
_STL_N_PHI = 200
_STL_N_THETA = 200


def _closed_grid_xyz(surf, n_phi, n_theta):
    phi = np.linspace(0, 1, n_phi + 1, endpoint=True)
    theta = np.linspace(0, 1, n_theta + 1, endpoint=True)
    phi_grid, theta_grid = np.meshgrid(phi, theta, indexing="ij")
    data = np.zeros((phi_grid.size, 3))
    surf.gamma_lin(data, phi_grid.ravel(), theta_grid.ravel())
    gamma = data.reshape(n_phi + 1, n_theta + 1, 3)
    # gamma_lin() evaluates phi=0 and phi=1 (same physical point) bit-
    # identically, but theta=0 vs theta=1 only agrees to ~1e-16 (checked
    # directly) -- fine for rendering, not for a file meant to go through a
    # real slicer, where even that tiny a gap can register as a
    # non-manifold edge. Force exact closure rather than relying on
    # evaluation noise happening to be small enough.
    gamma[-1] = gamma[0]
    gamma[:, -1] = gamma[:, 0]
    return gamma


def _triangulate_closed_grid(gamma: np.ndarray) -> np.ndarray:
    """gamma: (n_phi+1, n_theta+1, 3), periodic-closed in both directions
    (gamma[0] == gamma[-1], gamma[:, 0] == gamma[:, -1]). Returns
    (n_triangles, 3, 3): each quad cell split into 2 triangles.
    """
    n_phi = gamma.shape[0] - 1
    n_theta = gamma.shape[1] - 1
    p00 = gamma[:-1, :-1]
    p10 = gamma[1:, :-1]
    p01 = gamma[:-1, 1:]
    p11 = gamma[1:, 1:]
    tri_a = np.stack([p00, p10, p11], axis=-2).reshape(-1, 3, 3)
    tri_b = np.stack([p00, p11, p01], axis=-2).reshape(-1, 3, 3)
    triangles = np.empty((n_phi * n_theta * 2, 3, 3))
    triangles[0::2] = tri_a
    triangles[1::2] = tri_b
    return triangles


def _face_normals(triangles: np.ndarray) -> np.ndarray:
    v0, v1, v2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    n = np.cross(v1 - v0, v2 - v0)
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return n / norm


def _ensure_outward(triangles: np.ndarray) -> np.ndarray:
    """Flips winding (and with it, the normals) if the mesh is inside-out.

    Checked via the divergence-theorem signed volume (sum over triangles of
    v0 . (v1 x v2) / 6) rather than any visual/heuristic check -- negative
    means the current winding order traces each face clockwise as seen from
    outside, i.e. inward-facing normals.
    """
    v0, v1, v2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    signed_volume = np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0
    if signed_volume < 0:
        triangles = triangles[:, [0, 2, 1], :]
    return triangles


def write_stl(surf, path, n_phi=_STL_N_PHI, n_theta=_STL_N_THETA):
    gamma = _closed_grid_xyz(surf, n_phi, n_theta)
    triangles = _triangulate_closed_grid(gamma)
    triangles = _ensure_outward(triangles)
    normals = _face_normals(triangles)

    with open(path, "wb") as f:
        f.write(b"\0" * 80)  # binary STL header, unused
        f.write(struct.pack("<I", len(triangles)))
        for n, tri in zip(normals, triangles):
            f.write(struct.pack("<3f", *n))
            for vertex in tri:
                f.write(struct.pack("<3f", *vertex))
            f.write(struct.pack("<H", 0))  # attribute byte count, unused
