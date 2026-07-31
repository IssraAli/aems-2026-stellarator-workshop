"""Builds the 3D Plotly figure: the surface mesh (optionally |B|-colored
from a DESC solve), the control net, and clickable control points.
"""

import numpy as np
import plotly.graph_objects as go
from scipy.spatial import cKDTree

from spline_model import HANDLE_KIND_CS_ZETA, SplineModel

_KIND_COLOR = {
    "axis": "#e07a5f",
    "cs_point": "#3d5a80",
}
_SELECTED_COLOR = "#f2cc8f"
_FLAT_SURFACE_COLOR = "#98c1d9"
_NET_COLOR = "#444444"

# Rendering-only resolution, independent of the surface's own M/N-driven
# quadpoints used for VMEC export / DESC / the confinement geometry --
# gamma_lin() evaluates at arbitrary points without touching those. Full
# rebuilds only happen once per completed interaction now (drag settles on
# mouseup, not continuously -- see app.py's _dof_slider comment for why the
# real-time-per-tick version was reverted), so there's headroom to spend on
# visual quality: 101x102 costs ~73ms to evaluate (benchmarked directly),
# ~59ms more than the previous 31x32, which is a fine addition to a
# once-per-release rebuild but would have been a bad idea during continuous
# per-tick dragging.
_RENDER_N_PHI = 101
_RENDER_N_THETA = 102


def _render_grid_xyz(surf):
    # endpoint=True (N+1 points, closing back to the start value) in both
    # directions -- phi and theta are periodic fractions in [0, 1), so
    # without the repeated closing point at 1.0 the rendered mesh leaves a
    # visible gap/seam where it should wrap back around on itself.
    phi = np.linspace(0, 1, _RENDER_N_PHI + 1, endpoint=True)
    theta = np.linspace(0, 1, _RENDER_N_THETA + 1, endpoint=True)
    phi_grid, theta_grid = np.meshgrid(phi, theta, indexing="ij")
    data = np.zeros((phi_grid.size, 3))
    surf.gamma_lin(data, phi_grid.ravel(), theta_grid.ravel())
    return data.reshape(_RENDER_N_PHI + 1, _RENDER_N_THETA + 1, 3)


# go.Surface's default contours have highlight=True on x/y/z -- on hover,
# Plotly draws a highlighted line tracing the surface at the hovered grid
# coordinate in each direction ("projecting the cursor onto the surface").
# show=False (static contour lines) + highlight=False (the hover-triggered
# ones) turns off both. Became much more visually prominent after bumping
# the render grid to 101x102 -- more grid lines for the same effect.
_NO_CONTOURS = dict(
    x=dict(show=False, highlight=False),
    y=dict(show=False, highlight=False),
    z=dict(show=False, highlight=False),
)


def surface_trace(model: SplineModel, bfield: dict | None = None) -> go.Surface:
    gamma = _render_grid_xyz(model.surface)

    if bfield and bfield.get("points"):
        # DESC's own boundary grid uses a flux-coordinate theta, not the
        # same geometric theta our render grid is sampled at -- the two
        # don't correspond point-for-point even though they describe the
        # same boundary, so this maps by nearest 3D position rather than
        # assuming any index alignment. Cheap (checked: <1ms for grids this
        # size) since it's only a KDTree query, not a fit.
        tree = cKDTree(np.asarray(bfield["points"]))
        flat_xyz = gamma.reshape(-1, 3)
        _, idx = tree.query(flat_xyz)
        surfacecolor = np.asarray(bfield["values"])[idx].reshape(gamma.shape[:2])
        return go.Surface(
            x=gamma[:, :, 0],
            y=gamma[:, :, 1],
            z=gamma[:, :, 2],
            surfacecolor=surfacecolor,
            # Opaque only once a DESC solve has actually colored the
            # surface -- semi-transparent otherwise (see the plain-color
            # branch below), so this is the one visual cue that what's
            # shown is real physics, not just the shape.
            opacity=1.0,
            # RdBu_r: matches desc.plotting.plot_3d's own default colormap.
            colorscale="RdBu_r",
            colorbar=dict(title="|B|", len=0.6),
            contours=_NO_CONTOURS,
            hoverinfo="none",
            name="surface",
        )

    return go.Surface(
        x=gamma[:, :, 0],
        y=gamma[:, :, 1],
        z=gamma[:, :, 2],
        opacity=0.55,
        colorscale=[[0, _FLAT_SURFACE_COLOR], [1, _FLAT_SURFACE_COLOR]],
        showscale=False,
        contours=_NO_CONTOURS,
        # 'none' (not 'skip'): per Plotly's docs, hoverinfo='skip' excludes
        # this trace from hover AND click event processing entirely, which
        # can swallow clicks that land on the mesh instead of letting them
        # fall through to a marker at/near the same spot. 'none' just
        # suppresses the tooltip text while keeping normal event handling.
        hoverinfo="none",
        name="surface",
    )


def control_net_trace(model: SplineModel) -> go.Scatter3d:
    """The NURBS control net: the polygon of points that actually defines
    the surface, not the smoothed surface itself -- a closed ring per
    cross-section, a closed "rail" connecting the same point-index across
    every cross-section around the full device, and the axis polyline.
    Drawn as one trace with None-separated segments (Plotly's standard way
    to pack many disconnected line segments into a single trace).
    """
    surf = model.surface
    cs_xyz = surf._get_control_points_xyz()  # list of (n_pts, 3) arrays, one per full-device cross-section
    axis_xyz = surf.axis._get_control_points_xyz()  # (n_cs_full, 3)

    xs, ys, zs = [], [], []

    def _add_loop(points):
        for p in points:
            xs.append(p[0])
            ys.append(p[1])
            zs.append(p[2])
        xs.append(points[0][0])
        ys.append(points[0][1])
        zs.append(points[0][2])
        xs.append(None)
        ys.append(None)
        zs.append(None)

    _add_loop(axis_xyz)
    for ring in cs_xyz:
        _add_loop(ring)
    n_pts_per_cs = len(cs_xyz[0])
    for j in range(n_pts_per_cs):
        _add_loop([ring[j] for ring in cs_xyz])

    return go.Scatter3d(
        x=xs,
        y=ys,
        z=zs,
        mode="lines",
        line=dict(color=_NET_COLOR, width=2),
        hoverinfo="none",
        name="control net",
    )


def control_point_trace(model: SplineModel, selected_id: str | None) -> go.Scatter3d:
    ids, xs, ys, zs, colors, sizes = [], [], [], [], [], []
    all_xyz = model.get_all_point_xyz()
    for hid, handle in model.handles.items():
        if handle.kind == HANDLE_KIND_CS_ZETA:
            continue
        x, y, z = all_xyz[hid]
        ids.append(hid)
        xs.append(x)
        ys.append(y)
        zs.append(z)
        is_selected = hid == selected_id
        colors.append(_SELECTED_COLOR if is_selected else _KIND_COLOR[handle.kind])
        # Bigger than a default marker on purpose -- these sit close to the
        # surface mesh in most configurations (e.g. the default near-circular
        # starting shape), and a bigger target is less likely to lose the
        # 3D pick to the mesh underneath it.
        sizes.append(16 if is_selected else 9)

    return go.Scatter3d(
        x=xs,
        y=ys,
        z=zs,
        mode="markers",
        marker=dict(size=sizes, color=colors),
        customdata=ids,
        hovertemplate="%{customdata}<extra></extra>",
        name="control points",
    )


_NO_GRID_AXIS = dict(
    showgrid=False,
    showbackground=False,
    showticklabels=False,
    zeroline=False,
    title="",
    # showspikes: the dashed lines Plotly projects from the cursor out to
    # each axis wall on hover -- off along with everything else here.
    showspikes=False,
)


def figure(model: SplineModel, selected_id: str | None = None, bfield: dict | None = None) -> go.Figure:
    fig = go.Figure(
        data=[
            surface_trace(model, bfield),
            control_net_trace(model),
            control_point_trace(model, selected_id),
        ]
    )
    fig.update_layout(
        scene=dict(
            aspectmode="data",
            xaxis=_NO_GRID_AXIS,
            yaxis=_NO_GRID_AXIS,
            zaxis=_NO_GRID_AXIS,
            # Plotly's default for 3D scenes. A prior attempt to bind orbit
            # to right-click only (via custom JS toggling this at
            # mousedown) broke camera control entirely -- Plotly's own
            # internal mousedown handler almost certainly runs first and
            # decides the drag's behavior before external JS can update
            # this value, so the toggle came too late to matter. Left-drag
            # orbit and plain (no-movement) clicks for point selection
            # already coexist fine under Plotly's own click/drag
            # disambiguation -- reverted to that rather than a broken
            # custom binding.
            dragmode="orbit",
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
        # Keeps the camera angle fixed across re-renders (every slider drag
        # rebuilds this figure from scratch) -- without this Plotly resets
        # to the default view on every update, which makes dragging
        # unusable. Doesn't cover Dash's dev-server hot-reload though (see
        # app.py's app.run() call) -- that's a full page reload, which
        # resets client-side state (including this) no matter what.
        uirevision="constant",
    )
    return fig
