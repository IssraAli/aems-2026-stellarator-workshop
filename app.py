"""Dash app: shape a stellarator boundary via SurfaceBSpline control points,
see a live confinement-time proxy, and launch a real DESC vacuum solve for
the actual rotational transform (and, optionally, the neoclassical
H-factor).

Single-process, single-user, run locally: `python app.py`, then open
http://127.0.0.1:8050. All model state lives in the module-level `model`
below -- fine for one student running their own instance, not for a shared
multi-user server (see the plan doc for why that tradeoff was chosen).
"""

import time

import dash
import numpy as np
from dash import ALL, Input, Output, State, ctx, dcc, html
from dash.exceptions import PreventUpdate

import confinement
import desc_solve
import equilibria_io
import mesh_view
import stl_export
from spline_model import (
    DEFAULT_SPLINE_KWARGS,
    HANDLE_KIND_AXIS,
    HANDLE_KIND_CS_ZETA,
    SplineModel,
)

DEFAULT_PARAMS = {
    "B_on_axis": 1.0,
    "P_ext": 10e6,
    "beta": confinement.BETA,
    # Deliberately no guessed default here (was 0.4) -- rotational transform
    # varies enormously between configs, so an arbitrary number is actively
    # misleading rather than a neutral placeholder (unlike h=1.0, a
    # defensible "assume no ripple bonus/penalty" assumption). iota_23
    # stays None -- and tau_E/T along with it -- until a real DESC solve
    # provides it; see render_confinement_readout.
    "iota_23": None,
    "h": 1.0,
    "iota_source": "unknown",
    "h_source": "estimated",
}

# Boolean spline_kwargs, rendered as one dcc.Checklist in the config section
# (see confinement_controls-style helpers below) -- (id, label) pairs.
_CONFIG_FLAGS = [
    ("cs_equispaced", "cs_equispaced"),
    ("rays_equispaced", "rays_equispaced"),
    ("cs_global_angle_free", "cs_global_angle_free"),
    ("axis_angles_fixed", "axis_angles_fixed"),
    ("nurbs", "nurbs"),
    ("use_bishop_frame", "use_bishop_frame"),
]
# Integer spline_kwargs, rendered as dcc.Input(type="number") -- (key, min).
_CONFIG_INTS = [
    ("nfp", 1),
    ("axis_points", 2),
    ("points_per_cs", 3),
    ("n_cs", 2),
    ("M", 0),
    ("N", 0),
    ("p_u", 1),
    ("p_v", 1),
]

equilibria_io.ensure_starter_equilibrium()
model = SplineModel(DEFAULT_SPLINE_KWARGS)

# The last DESC solve's |B| boundary point cloud (~20k points), kept
# server-side only -- same reasoning as `model` above. This was originally
# a dcc.Store, which turned out to be a real bug, not just an inefficiency:
# Dash sends every declared State value with *every* request that
# references it, whether or not the callback ends up using it. With ~20k
# points in the store that's roughly 1.4MB of JSON uploaded on every single
# click (on_point_click read it as State), which was most of why point
# selection felt slow. The "bfield-valid" Store below replaces it for
# cache-invalidation callbacks -- a lightweight boolean flag instead of the
# data itself.
bfield_cache: dict | None = None

app = dash.Dash(__name__)
app.title = "Stellarator shape designer"


# ---------------------------------------------------------------------------
# Rendering helpers (build Dash children from current model/params state)
# ---------------------------------------------------------------------------

def _nice_marks(lo, hi, max_marks=10):
    """Up to `max_marks` evenly spaced tick labels, rounded to 2 decimal
    places. Dash's default (no marks given, but a fine step) auto-generates
    one mark per step, which is what produced the wall of overlapping,
    full-float-precision tick labels.
    """
    if hi <= lo:
        return {round(lo, 2): f"{lo:.2f}"}
    n = min(max_marks, 6)
    return {round(v, 2): f"{v:.2f}" for v in np.linspace(lo, hi, n)}


def _dof_slider(handle_id, name):
    lo, hi = model.dof_bounds(handle_id, name)
    value = model.dof_value(handle_id, name)
    # The global distance-scale slider (below) can push a value outside its
    # DOF's own "design" bounds (e.g. r's static [0, 1]) -- widen the
    # displayed range to fit rather than let the slider clip/misrender.
    lo, hi = min(lo, value), max(hi, value)
    return dcc.Slider(
        id={"type": "dof-slider", "handle": handle_id, "dof": name},
        min=lo,
        max=hi,
        value=value,
        step=(hi - lo) / 200 if hi > lo else 0.01,
        marks=_nice_marks(lo, hi),
        tooltip={"placement": "right"},
        # 'mouseup' (Dash's default): fire the callback once, on release.
        # Tried 'drag' (fires on every mousemove tick) for real-time
        # point/net movement -- even with each tick made as cheap as
        # possible (a Patch touching only the point/net traces, surface
        # mesh hidden during the drag), it still meant one HTTP round trip
        # per tick against Flask's single-threaded dev server. Ticks fire
        # faster than any single round trip completes, so they queue up and
        # the backlog grows for the whole drag -- worse than mouseup's one
        # round trip per completed interaction. Reverted; genuine real-time
        # feedback would need the position math ported to client-side JS to
        # avoid the round trip entirely, not just cheaper Python per tick.
        updatemode="mouseup",
    )


def render_dof_sliders(handle_id):
    if handle_id is None or handle_id not in model.handles:
        return [html.P("Click a control point to edit it.", style={"color": "#888"})]
    handle = model.handles[handle_id]
    children = [html.H4(f"Selected: {handle_id}")]
    for name in handle.dof_names:
        children.append(html.Label(name))
        children.append(_dof_slider(handle_id, name))
    return children


def render_axis_sliders():
    # Axis control points sit *inside* the plasma tube by construction (the
    # magnetic axis is enclosed by the boundary surface) -- from any outside
    # camera angle the surface mesh always intercepts a click ray before it
    # reaches an axis point, so unlike cross-section points they can't
    # reliably be click-selected in the 3D view. Always-visible sliders
    # (same pattern as cs_zeta below) sidestep that instead of fighting it.
    children = [html.H4("Axis points")]
    axis_handles = sorted(
        (hid for hid, h in model.handles.items() if h.kind == HANDLE_KIND_AXIS),
        key=lambda hid: int(hid.split(":")[1]),
    )
    for hid in axis_handles:
        for name in model.handles[hid].dof_names:
            children.append(html.Label(f"{hid} / {name}"))
            children.append(_dof_slider(hid, name))
    return children


def render_cszeta_sliders():
    children = [html.H4("Cross-section positions (cs_zeta)")]
    cszeta_handles = sorted(
        (hid for hid, h in model.handles.items() if h.kind == HANDLE_KIND_CS_ZETA),
        key=lambda hid: int(hid.split(":")[1]),
    )
    if not cszeta_handles:
        # cs_equispaced=True fixes every cs_zeta dof, so there's nothing to
        # show here -- say so rather than leaving a header over a blank gap.
        children.append(html.P("Cross-sections are equispaced (fixed).", style={"color": "#888"}))
        return children
    for hid in cszeta_handles:
        name = model.handles[hid].dof_names[0]
        children.append(html.Label(hid))
        children.append(_dof_slider(hid, name))
    return children


def render_confinement_readout(params):
    try:
        rz = model.surface.to_RZFourier()
        R0 = rz.major_radius()
        a = rz.minor_radius()
        vol = abs(rz.volume())
    except Exception as e:
        return [html.P(f"Shape not evaluable right now ({e}).", style={"color": "#a33"})]

    geometry_line = html.P(f"R0 = {R0:.3f} m, a = {a:.3f} m, V = {vol:.3f} m^3 (live geometry)")

    if params["iota_23"] is None:
        # No guessed iota (see DEFAULT_PARAMS's comment) -- tau_E/T/H all
        # depend on the real rotational transform, so there's nothing
        # meaningful to show for them until a DESC solve provides it.
        return [
            geometry_line,
            html.P(
                "iota(2/3), H-factor, T, and tau_E: not shown -- launch a "
                "DESC solve to get the actual rotational transform.",
                style={"color": "#888"},
            ),
        ]

    try:
        result = confinement.solve(
            R0=R0,
            a=a,
            B_on_axis=params["B_on_axis"],
            vol=vol,
            iota_23=params["iota_23"],
            h=params["h"],
            P_ext=params["P_ext"],
            beta=params["beta"],
        )
    except ValueError as e:
        # Expected/meaningful, not a bug -- confinement.temp_from_params
        # raises this specifically when there's no power-balance solution
        # (not enough P_ext to overcome radiation losses at this beta), and
        # its message already says so directly.
        return [geometry_line, html.P(f"{e}.", style={"color": "#a33"})]
    except Exception as e:
        return [geometry_line, html.P(f"Confinement proxy not evaluable right now ({e}).", style={"color": "#a33"})]

    h_tag = {
        "estimated": "estimated (no DESC solve yet)",
        "desc-neutral": "neutral -- DESC solved but ripple was off",
        "desc-ripple": "from DESC effective ripple",
        "desc-nonconverged": "neutral -- DESC solve didn't converge well, ripple not trusted",
    }[params["h_source"]]

    tp = confinement.triple_product(result)
    meets_lawson = tp >= confinement.LAWSON_TRIPLE_PRODUCT
    lawson_color = "#1a7a1a" if meets_lawson else "#a33"
    lawson_verdict = "meets" if meets_lawson else "below"

    return [
        geometry_line,
        html.P(f"iota(2/3) = {params['iota_23']:.4f}  (from DESC)"),
        html.P(f"H-factor = {params['h']:.3f}  ({h_tag})"),
        html.P(f"Solved T = {result['T_keV']:.2f} keV"),
        html.H3(f"tau_E = {result['tau_E_s'] * 1000:.2f} ms"),
        html.P(
            f"n x T x tau_E = {tp:.2e} m^-3 keV s "
            f"({lawson_verdict} the Lawson criterion, ~{confinement.LAWSON_TRIPLE_PRODUCT:.0e})",
            style={"color": lawson_color, "fontWeight": "bold"},
        ),
    ]


def confinement_controls(params):
    return [
        html.Label("B_on_axis [T]"),
        dcc.Slider(id="B-on-axis-slider", min=0.5, max=5.0, step=0.1, value=params["B_on_axis"], marks=_nice_marks(0.5, 5.0), tooltip={"placement": "right"}),
        html.Label("P_ext [MW]"),
        dcc.Slider(id="P-ext-slider", min=5, max=50, step=1, value=params["P_ext"] / 1e6, marks=_nice_marks(5, 50), tooltip={"placement": "right"}),
        html.Label("beta"),
        dcc.Slider(id="beta-slider", min=0.01, max=0.1, step=0.01, value=params["beta"], marks=_nice_marks(0.01, 0.1), tooltip={"placement": "right"}),
    ]


def spline_config_controls(spline_kwargs):
    """The full SurfaceBSpline constructor signature, editable -- everything
    that used to be fixed in BASE_SPLINE_KWARGS (nfp included, previously
    the one exception) now lives here. "Apply configuration" rebuilds the
    model from scratch with whatever's currently in these fields, same as
    nfp changes used to.
    """
    children = []
    for key, min_value in _CONFIG_INTS:
        children.append(html.Label(key))
        children.append(
            dcc.Input(
                id=f"cfg-{key}",
                type="number",
                value=spline_kwargs[key],
                min=min_value,
                step=1,
                style={"width": "100%"},
            )
        )
    children.append(html.Label("cs_basis"))
    children.append(
        # Only "polar" is actually implemented -- SurfaceBSpline raises
        # NotImplementedError for "cartesian" (checked directly against the
        # class source), so that's not offered as a real option here.
        dcc.Dropdown(
            id="cfg-cs_basis",
            options=[{"label": "polar", "value": "polar"}],
            value=spline_kwargs["cs_basis"],
            clearable=False,
        )
    )
    children.append(html.Label("flags"))
    children.append(
        dcc.Checklist(
            id="cfg-flags",
            options=[{"label": f" {label}", "value": key} for key, label in _CONFIG_FLAGS],
            value=[key for key, _ in _CONFIG_FLAGS if spline_kwargs[key]],
        )
    )
    children.append(html.Button("Apply configuration", id="apply-config-btn"))
    children.append(html.Div(id="config-status", children=""))
    return children


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

app.layout = html.Div(
    [
        dcc.Store(id="selected-handle", data=None),
        dcc.Store(id="confinement-params", data=DEFAULT_PARAMS),
        dcc.Store(id="confinement-stale", data=False),
        # Lightweight flag mirroring the server-side `bfield_cache` global
        # (see its module-level comment for why the ~20k-point |B| data
        # itself isn't a Store) -- True once a DESC solve has colored the
        # surface for the *current* shape, cleared on any geometry change.
        dcc.Store(id="bfield-valid", data=False),
        # The scale slider is a ratio control, not an absolute one: each
        # change multiplies every current distance DOF by
        # new_value/last_value (see on_scale_change), so it composes
        # correctly with individual point edits made in between and
        # "undoes" cleanly if you drag it back. Reset to 1.0 whenever the
        # model itself is rebuilt (new config, load) -- see those
        # callbacks.
        dcc.Store(id="last-scale-value", data=1.0),
        dcc.Interval(id="desc-poll-interval", interval=1000, disabled=True),
        html.Div(
            [
                html.H2("Stellarator shape designer"),
                html.Div(id="current-nfp-label", children=f"Current nfp: {model.nfp}"),
            ]
        ),
        html.Div(
            [
                html.Div(
                    dcc.Graph(
                        id="surface-graph",
                        figure=mesh_view.figure(model, None),
                        style={"height": "80vh"},
                    ),
                    # flex: 1 with the panel now fixed-width + resizable
                    # (see its style below) -- the graph grows/shrinks to
                    # fill whatever width the panel doesn't take.
                    style={"flex": "1", "minWidth": "0"},
                ),
                html.Div(
                    [
                        html.H3("Spline representation"),
                        html.Div(
                            id="spline-config-panel",
                            children=spline_config_controls(model.spline_kwargs),
                        ),
                        html.Hr(),
                        html.H3("Global scale"),
                        html.Label("Scale all distance DOFs (not angles)"),
                        dcc.Slider(
                            id="scale-slider",
                            min=0.2,
                            max=3.0,
                            step=0.01,
                            value=1.0,
                            marks=_nice_marks(0.2, 3.0),
                            tooltip={"placement": "right"},
                            updatemode="mouseup",
                        ),
                        html.Hr(),
                        html.Div(id="axis-slider-panel", children=render_axis_sliders()),
                        html.Hr(),
                        html.Div(id="dof-slider-panel", children=render_dof_sliders(None)),
                        html.Hr(),
                        html.Div(id="cszeta-slider-panel", children=render_cszeta_sliders()),
                        html.Hr(),
                        html.H3("Confinement proxy"),
                        *confinement_controls(DEFAULT_PARAMS),
                        html.Button(
                            "",
                            id="recalc-needed-label",
                            disabled=True,
                            style={"display": "none"},
                        ),
                        html.Button("Compute confinement time", id="compute-confinement-btn"),
                        dcc.Checklist(
                            id="ripple-checkbox",
                            options=[{"label": " Compute effective ripple (slow)", "value": "ripple"}],
                            value=[],
                        ),
                        html.Button("Launch DESC solve", id="launch-desc-btn"),
                        html.Div(id="desc-status", children=""),
                        html.Div(
                            id="confinement-readout-wrapper",
                            children=html.Div(
                                id="live-confinement-readout",
                                children=render_confinement_readout(DEFAULT_PARAMS),
                            ),
                        ),
                        html.Hr(),
                        html.H3("Equilibria"),
                        dcc.Dropdown(id="load-dropdown", options=[
                            {"label": e["label"], "value": e["slug"]} for e in equilibria_io.list_saved()
                        ]),
                        html.Button("Load", id="load-btn"),
                        dcc.Input(id="save-name-input", type="text", placeholder="name to save as"),
                        html.Button("Save current", id="save-btn"),
                        html.Div(id="equilibria-status", children=""),
                        html.Hr(),
                        html.Button("Export STL", id="export-stl-btn"),
                        html.Div(id="export-status", children=""),
                    ],
                    style={
                        "flex": "0 0 400px",
                        "padding": "0 1em",
                        "overflow": "auto",
                        "maxHeight": "90vh",
                        # Native CSS resize handle (bottom-right corner) --
                        # no custom JS drag logic needed. Requires
                        # overflow != visible, which it already has above.
                        "resize": "horizontal",
                        "minWidth": "250px",
                    },
                ),
            ],
            style={"display": "flex", "flexDirection": "row"},
        ),
    ],
    style={"fontFamily": "sans-serif", "padding": "1em"},
)


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

@app.callback(
    Output("surface-graph", "figure", allow_duplicate=True),
    Output("confinement-stale", "data", allow_duplicate=True),
    Output("bfield-valid", "data", allow_duplicate=True),
    Input({"type": "dof-slider", "handle": ALL, "dof": ALL}, "value"),
    State("selected-handle", "data"),
    prevent_initial_call=True,
)
def on_dof_slider_change(_values, selected_handle):
    # Deliberately doesn't touch the confinement readout -- that needs
    # to_RZFourier() (~50-60ms, the FFT-based spectral fit itself, not the
    # spectral-conditioning step on top of it -- checked directly, disabling
    # conditioning only saved ~9ms) on top of the mesh update, so bundling
    # it here would tax every single shape edit for a number the student
    # isn't necessarily looking at yet. It's now behind its own button
    # (on_compute_confinement below), same pattern as the DESC solve.
    #
    # One rebuild per completed drag (updatemode="mouseup" -- see
    # _dof_slider's comment for why real-time-per-tick was reverted).
    global bfield_cache
    triggered = ctx.triggered_id
    if triggered is None:
        raise PreventUpdate
    new_value = ctx.triggered[0]["value"]
    model.set_dof(triggered["handle"], triggered["dof"], new_value)
    # bfield_cache cleared: the shape just changed, so any |B| coloring
    # from a previous DESC solve no longer corresponds to this geometry.
    bfield_cache = None
    return mesh_view.figure(model, selected_handle), True, False


@app.callback(
    Output("surface-graph", "figure", allow_duplicate=True),
    Output("axis-slider-panel", "children", allow_duplicate=True),
    Output("dof-slider-panel", "children", allow_duplicate=True),
    Output("last-scale-value", "data"),
    Output("confinement-stale", "data", allow_duplicate=True),
    Output("bfield-valid", "data", allow_duplicate=True),
    Input("scale-slider", "value"),
    State("last-scale-value", "data"),
    State("selected-handle", "data"),
    prevent_initial_call=True,
)
def on_scale_change(new_value, last_value, selected_handle):
    global bfield_cache
    if new_value is None or last_value is None or last_value == 0:
        raise PreventUpdate
    ratio = new_value / last_value
    for hid, name in model.distance_dof_handles():
        model.set_dof(hid, name, model.dof_value(hid, name) * ratio)
    bfield_cache = None
    return (
        mesh_view.figure(model, selected_handle),
        render_axis_sliders(),
        render_dof_sliders(selected_handle),
        new_value,
        True,
        False,
    )


@app.callback(
    Output("selected-handle", "data"),
    Output("dof-slider-panel", "children"),
    Output("surface-graph", "figure", allow_duplicate=True),
    Input("surface-graph", "clickData"),
    prevent_initial_call=True,
)
def on_point_click(click_data):
    if not click_data or "points" not in click_data:
        raise PreventUpdate
    point = click_data["points"][0]
    handle_id = point.get("customdata")
    if handle_id is None:
        raise PreventUpdate
    # Selecting a point doesn't change the geometry, so any valid |B|
    # coloring from a DESC solve is still accurate -- carry it through
    # (read straight from the server-side global, not a State arg -- see
    # its module-level comment for why that used to make every click slow).
    return handle_id, render_dof_sliders(handle_id), mesh_view.figure(model, handle_id, bfield=bfield_cache)


@app.callback(
    Output("confinement-params", "data", allow_duplicate=True),
    Output("confinement-stale", "data", allow_duplicate=True),
    Input("B-on-axis-slider", "value"),
    Input("P-ext-slider", "value"),
    Input("beta-slider", "value"),
    State("confinement-params", "data"),
    prevent_initial_call=True,
)
def on_confinement_slider_change(b_on_axis, p_ext_mw, beta, params):
    # Just persists the operating-point values for the next "Compute
    # confinement time" click -- doesn't render the readout itself, see
    # on_dof_slider_change's comment for why that's gated behind a button.
    params = dict(params)
    params["B_on_axis"] = b_on_axis
    params["P_ext"] = p_ext_mw * 1e6
    params["beta"] = beta
    return params, True


@app.callback(
    Output("live-confinement-readout", "children", allow_duplicate=True),
    Output("confinement-stale", "data", allow_duplicate=True),
    Input("compute-confinement-btn", "n_clicks"),
    State("confinement-params", "data"),
    prevent_initial_call=True,
)
def on_compute_confinement(n_clicks, params):
    if not n_clicks:
        raise PreventUpdate
    return render_confinement_readout(params), False


@app.callback(
    Output("confinement-readout-wrapper", "style"),
    Output("recalc-needed-label", "children"),
    Output("recalc-needed-label", "style"),
    Input("confinement-stale", "data"),
    prevent_initial_call=True,
)
def on_stale_change(stale):
    if stale:
        return {"color": "#999"}, "Recalculation necessary", {"display": "inline-block"}
    return {"color": "inherit"}, "", {"display": "none"}


@app.callback(
    Output("surface-graph", "figure", allow_duplicate=True),
    Output("selected-handle", "data", allow_duplicate=True),
    Output("axis-slider-panel", "children", allow_duplicate=True),
    Output("dof-slider-panel", "children", allow_duplicate=True),
    Output("cszeta-slider-panel", "children"),
    Output("confinement-params", "data", allow_duplicate=True),
    Output("confinement-stale", "data", allow_duplicate=True),
    Output("bfield-valid", "data", allow_duplicate=True),
    Output("live-confinement-readout", "children", allow_duplicate=True),
    Output("current-nfp-label", "children", allow_duplicate=True),
    Output("config-status", "children"),
    Output("scale-slider", "value", allow_duplicate=True),
    Output("last-scale-value", "data", allow_duplicate=True),
    Input("apply-config-btn", "n_clicks"),
    [State(f"cfg-{key}", "value") for key, _ in _CONFIG_INTS],
    State("cfg-cs_basis", "value"),
    State("cfg-flags", "value"),
    State("confinement-params", "data"),
    prevent_initial_call=True,
)
def on_apply_config(n_clicks, *args):
    global bfield_cache
    if not n_clicks:
        raise PreventUpdate
    int_values = args[: len(_CONFIG_INTS)]
    cs_basis, flags, params = args[len(_CONFIG_INTS):]

    missing = [key for (key, _), v in zip(_CONFIG_INTS, int_values) if v is None]
    if missing:
        return (dash.no_update,) * 10 + (f"Missing value(s) for {', '.join(missing)}.", dash.no_update, dash.no_update)

    flags = set(flags or [])
    new_kwargs = {key: int(v) for (key, _), v in zip(_CONFIG_INTS, int_values)}
    new_kwargs["cs_basis"] = cs_basis
    for key, _ in _CONFIG_FLAGS:
        new_kwargs[key] = key in flags

    try:
        model.rebuild(new_kwargs)
    except Exception as e:
        # model is left in its previous, still-valid state -- rebuild()
        # only mutates self after SurfaceBSpline(**kwargs) has already
        # succeeded, see its docstring. So it's safe to just report the
        # error and leave everything else untouched.
        return (dash.no_update,) * 10 + (f"Invalid configuration: {e}", dash.no_update, dash.no_update)

    bfield_cache = None
    params = dict(params)
    params["iota_23"] = DEFAULT_PARAMS["iota_23"]
    params["h"] = DEFAULT_PARAMS["h"]
    params["iota_source"] = "unknown"
    params["h_source"] = "estimated"
    return (
        mesh_view.figure(model, None),
        None,
        render_axis_sliders(),
        render_dof_sliders(None),
        render_cszeta_sliders(),
        params,
        False,
        False,
        render_confinement_readout(params),
        f"Current nfp: {model.nfp}",
        "Configuration applied.",
        # A fresh config means a fresh set of distances -- the scale
        # slider's notion of "1.0" should mean "this new shape," not
        # whatever ratio was last applied to the old one.
        1.0,
        1.0,
    )


@app.callback(
    Output("launch-desc-btn", "disabled"),
    Output("desc-status", "children"),
    Output("desc-poll-interval", "disabled", allow_duplicate=True),
    Input("launch-desc-btn", "n_clicks"),
    State("ripple-checkbox", "value"),
    prevent_initial_call=True,
)
def on_launch_desc(n_clicks, ripple_value):
    if not n_clicks:
        raise PreventUpdate
    compute_ripple = "ripple" in (ripple_value or [])
    started = desc_solve.start_solve(model.spline_kwargs, model.to_free_vector(), compute_ripple)
    if not started:
        return True, "A DESC solve is already running.", False
    msg = "Running DESC vacuum solve" + (" + effective ripple" if compute_ripple else "") + "... uses a multi-step continuation solve for a properly converged equilibrium, so this takes ~30-60s (longer on the very first solve, JIT compilation)."
    return True, msg, False


@app.callback(
    Output("desc-status", "children", allow_duplicate=True),
    Output("desc-poll-interval", "disabled", allow_duplicate=True),
    Output("launch-desc-btn", "disabled", allow_duplicate=True),
    Output("confinement-params", "data", allow_duplicate=True),
    Output("confinement-stale", "data", allow_duplicate=True),
    Output("live-confinement-readout", "children", allow_duplicate=True),
    Output("bfield-valid", "data", allow_duplicate=True),
    Output("surface-graph", "figure", allow_duplicate=True),
    Input("desc-poll-interval", "n_intervals"),
    State("confinement-params", "data"),
    State("selected-handle", "data"),
    prevent_initial_call=True,
)
def on_desc_poll(_n_intervals, params, selected_handle):
    global bfield_cache
    state = desc_solve.get_state()
    no_fig = dash.no_update
    if state.running:
        elapsed = time.time() - state.started_at
        return f"Running... ({elapsed:.0f}s elapsed)", False, True, dash.no_update, dash.no_update, dash.no_update, dash.no_update, no_fig

    if state.error:
        return f"DESC solve failed: {state.error}", True, False, dash.no_update, dash.no_update, dash.no_update, dash.no_update, no_fig

    if state.result is None:
        # interval fired once before start_solve flipped running=True
        raise PreventUpdate

    result = state.result
    params = dict(params)
    params["iota_23"] = result.iota_23
    params["iota_source"] = "desc"
    params["h"] = result.h
    if not result.converged:
        # h is already forced to 1.0 by desc_solve.py in this case -- the
        # ripple integral isn't trustworthy computed from an equilibrium
        # that isn't really at force balance (checked directly: non-
        # monotonic swings in the computed ripple across small further
        # shape changes). iota_23 is still shown -- unlike ripple, it's
        # a first-order equilibrium quantity, degrades more gracefully.
        params["h_source"] = "desc-nonconverged"
    elif result.ripple_computed:
        params["h_source"] = "desc-ripple"
    else:
        params["h_source"] = "desc-neutral"

    bfield = {"points": result.bfield_points, "values": result.bfield_values}
    # Solved for the shape as it was when the solve launched -- if the
    # student has since edited the geometry, this |B| pattern is stale for
    # the *current* shape, so don't color with it (the fresh solve is
    # otherwise fine to report; only the coloring depends on matching
    # geometry).
    # spline_kwargs compared first: two different configs can happen to
    # produce same-length free vectors, and a shape change via "Apply
    # configuration" (not just a dof edit) should invalidate the |B|
    # coloring just as much as an edited DOF does.
    is_current_shape = (
        model.spline_kwargs == state.spline_kwargs
        and np.allclose(model.to_free_vector(), state.dof_vector)
    )
    bfield_cache = bfield if is_current_shape else None
    fig = mesh_view.figure(model, selected_handle, bfield=bfield_cache)

    elapsed = state.finished_at - state.started_at
    status = f"DESC solve done in {elapsed:.1f}s. R0={result.R0:.3f} a={result.a:.3f} (DESC, for reference)."
    if not result.converged:
        status += (
            f" WARNING: force-balance residual is high ({result.convergence_residual:.2e}, "
            f"want < {desc_solve.CONVERGENCE_RESIDUAL_THRESHOLD:.0e}) -- this shape may be "
            "too aggressive for a good solve. H-factor set to neutral (1.0), not computed."
        )
    return (
        status,
        True,
        False,
        params,
        False,
        render_confinement_readout(params),
        is_current_shape,
        fig,
    )


@app.callback(
    Output("equilibria-status", "children", allow_duplicate=True),
    Output("load-dropdown", "options"),
    Input("save-btn", "n_clicks"),
    State("save-name-input", "value"),
    prevent_initial_call=True,
)
def on_save(n_clicks, name):
    if not n_clicks:
        raise PreventUpdate
    if not name or not name.strip():
        return "Enter a name before saving.", dash.no_update
    equilibria_io.save(model, name)
    options = [{"label": e["label"], "value": e["slug"]} for e in equilibria_io.list_saved()]
    return f"Saved as {name!r}.", options


@app.callback(
    Output("surface-graph", "figure", allow_duplicate=True),
    Output("selected-handle", "data", allow_duplicate=True),
    Output("spline-config-panel", "children", allow_duplicate=True),
    Output("axis-slider-panel", "children", allow_duplicate=True),
    Output("dof-slider-panel", "children", allow_duplicate=True),
    Output("cszeta-slider-panel", "children", allow_duplicate=True),
    Output("confinement-params", "data", allow_duplicate=True),
    Output("confinement-stale", "data", allow_duplicate=True),
    Output("bfield-valid", "data", allow_duplicate=True),
    Output("live-confinement-readout", "children", allow_duplicate=True),
    Output("current-nfp-label", "children", allow_duplicate=True),
    Output("equilibria-status", "children", allow_duplicate=True),
    Output("scale-slider", "value", allow_duplicate=True),
    Output("last-scale-value", "data", allow_duplicate=True),
    Input("load-btn", "n_clicks"),
    State("load-dropdown", "value"),
    State("confinement-params", "data"),
    prevent_initial_call=True,
)
def on_load(n_clicks, slug, params):
    global bfield_cache
    if not n_clicks or not slug:
        raise PreventUpdate
    equilibria_io.load(model, slug)
    bfield_cache = None
    params = dict(params)
    params["iota_23"] = DEFAULT_PARAMS["iota_23"]
    params["h"] = DEFAULT_PARAMS["h"]
    params["iota_source"] = "unknown"
    params["h_source"] = "estimated"
    return (
        mesh_view.figure(model, None),
        None,
        # A loaded equilibrium can carry a totally different spline_kwargs
        # (e.g. the QA example's axis_points/n_cs/etc.) -- the config form
        # has to reflect that, or a stray "Apply configuration" click right
        # after loading would silently revert to whatever the form still
        # said.
        spline_config_controls(model.spline_kwargs),
        render_axis_sliders(),
        render_dof_sliders(None),
        render_cszeta_sliders(),
        params,
        False,
        False,
        render_confinement_readout(params),
        f"Current nfp: {model.nfp}",
        f"Loaded {slug!r}.",
        # Loaded distances are a fresh baseline -- same reasoning as
        # on_apply_config.
        1.0,
        1.0,
    )


@app.callback(
    Output("export-status", "children"),
    Input("export-stl-btn", "n_clicks"),
    prevent_initial_call=True,
)
def on_export_stl(n_clicks):
    if not n_clicks:
        raise PreventUpdate
    from pathlib import Path

    exports_dir = Path(__file__).parent / "exports"
    exports_dir.mkdir(exist_ok=True)
    path = exports_dir / f"shape_{int(time.time())}.stl"
    # Direct from the surface's own gamma_lin() evaluation, not a mesh
    # reconstruction -- see stl_export.py's module docstring. Also
    # sidesteps the gammadash1/2_impl issue that blocks calling
    # SurfaceBSpline.to_vtk() directly (STL normals are computed
    # numerically per-triangle, not from the surface's own analytic
    # derivatives). STL rather than STEP: STEP is a proper CAD
    # boundary-representation format and every real writer for it needs a
    # full CAD kernel (OpenCASCADE, ~60MB+ as a Python dependency) -- STL is
    # what slicers actually consume directly for printing anyway, and needs
    # no new dependency at all.
    stl_export.write_stl(model.surface, str(path))
    return f"Equilibrium stl saved to {path.resolve()}"


if __name__ == "__main__":
    # dev_tools_hot_reload=False: the hot-reloader force-refreshes the whole
    # browser page whenever a source file changes, which resets all
    # client-side state (camera angle included -- uirevision only persists
    # within one page session, it can't survive an actual page reload).
    # Keeps everything else debug=True gives you (error overlay, etc.).
    app.run(debug=True, dev_tools_hot_reload=False)
