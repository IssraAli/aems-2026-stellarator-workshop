"""Runs a real DESC vacuum fixed-boundary equilibrium solve in a background
thread, so the Dash UI stays responsive while it's running.

Takes a snapshot (nfp + free-DOF vector) rather than the live SplineModel's
mutable SurfaceBSpline -- the solve can take anywhere from several seconds
to a couple of minutes, and the student may keep dragging sliders on the
live model in the meantime. Rebuilding an independent surface from the
snapshot avoids a torn read of the live model's numpy state.
"""

import threading
import time
from dataclasses import dataclass, replace

import numpy as np
from desc.equilibrium import EquilibriaFamily, Equilibrium
from desc.grid import LinearGrid
from desc.input_reader import InputReader
from desc.objectives import ForceBalance, ObjectiveFunction
from simsopt.geo.surfacespline import SurfaceBSpline

import confinement
import vmec_export

# Above this, the solved equilibrium's force-balance residual is bad enough
# that the ripple/H-factor (and iota, in principle, though that one's kept
# regardless -- see _solve()'s comment) shouldn't be trusted. Calibrated
# directly against real solves, not picked blind: the bundled QA
# equilibrium (known well-converged, matches VMEC) gives 1.08e-4; a
# deliberately pushed-past-reasonable single-DOF deformation of the default
# shape gives 4.56e-3 at a mild deformation and 2.16e-2 at an extreme one
# where the computed effective ripple was visibly non-monotonic with
# further deformation (checked directly -- H went 4.59 -> 6.61 -> 0.75
# across three consecutive, monotonically-more-deformed shapes, which
# doesn't reflect real physics; it reflects computing ripple from
# equilibria that are, by this point, not real equilibria). 1e-2 sits
# between the "mild" and "extreme" calibration points.
CONVERGENCE_RESIDUAL_THRESHOLD = 1e-2


def _convergence_residual(eq) -> float:
    """Max abs scaled force-balance residual, DESC's own convergence metric
    (same objective .solve() itself optimizes) -- not something conjured
    from output magnitudes, so it stays meaningful across very different
    device scales/normalizations.
    """
    obj = ObjectiveFunction(ForceBalance(eq=eq))
    obj.build(verbose=0)
    err = obj.compute_scaled_error(obj.x(eq))
    return float(np.max(np.abs(err)))


@dataclass
class DescResult:
    R0: float
    a: float
    vol: float
    iota_23: float
    h: float
    ripple_computed: bool
    converged: bool
    convergence_residual: float
    # Deliberately no scalar B_on_axis here: DESC's <|B|>_axis scales with
    # our arbitrary PHIEDGE=1.0 placeholder (vmec_export.py), not with the
    # student's B_on_axis slider -- surfacing it would silently override
    # their engineering choice with a meaningless number. iota is safe to
    # take from DESC because it's scale-invariant (a ratio of poloidal to
    # toroidal flux derivatives), independent of PHIEDGE. The |B| *pattern*
    # below (bfield_points/bfield_values) is fine to show for the same
    # reason iota is -- it's the relative variation over the surface that's
    # informative, not its absolute scale.
    bfield_points: list  # [[x, y, z], ...], DESC's own boundary grid
    bfield_values: list  # |B| at each point, same order


@dataclass
class DescJobState:
    running: bool = False
    result: DescResult | None = None
    error: str | None = None
    started_at: float | None = None
    finished_at: float | None = None
    # The shape this solve was launched for -- app.py compares both of
    # these against the live model's *current* config/free vector when the
    # solve finishes, so it doesn't paint |B| coloring computed for one
    # shape onto a since-edited (different, possibly even different-length)
    # one. spline_kwargs matters here too, not just dof_vector: two
    # different configs can happen to produce same-length free vectors, and
    # np.allclose alone wouldn't catch that they're different surfaces.
    dof_vector: np.ndarray | None = None
    spline_kwargs: dict | None = None


_state = DescJobState()
_lock = threading.Lock()


def get_state() -> DescJobState:
    with _lock:
        return replace(_state)


def start_solve(spline_kwargs: dict, dof_vector: np.ndarray, compute_ripple: bool) -> bool:
    """Launches a solve in the background. Returns False (no-op) if one is
    already running."""
    dof_vector = np.array(dof_vector)
    spline_kwargs = dict(spline_kwargs)
    with _lock:
        if _state.running:
            return False
        _state.running = True
        _state.result = None
        _state.error = None
        _state.started_at = time.time()
        _state.finished_at = None
        _state.dof_vector = dof_vector
        _state.spline_kwargs = spline_kwargs

    thread = threading.Thread(
        target=_run_solve, args=(spline_kwargs, dof_vector, compute_ripple), daemon=True
    )
    thread.start()
    return True


def _run_solve(spline_kwargs: dict, dof_vector: np.ndarray, compute_ripple: bool):
    try:
        surf = SurfaceBSpline(**spline_kwargs)
        surf.x = dof_vector
        result = _solve(surf, compute_ripple)
        with _lock:
            _state.result = result
    except Exception as e:
        with _lock:
            _state.error = repr(e)
    finally:
        with _lock:
            _state.running = False
            _state.finished_at = time.time()


_EQUILIBRIUM_KEYS = {
    "Psi", "NFP", "L", "M", "N", "L_grid", "M_grid", "N_grid",
    "pressure", "iota", "current", "surface", "axis", "sym",
    "spectral_indexing",
}
_SOLVE_KEYS = {"objective", "optimizer", "ftol", "xtol", "gtol", "maxiter"}


def _solve(surf, compute_ripple: bool) -> DescResult:
    path = vmec_export.write_vmec_input_tempfile(surf)
    inputs = InputReader().parse_inputs(path)[-1]

    # InputReader's dict also carries continuation-driver keys (bdry_ratio,
    # pert_order, output_path, ...) that neither Equilibrium() nor .solve()
    # accept -- split into just what each one takes.
    eq_kwargs = {k: v for k, v in inputs.items() if k in _EQUILIBRIUM_KEYS and v is not None}
    solve_kwargs = {k: v for k, v in inputs.items() if k in _SOLVE_KEYS and v is not None}

    eq = Equilibrium(**eq_kwargs)
    # Not eq.solve() directly: a single one-shot solve at the full target
    # boundary starts from a naively-scaled initial guess that, for
    # anything beyond a mild shape, produces non-nested flux surfaces
    # (checked directly -- DESC warns "Surfaces still not nested... may
    # need to manually adjust the initial guess"). The optimizer then
    # reports "success" (small step size, xtol satisfied) while still
    # nowhere near actual force balance -- checked: normalized max force
    # error 9.4 (should be ~1e-3 to 1e-6). solve_continuation_automatic
    # instead starts from an axisymmetric solve and ramps up the boundary
    # shaping in steps, each step's converged solution seeding the next --
    # DESC's own recommended approach for solving a target boundary from
    # scratch. Confirmed directly on this app's QA equilibrium: normalized
    # max force error 9.4 -> 3.0e-4 (mean 2.3e-2 -> 1.7e-5). Costs real
    # time (~45s observed there, several sub-solves instead of one), which
    # is the honest price of actually converging, not a resolution problem.
    eqfam = EquilibriaFamily.solve_continuation_automatic(
        eq, verbose=0, **solve_kwargs
    )
    eq = eqfam[-1]

    residual = _convergence_residual(eq)
    converged = residual < CONVERGENCE_RESIDUAL_THRESHOLD

    R0 = float(eq.compute("R0")["R0"])
    a = float(eq.compute("a")["a"])
    vol = float(eq.compute("V")["V"])
    iota_23_raw = float(eq.compute("iota", grid=LinearGrid(rho=[2.0 / 3.0]))["iota"][0])
    # tau_E_iss04 raises iota_23 to a fractional power (0.41); a near-axisymmetric
    # shape can solve to a tiny negative iota (floating-point noise around a true
    # zero), and a fractional power of a negative number is complex, which then
    # blows up fsolve downstream in confinement.py. abs() alone fixes that --
    # 0.0**0.41 (and anything tiny-but-positive) is fine in plain Python, no
    # complex/NaN issue. The floor here is NOT for that; it's only to keep
    # tau_E_iss04 from returning exactly 0.0, which would make confinement.py's
    # pb_res divide by zero inside fsolve. Bug, previously: this was 1e-6,
    # which is ~5000x too coarse -- 1e-6**0.41 = 0.0035, while a genuinely
    # near-axisymmetric DESC solve gives iota around 1e-15, where
    # 1e-15**0.41 = 7e-7. Flooring at 1e-6 was silently overriding real
    # near-zero iota with a value ~5000x larger, so tau_E came out looking
    # like a normal (if smallish) nonzero number instead of collapsing
    # toward zero as it physically should when there's no rotational
    # transform. 1e-30 is negligible relative to any real solve output, so
    # it only ever kicks in for a literal exact-zero edge case.
    iota_23 = max(abs(iota_23_raw), 1e-30)

    # Only trust the ripple/H-factor calc for an equilibrium that's actually
    # close to real force balance -- checked directly (see
    # CONVERGENCE_RESIDUAL_THRESHOLD's comment) that a poorly-converged
    # solve gives a neoclassical-transport quantity that swings around
    # non-monotonically as the shape is perturbed further, which isn't
    # physics, it's noise from evaluating a well-defined-only-at-equilibrium
    # quantity on something that isn't really at equilibrium. Skipping
    # the (expensive) ripple integral entirely when unconverged, rather
    # than computing it and discarding it, also saves real time.
    if compute_ripple and converged:
        eps = _eps_avg(eq)
        h = confinement.h_from_eps(eps)
    else:
        h = 1.0

    bfield_points, bfield_values = _boundary_bfield(eq)

    return DescResult(
        R0=R0,
        a=a,
        vol=vol,
        iota_23=iota_23,
        h=h,
        # Reflects whether the ripple integral actually ran, not just
        # whether the checkbox was checked -- see the comment above.
        ripple_computed=compute_ripple and converged,
        converged=converged,
        convergence_residual=residual,
        bfield_points=bfield_points,
        bfield_values=bfield_values,
    )


def _boundary_bfield(eq, n_theta=50, n_zeta=None):
    """|B| on the plasma boundary (rho=1), as a point cloud in DESC's own
    (X, Y, Z) -- mesh_view.py nearest-neighbor-maps this onto our own
    rendering grid rather than assuming any index correspondence, since
    DESC's internal theta is a flux-coordinate angle, not the same
    geometric theta our SurfaceBSpline uses -- the two grids' points don't
    line up index-for-index even though they describe the same boundary.

    NFP=1 (not eq.NFP) + endpoint=True, matching desc.plotting.plot_3d's
    own default grid exactly: passing eq.NFP here restricts the zeta range
    to a single field period (checked directly -- NFP=2 gave zeta in
    [0, pi], half the torus), while our own render grid always covers the
    *full* torus. The mismatch meant half the boundary had no nearby
    source points to match against, producing wrong colors there.
    """
    n_zeta = n_zeta or int(n_theta * eq.NFP)
    grid = LinearGrid(rho=np.array([1.0]), M=n_theta, N=n_zeta, NFP=1, endpoint=True)
    data = eq.compute(["X", "Y", "Z", "|B|"], grid=grid)
    points = np.stack([data["X"], data["Y"], data["Z"]], axis=1)
    return points.tolist(), np.asarray(data["|B|"]).tolist()


def _eps_avg(eq) -> float:
    """RMS effective ripple, ported from fusionhacks_metrics.py eps_avg."""
    from desc.integrals import Bounce2D

    rho = np.linspace(0.01, 1, 5)
    grid = LinearGrid(rho=rho, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=False)
    X, Y = 16, 32
    theta = Bounce2D.compute_theta(eq, X, Y, rho)
    Y_B = 32
    num_transit = 20
    num_well = 10 * num_transit
    num_quad = 32
    num_pitch = 45
    data = eq.compute(
        "effective ripple",
        grid=grid,
        theta=theta,
        Y_B=Y_B,
        num_transit=num_transit,
        num_well=num_well,
        num_quad=num_quad,
        num_pitch=num_pitch,
    )
    eps = grid.compress(data["effective ripple"])
    return float(np.sqrt(np.mean(eps**2)))
