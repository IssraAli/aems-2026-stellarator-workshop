"""ISS04 confinement-time proxy, ported from
~/Documents/w2026/desc-hackathon/fusionhacks_metrics.py (FusionHacks 2026).

sigmav/tau_E_iss04/pb_res/h_from_eps are ported verbatim (pure math, no
equilibrium dependency). temp_from_eq/neutron_fluence took a desc
`equilibrium` object there; here they're refactored to take the handful of
scalars they actually used (temp_from_params/neutron_fluence_from_params),
so the same formulas work whether those scalars come from live surface
geometry + slider defaults, or from a solved DESC equilibrium.
"""

import numpy as np
from scipy.optimize import brentq

mu0 = (4 * np.pi) * 1e-7  # permeability of free space
keV_to_J = 1.6022e-16
E_alpha = 3.5e3 * keV_to_J  # in J
BETA = 0.05

# Below this, iota_23 is treated as exactly zero (see solve()). tau_E_iss04
# raises iota_23 to the *weak* power 0.41, so there's no iota small enough
# to make the formula itself round to a displayed tau_E of 0 -- iota=1e-15
# (an actual near-axisymmetric DESC solve output) still gives iota**0.41 =
# 7e-7, and multiplied by the other O(10-1000ms) terms in tau_E_iss04 that
# nets out to a few microseconds to milliseconds, not zero (checked
# directly). No rotational transform means no nested closed flux surfaces
# to confine anything in the first place, so "confinement time approaches
# zero very slowly as a continuous power law" is the wrong shape for this
# regime regardless -- explicitly zeroing out below this threshold is the
# correct physical statement, not a numerical workaround.
IOTA_ZERO_THRESHOLD = 1e-6

# Lawson criterion (fusion triple product), D-T, commonly cited textbook
# figure for ignition: n * T * tau_E >= ~3e21 m^-3 * keV * s. Approximate,
# not a precise research-grade number -- good enough for "is this shape's
# confinement in the right ballpark," which is the point of this tool.
LAWSON_TRIPLE_PRODUCT = 3e21  # m^-3 * keV * s


def sigmav(T):
    """D-T reaction rate parameter [m^3/s] given temperature T [keV] (Bosch and Hale)."""
    BG = 34.3827  # sqrt(keV)
    mr_c2 = 1124656  # keV

    C1 = 1.17302e-9
    C2 = 1.51361e-2
    C3 = 7.61886e-2
    C4 = 4.60643e-3
    C5 = 1.35000e-2
    C6 = -1.06750e-4
    C7 = 1.36600e-5

    numerator = T * (C2 + T * (C4 + T * C6))
    denominator = 1.0 + T * (C3 + T * (C5 + T * C7))
    theta = T / (1.0 - (numerator / denominator))

    xi = (BG**2 / (4.0 * theta)) ** (1.0 / 3.0)

    prefactor = C1 * theta * np.sqrt(xi / (mr_c2 * T**3))
    sigma_v = prefactor * np.exp(-3.0 * xi)
    return 1e-6 * sigma_v


def h_from_eps(eps):
    """H-factor sigmoid from RMS effective ripple eps (dimensionless)."""
    h_max = 10
    h_min = 0.7
    mu = 2
    k = 2
    # eps is physically a magnitude (RMS effective ripple), so it should
    # never be <= 0 -- but floating-point noise around a true near-zero
    # ripple can still produce exactly 0.0 or a tiny negative value.
    # Checked directly: eps=0.0 only "works" via IEEE log(0)=-inf,
    # exp(-inf)=0 arithmetic (correct in the limit, but noisy --
    # RuntimeWarning), while eps<0 (even -1e-10) silently returns NaN with
    # *no* warning at all, which then propagates into tau_E_iss04 as a NaN
    # tau_E -- exactly the "sudden jump to a broken value between
    # otherwise-smoothly-varying shapes" that reads as non-smooth. Floor
    # explicitly instead of relying on IEEE edge-case luck. Leaves genuine
    # NaN input alone (that's an upstream failure, e.g. DESC's ripple
    # integral itself failing -- shouldn't be silently papered over here).
    if np.isfinite(eps):
        eps = max(eps, 1e-12)
    q = eps / 0.1
    return h_min + ((h_max - h_min) / (1 + np.exp(k * (np.log(q) + mu))))


def tau_E_iss04(h, B, R0, a, n, iota_23, P_ext, verbose=False):
    """ISS04 energy confinement time [s]."""
    n0 = n / 1e19
    p0 = P_ext / 1e6
    tau_E = h * 0.465 * (B**0.84) * (R0**0.64) * (a**2.28) * (n0**0.54) * (p0**(-0.61)) * (iota_23**0.41)
    if verbose:
        print("B =", B, "R =", R0, "a =", a, "n19 =", n0, "PMW =", p0, "iota =", iota_23, "h =", h, "tau_E =", tau_E)
    return tau_E


def p_bremsstrahlung(n, T, vol, z_eff=1.0):
    """Bremsstrahlung radiation loss [W] (NRL Plasma Formulary, standard
    systems-code form). n in m^-3, T in keV.

    Added specifically because the ISS04 loss term (3nTV/tau_E) shrinks
    to nothing as P_ext -> 0 (tau_E ~ P_ext^-0.61 diverges) -- extrapolated
    well outside the heating-power range that scaling was ever fit to, and
    with density in this model set by a fixed beta rather than by P_ext,
    nothing else stops the model from treating an arbitrarily-low P_ext as
    a free win. Bremsstrahlung depends only on n and T, not tau_E, so it
    doesn't vanish there -- checked directly (see temp_from_params): at
    P_ext=1MW, the implied density from beta=0.05 gives ~9.5MW of
    Bremsstrahlung, ~10x the heating power itself. At realistic P_ext
    (~50MW) it's under 0.3% -- real physics, not a thumb on the scale for
    reasonable operating points.
    """
    return 5.35e-37 * z_eff * n**2 * np.sqrt(T) * vol


def pb_res(T, beta, B_on_axis, R0, a, iota_23, h, vol, P_ext):
    """Power-balance residual [MW] at temperature T [keV]."""
    n = (beta * B_on_axis**2) / (2 * mu0 * T * keV_to_J)
    tau_E = tau_E_iss04(h, B_on_axis, R0, a, n, iota_23, P_ext)
    p_brem = p_bremsstrahlung(n, T, vol)
    res = (
        P_ext
        + ((n**2) / 4) * sigmav(T) * vol * E_alpha
        - 3 * (n * T * vol * keV_to_J) / tau_E
        - p_brem
    )
    return res / 1e6


def temp_from_params(R0, a, B_on_axis, vol, iota_23, h, P_ext, beta=BETA):
    """Solve the power-balance temperature [keV] given plasma/device parameters.

    Was fsolve(..., x0=5) -- a fixed starting guess, silently unreliable
    (see git history / old comment here for the details). Replaced with a
    scan-then-bracket approach, which is what pb_res's actual shape needs:
    with the Bremsstrahlung term (p_bremsstrahlung, in pb_res) included,
    pb_res(T) is deeply negative near T=0 (radiation diverges there),
    negative again at high T, and positive in between *only* if there's
    enough power to overcome radiation losses at all -- checked directly
    across the sliders' ranges. So there are 0 or 2 roots, never
    reliably 1, and no fixed single bracket works for both a "no solution"
    case and a "two solutions" case. Take the first (lowest-T) upward
    crossing -- the temperature the plasma settles at as heating raises it
    from cold, i.e. the actual achieved operating point, not the
    higher-T/thermally-unstable ignition-adjacent one.
    """
    args = (beta, B_on_axis, R0, a, iota_23, h, vol, P_ext)
    T_grid = np.logspace(-3, np.log10(2000.0), 1000)
    res_grid = np.array([pb_res(T, *args) for T in T_grid])
    upward_crossings = np.flatnonzero(np.diff(np.sign(res_grid)) > 0)
    if len(upward_crossings) == 0:
        raise ValueError(
            "No power-balance solution: not enough heating power (P_ext) to "
            "sustain this density against Bremsstrahlung radiation losses at "
            "any temperature -- try raising P_ext or lowering beta"
        )
    i = upward_crossings[0]
    return brentq(pb_res, T_grid[i], T_grid[i + 1], args=args)


def neutron_fluence_from_params(B_on_axis, vol, T, beta=BETA):
    """Neutron fluence [neutrons/s] given B, volume, and solved temperature."""
    n = (beta * B_on_axis**2) / (2 * mu0 * T * keV_to_J)
    return 0.25 * (n**2) * sigmav(T) * vol


def solve(R0, a, B_on_axis, vol, iota_23, h, P_ext, beta=BETA):
    """Full proxy: solved temperature, confinement time, and neutron fluence."""
    if abs(iota_23) < IOTA_ZERO_THRESHOLD:
        # See IOTA_ZERO_THRESHOLD's comment -- no rotational transform, no
        # confinement, definitionally, not "a very small positive number".
        return {"T_keV": 0.0, "tau_E_s": 0.0, "neutron_fluence": 0.0, "n_m3": 0.0}
    T = temp_from_params(R0, a, B_on_axis, vol, iota_23, h, P_ext, beta=beta)
    n = (beta * B_on_axis**2) / (2 * mu0 * T * keV_to_J)
    tau_E = tau_E_iss04(h, B_on_axis, R0, a, n, iota_23, P_ext)
    fluence = neutron_fluence_from_params(B_on_axis, vol, T, beta=beta)
    return {"T_keV": T, "tau_E_s": tau_E, "neutron_fluence": fluence, "n_m3": n}


def triple_product(result: dict) -> float:
    """n * T * tau_E [m^-3 * keV * s], for comparison against LAWSON_TRIPLE_PRODUCT."""
    return result["n_m3"] * result["T_keV"] * result["tau_E_s"]
