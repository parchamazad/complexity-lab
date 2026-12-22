"""Black-hole physics — Schwarzschild geometry as a nonlinear dynamical system.

Units are geometric (G = c = 1) with the black-hole mass M = 1, so:

- event horizon: r_s = 2
- photon sphere (unstable light orbits): r = 3
- innermost stable circular orbit (ISCO): r = 6
- critical impact parameter for light: b_c = 3√3 ≈ 5.196

Why it belongs in a complexity lab: the geodesic equation differs from
Newton's only by the nonlinear term 3Mu² — that single term produces
perihelion precession (6πM/p per orbit), an innermost stable orbit inside
of which things spiral in, and for light a capture/escape boundary at b_c
where the outcome flips for infinitesimal changes in aim. Same story as
the whole lab: a small nonlinearity, a rich phase portrait.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

M = 1.0
RS = 2.0 * M  # Schwarzschild radius
PHOTON_SPHERE = 3.0 * M
ISCO = 6.0 * M
B_CRIT = 3.0 * np.sqrt(3.0) * M  # capture threshold for photons


# --------------------------------------------------------------- 1D orbits


@dataclass
class OrbitResult:
    """A geodesic integrated over the orbit angle phi."""

    phi: np.ndarray  # orbit angle (rad)
    r: np.ndarray  # radius at each phi
    captured: bool  # fell through the horizon
    perihelion_phi: np.ndarray = field(default_factory=lambda: np.array([]))
    precession_per_orbit: float | None = None


def _integrate_binet(u0: float, du0: float, source: float, h: float, phi_max: float,
                     store_every: int = 8) -> OrbitResult:
    """RK4 for u'' = source - u + 3u², with source = M/L² (massive) or 0 (light).

    Stops at the horizon (u > 1/RS) or at infinity outbound (u <= 0), at the
    first step past either, so the end angle is good to one step ``h``.
    """
    if h <= 0:
        raise ValueError("the step h must be positive")
    u, w, phi = u0, du0, 0.0
    phis, rs = [0.0], [1.0 / u0]
    perihelia: list[float] = []
    captured = False
    n = 0

    def deriv(uu, ww):
        return (ww, source - uu + 3.0 * uu * uu)

    while phi < phi_max:
        k1 = deriv(u, w)
        k2 = deriv(u + h / 2 * k1[0], w + h / 2 * k1[1])
        k3 = deriv(u + h / 2 * k2[0], w + h / 2 * k2[1])
        k4 = deriv(u + h * k3[0], w + h * k3[1])
        u_new = u + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        w_new = w + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        phi += h
        if w > 0 and w_new <= 0:
            # u peaked inside the last step (du/dφ = w crossed zero). Locate
            # the turning point by interpolating w: recording the grid angle
            # would quantise the precession to steps of h, which swamps it
            # for weak-field orbits (Δφ = 6π/p << h when p is large).
            perihelia.append(phi - h + h * w / (w - w_new))
        u, w = u_new, w_new
        n += 1
        if u >= 1.0 / RS:  # crossed the horizon
            captured = True
            break
        if u <= 0:  # escaped to infinity
            break
        if n % store_every == 0:
            phis.append(phi)
            rs.append(1.0 / u)

    phis.append(phi)
    rs.append(max(1.0 / max(u, 1e-12), RS))

    prec = None
    if len(perihelia) >= 2 and not captured:
        prec = float(np.mean(np.diff(perihelia)) - 2 * np.pi)
    return OrbitResult(
        phi=np.array(phis),
        r=np.array(rs),
        captured=captured,
        perihelion_phi=np.array(perihelia),
        precession_per_orbit=prec,
    )


def timelike_orbit(p: float, e: float, n_orbits: float = 4, h: float = 0.002) -> OrbitResult:
    """Massive-particle orbit with periapsis r = p/(1+e) and apoapsis r = p/(1−e).

    Starts at periapsis with the angular momentum of the Schwarzschild orbit
    of that shape, L² = p²M / (p − (3 + e²)M) (Darwin 1959; Cutler, Kennefick
    & Poisson 1994). That orbit is bound only above the separatrix
    p = (6 + 2e)M. Below it the same start plunges into the hole: no bound
    orbit has that shape. (Until 2026-12-21 this used the Newtonian
    L = √(Mp), so a "p = 30, e = 0.3" orbit was really p ≈ 26.6, e ≈ 0.15.)
    """
    if not 0 <= e < 1:
        raise ValueError("eccentricity must be in [0, 1)")
    if p <= (3 + e * e) * M:
        raise ValueError(f"no orbit starts at rest radially at r = p/(1+e) with p <= (3 + e²)M, got p = {p}")
    L = p * np.sqrt(M / (p - (3 + e * e) * M))
    return _integrate_binet((1 + e) / p, 0.0, M / L**2, h, 2 * np.pi * n_orbits)


def timelike_orbit_at(r0: float, e: float = 0.01, n_orbits: float = 4) -> OrbitResult:
    """Mildly eccentric orbit about the *circular* solution at radius r0.

    With L = L_circ(r0) this is a nearly-circular orbit, whose precession
    tends to the epicyclic result 2π(1/√(1-6M/r0) - 1) per orbit as e → 0.
    ``n_orbits`` counts swings from perihelion to perihelion. ``r0`` must be
    outside the ISCO, and further out the larger e is: a big enough nudge
    near it still plunges.
    """
    if r0 <= ISCO:
        raise ValueError(f"circular orbits are stable only outside the ISCO ({ISCO}), got r0 = {r0}")
    L = circular_l(r0)
    swing = 2 * np.pi / np.sqrt(1 - ISCO / r0)           # the angle from one perihelion to the next
    return _integrate_binet((1 + e) / r0, 0.0, M / L**2, 0.002, swing * n_orbits)


def weak_field_precession_constant(p_values, e: float = 0.3) -> tuple[float, np.ndarray]:
    """Extrapolate p·Δφ to p → ∞, where it should equal Einstein's 6πM.

    The weak-field law Δφ = 6πM/p is the leading term of an expansion in
    M/p, so p·Δφ measured at finite p is slightly *larger* than 6πM.
    Fitting C(p) = p·Δφ against 1/p and taking the intercept removes that
    bias. Returns (C∞, C measured at each p).
    """
    p_values = np.asarray(p_values, dtype=float)
    if p_values.size < 2 or (np.diff(p_values) <= 0).any():
        raise ValueError("p_values must be at least two increasing values")
    if p_values[0] <= (6 + 2 * e) * M:
        raise ValueError(f"no bound orbit has p <= (6 + 2e)M = {(6 + 2 * e) * M:g}")
    c = np.array([
        float(timelike_orbit(p=float(p), e=e, n_orbits=4).precession_per_orbit) * float(p)
        for p in p_values
    ])
    slope, intercept = np.polyfit(1.0 / p_values, c, 1)
    return float(intercept), c


# Mercury: semi-major axis, eccentricity, orbital period; GM_sun/c^2 in metres
MERCURY_A_M = 5.7909e10
MERCURY_E = 0.20563
MERCURY_PERIOD_DAYS = 87.969
SUN_GM_OVER_C2_M = 1476.6


def mercury_precession(constant: float | None = None) -> float:
    """General-relativistic precession of Mercury's perihelion, arcsec/century.

    Uses Δφ = C/p per orbit with C = 6πM unless ``constant`` is given (for
    example the extrapolated value from ``weak_field_precession_constant``).
    The observed anomaly that Newtonian perturbations leave unexplained is
    43 arcsec/century (Clemence 1947).
    """
    c = 6.0 * np.pi * M if constant is None else float(constant)
    p = MERCURY_A_M * (1.0 - MERCURY_E**2) / SUN_GM_OVER_C2_M   # in units of M
    per_orbit_rad = c / p
    orbits_per_century = 36525.0 / MERCURY_PERIOD_DAYS
    return float(per_orbit_rad * (180.0 / np.pi) * 3600.0 * orbits_per_century)


def circular_l(r: float) -> float:
    """Angular momentum of a (possibly unstable) circular orbit at radius r."""
    u = 1.0 / r
    if r <= PHOTON_SPHERE:
        raise ValueError("no circular timelike orbit inside the photon sphere")
    return np.sqrt(M / (u - 3 * M * u * u))


def plunge_orbit(r0: float = 5.4, l_factor: float = 0.97, phi_max: float = 8 * np.pi) -> OrbitResult:
    """Orbit started just inside the ISCO on a slightly sub-circular L: it plunges."""
    if r0 >= ISCO:
        raise ValueError(f"r0 must be inside the ISCO ({ISCO}) to guarantee a plunge, got {r0}")
    if not 0 < l_factor < 1:
        raise ValueError("l_factor must be below 1: with more than the circular L the orbit can fly off")
    L = l_factor * circular_l(r0)
    return _integrate_binet(1.0 / r0, 0.0, M / L**2, 0.002, phi_max)


def null_ray(r0: float, alpha: float, h: float = 0.001, phi_max: float = 20 * np.pi) -> OrbitResult:
    """Light ray launched by a static observer at r0.

    ``alpha`` is the angle from the *inward* radial direction (0 = straight
    at the hole, π/2 = tangential). Returns the trajectory in the plane. A ray
    straight in or out never turns, so its angle stays 0 and only its two ends
    are given.
    """
    if r0 <= RS:
        raise ValueError(f"r0 must be outside the horizon ({RS}), got {r0}")
    if h <= 0:
        raise ValueError("the step h must be positive")
    if np.sin(alpha) < 1e-12:
        inward = np.cos(alpha) > 0
        return OrbitResult(phi=np.zeros(2), r=np.array([r0, RS if inward else np.inf]), captured=bool(inward))
    f0 = 1.0 - RS / r0
    u0 = 1.0 / r0
    du0 = np.sqrt(f0) / np.tan(alpha) * u0 if alpha != np.pi / 2 else 0.0
    return _integrate_binet(u0, du0, 0.0, h, phi_max)


def impact_parameter(r0: float, alpha: float) -> float:
    """Impact parameter of a ray launched from r0 at local angle alpha."""
    return r0 * np.sin(alpha) / np.sqrt(1.0 - RS / r0)


def deflection_angle(b: float, r0: float = 80.0) -> float:
    """Total deflection of a light ray with impact parameter b (np.inf if captured).

    Einstein's weak-field value is 4M/b; near b_c = 3√3 M the ray can loop
    the hole many times before escaping.
    """
    if not 0 <= b < r0 / np.sqrt(1.0 - RS / r0):
        raise ValueError("no ray launched inward from r0 has this impact parameter")
    alpha = np.arcsin(b * np.sqrt(1.0 - RS / r0) / r0)
    res = null_ray(r0, alpha)
    if res.captured:
        return np.inf
    # An unbent ray launched at angle alpha (from the inward radial) sweeps
    # exactly pi - alpha before returning to infinity; the excess is the
    # deflection (Einstein: 4M/b at leading order).
    return float(res.phi[-1] - (np.pi - alpha))


# ----------------------------------------------------- 3D Cartesian tracer


def _null_accel(X: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Schwarzschild null-geodesic acceleration: a = -(3/2) rs h² X / r⁵.

    ``h = |X × V|`` is the (conserved) photon angular momentum. This compact
    3-D form reproduces the planar equation u'' + u = 3Mu² exactly.
    """
    cross = np.cross(X, V)
    h2 = np.einsum("ij,ij->i", cross, cross)
    r2 = np.einsum("ij,ij->i", X, X)
    coeff = -1.5 * RS * h2 / np.maximum(r2, 1e-12) ** 2.5
    return coeff[:, None] * X


def ray_paths(X0: np.ndarray, V0: np.ndarray, max_steps: int = 6000,
              escape_r: float = 70.0, sample_every: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Trace parallel rays (N,3 starts and unit directions); returns (paths, captured).

    ``paths`` has shape (N, S, 3): the sampled trajectory, frozen where a
    ray terminated. ``captured`` flags rays that crossed the horizon.
    Velocities are *not* renormalised: |X x V| is a conserved quantity only
    in the true affine parametrisation, and renormalising distorts
    strong-field paths (the photon ring in particular).
    """
    X = np.array(X0, dtype=float)
    V = np.array(V0, dtype=float)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    n = X.shape[0]
    captured = np.zeros(n, dtype=bool)
    done = np.zeros(n, dtype=bool)
    samples: list[np.ndarray] = [X.copy()]

    for step in range(max_steps):
        act = ~done
        if not act.any():
            break
        Xa, Va = X[act], V[act]
        r = np.linalg.norm(Xa, axis=1)
        speed = np.maximum(np.linalg.norm(Va, axis=1), 1e-6)
        dl = np.clip(0.05 * r / speed, 1e-3, 1.0)[:, None]  # ~constant spatial step

        k1v = _null_accel(Xa, Va)
        k2v = _null_accel(Xa + dl / 2 * Va, Va + dl / 2 * k1v)
        k3v = _null_accel(Xa + dl / 2 * (Va + dl / 2 * k1v), Va + dl / 2 * k2v)
        k4v = _null_accel(Xa + dl * (Va + dl / 2 * k2v), Va + dl * k3v)
        Vn = Va + dl / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        Xn = Xa + dl / 6 * (Va + 2 * (Va + dl / 2 * k1v) + 2 * (Va + dl / 2 * k2v) + (Va + dl * k3v))

        r_new = np.linalg.norm(Xn, axis=1)
        now_captured = r_new < 1.02 * RS
        now_escaped = (r_new > escape_r) & (np.einsum("ij,ij->i", Xn, Vn) > 0)
        captured[act] |= now_captured
        done[act] = now_captured | now_escaped
        X[act], V[act] = Xn, Vn

        if step % sample_every == 0:
            samples.append(X.copy())

    return np.array(samples).transpose(1, 0, 2), captured


# ------------------------------------------------------- accretion disk


def disk_shift(P: np.ndarray, V: np.ndarray, *, camera_r: float = np.inf,
               doppler: bool = True, redshift: bool = True) -> np.ndarray:
    """Frequency shift g = seen/emitted of light from the disk's gas, for rays traced back from the camera.

    ``P`` holds the points (rays, 3) where the rays meet the disk in the plane z = 0, and ``V``
    their directions dx/dλ there, pointing away from the camera, with λ affine as in ``render_disk``.
    The gas moves on circular orbits, counter-clockwise, at v = √(M/(r − 2M)) past an observer at
    rest there (Bardeen, Press & Teukolsky 1972 with no spin). g is the product of the Doppler
    factor √(1 − v²)/(1 − v·cos) and the gravitational factor √((1 − 2M/r)/(1 − 2M/camera_r));
    either can be switched off. The brightness seen scales as g³.
    """
    r = np.linalg.norm(P, axis=1)
    f = 1 - RS / r
    g = np.sqrt(f / (1 - RS / camera_r)) if redshift else np.ones_like(r)
    if doppler:
        radial = np.einsum("ij,ij->i", V, P) / r
        energy = np.sqrt(radial**2 + f * (np.einsum("ij,ij->i", V, V) - radial**2))
        along_gas = (P[:, 1] * V[:, 0] - P[:, 0] * V[:, 1]) / r       # of the light, which runs against V
        v = np.sqrt(M / (r - RS))
        g = g * np.sqrt(1 - v**2) / (1 - v * np.sqrt(f) * along_gas / energy)
    return g


def _blackbody(t: np.ndarray) -> np.ndarray:
    """Stylised blackbody colours: deep red -> orange -> yellow-white."""
    return np.stack(
        [np.clip(1.3 * t + 0.05, 0, 1), np.clip(1.6 * (t - 0.2), 0, 1), np.clip(1.8 * (t - 0.55), 0, 1)],
        axis=1,
    )


def _starfield(directions: np.ndarray, cell: float = 0.012) -> np.ndarray:
    """Deterministic hashed starfield on the sky, viewed along each direction.

    ``cell`` is the angular bin size: smaller bins mean more, finer stars
    landing inside a typical camera field of view.
    """
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    valid = norms[:, 0] > 0  # rays still in flight have no escape direction
    d = directions / np.maximum(norms, 1e-12)
    theta = np.arccos(np.clip(d[:, 2], -1, 1))
    phi = (np.arctan2(d[:, 1], d[:, 0]) + 2 * np.pi) % (2 * np.pi)
    ci = (theta / cell).astype(np.uint64)
    cj = (phi / cell).astype(np.uint64)
    h = ci * np.uint64(1000003) + cj
    h = (h * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(33)
    x1 = h.astype(np.float64) / 2**31  # 31 bits survive the shift -> [0, 1)
    is_star = x1 > 0.99
    bright = np.clip((x1 - 0.99) / 0.01, 0, None) ** 1.2
    sky = np.full((directions.shape[0], 3), 0.012)
    sky[:, 2] += 0.008  # faint blue haze
    sky += (is_star * bright * 3.0)[:, None] * np.array([[1.0, 0.97, 0.92]])
    sky[~valid] = 0.0  # rays still in flight render black
    return sky


def render_disk(
    width: int = 320,
    height: int = 220,
    *,
    camera_r: float = 26.0,
    inclination_deg: float = 80.0,
    azimuth_deg: float = 0.0,
    fov_deg: float = 36.0,
    r_in: float = ISCO,
    r_out: float = 15.0,
    doppler: bool = True,
    redshift: bool = True,
    max_steps: int = 1800,
) -> np.ndarray:
    """Backward ray-trace a thin accretion disk around a Schwarzschild hole.

    Returns an ``(height, width, 3)`` RGB image in [0, 1]. Physics captured:
    gravitational light bending (the disk's far side appears above *and*
    below the hole), the photon ring, the black shadow (~2 b_c across),
    relativistic Doppler beaming (approaching side brighter) and
    gravitational redshift (see ``disk_shift``). Colours and the emitted
    brightness are stylised, not spectroscopic. ``r_in`` must lie outside
    3M, where circular orbits end. The camera launches its rays in flat
    directions; a static observer at r = 26 would see angles about 4 % smaller
    (its rays have b = r sin ψ / √(1 − 2M/r)).
    """
    if r_in <= PHOTON_SPHERE:
        raise ValueError("r_in must be larger than 3M: no gas can circle closer in")
    inc = np.radians(inclination_deg)
    az = np.radians(azimuth_deg)
    C = camera_r * np.array([np.sin(inc) * np.cos(az), np.sin(inc) * np.sin(az), np.cos(inc)])
    forward = -C / np.linalg.norm(C)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-9:                # straight down the axis: any level direction will do
        right = np.array([-np.sin(az), np.cos(az), 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    half = np.tan(np.radians(fov_deg) / 2)
    xs = np.linspace(-1, 1, width) * half * width / height
    ys = np.linspace(1, -1, height) * half
    dirs = (
        forward[None, None, :]
        + xs[None, :, None] * right[None, None, :]
        + ys[:, None, None] * up[None, None, :]
    ).reshape(-1, 3)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    n = dirs.shape[0]
    X = np.tile(C, (n, 1))
    V = dirs
    color = np.zeros((n, 3))
    transmittance = np.ones(n)
    active = np.ones(n, dtype=bool)
    captured = np.zeros(n, dtype=bool)
    escape_dirs = np.zeros((n, 3))

    for _ in range(max_steps):
        act = np.nonzero(active)[0]
        if act.size == 0:
            break
        Xa, Va = X[act], V[act]
        r = np.linalg.norm(Xa, axis=1)
        speed = np.maximum(np.linalg.norm(Va, axis=1), 1e-6)
        dl = np.clip(0.05 * r / speed, 1e-3, 1.0)[:, None]  # ~constant spatial step

        k1v = _null_accel(Xa, Va)
        k2v = _null_accel(Xa + dl / 2 * Va, Va + dl / 2 * k1v)
        k3v = _null_accel(Xa + dl / 2 * (Va + dl / 2 * k1v), Va + dl / 2 * k2v)
        k4v = _null_accel(Xa + dl * (Va + dl / 2 * k2v), Va + dl * k3v)
        Vn = Va + dl / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        Xn = Xa + dl / 6 * (Va + 2 * (Va + dl / 2 * k1v) + 2 * (Va + dl / 2 * k2v) + (Va + dl * k3v))

        # Equatorial-plane crossings between Xa and Xn -> disk hits.
        za, zn = Xa[:, 2], Xn[:, 2]
        cross = za * zn < 0
        if cross.any():
            t = (za / (za - zn))[cross, None]
            P = (Xa[cross] + t * (Xn[cross] - Xa[cross]))
            rc = np.linalg.norm(P, axis=1)
            hit = (rc >= r_in) & (rc <= r_out)
            if hit.any():
                Ph, rch = P[hit], rc[hit]
                shift = disk_shift(Ph, Vn[cross][hit], camera_r=camera_r, doppler=doppler, redshift=redshift)
                temp = (rch / r_in) ** -0.75
                tnorm = np.clip((temp - 0.45) / 0.55, 0, 1)
                intensity = (0.8 + 5.0 * tnorm) * shift**3
                rgb = _blackbody(tnorm)
                opacity = 0.75
                idx = act[cross][hit]
                color[idx] += (transmittance[idx] * opacity)[:, None] * intensity[:, None] * rgb
                transmittance[idx] *= 1 - opacity

        r_new = np.linalg.norm(Xn, axis=1)
        now_captured = r_new < 1.02 * RS
        now_escaped = (r_new > 70.0) & (np.einsum("ij,ij->i", Xn, Vn) > 0)
        captured[act[now_captured]] = True
        escape_dirs[act[now_escaped]] = Vn[now_escaped]
        active[act] = ~(now_captured | now_escaped)
        X[act], V[act] = Xn, Vn

    sky = _starfield(escape_dirs)
    total = color + transmittance[:, None] * sky
    total[captured] = color[captured]  # inside the shadow nothing shines
    img = 1.0 - np.exp(-total)  # soft tonemap
    return np.clip(img, 0, 1).reshape(height, width, 3)
