"""The web app's black-hole shader, checked through a Python port of its ray maths.

The GLSL needs a GPU, so tools/check_web_app.py cannot run it. This file ports the
fragment shader's camera, its photon stepping, the frequency shift of the disk's gas and
the ray's direction at escape (for the sky), checks that the lines it ports are still the
lines in web/index.html, and compares the port with an independent integration of the same
geodesics in 3-D Cartesian coordinates.

Until 2026-12-21 both direction formulas used the orbit plane's phi = 0 basis instead
of the basis at the photon's angle phi (audit H3): the sky was looked up in the wrong
direction (161 degrees off on the median ray) and the Doppler boost was often reversed.
The disk now uses the ray's conserved energy and angular momentum and needs no direction;
its gas also moved too slowly before, at sqrt(M/r) instead of sqrt(M/(r - 2M)).
"""

from pathlib import Path

import numpy as np
import pytest

from complexity_lab.relativity import disk_shift

HTML = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text()

# The shader lines this port follows. If one changes, change the port with it.
PORTED = [
    "vec3 dir = normalize(fwd + 2.0 * tan(0.5 * u_fov) * (uv.x * rgt + uv.y * up));",
    "float w = -sqrt(max(1.0 - (1.0 - 2.0/r) * b*b / (r*r), 0.0));",
    """    w += 0.5 * dl * b*b / (r*r*r) * (1.0 - 3.0 / r);
    r += dl * w;
    w += 0.5 * dl * b*b / (r*r*r) * (1.0 - 3.0 / r);
    phi += dl * b / (rPrev * r);
""",
    "float grav = sqrt((1.0 - 2.0/rr) / (1.0 - 2.0/R0));",
    "float motion = sqrt(1.0 - 3.0/rr) / (sqrt(1.0 - 2.0/rr) * (1.0 + b * cross(n1, n2).z / (rr * sqrt(rr))));",
    "float shift = grav * mix(1.0, motion, u_doppler);",
    "escapeDir = normalize(w * (n1 * cos(phi) + n2 * sin(phi)) + (b / max(r, 0.1)) * (-n1 * sin(phi) + n2 * cos(phi)));",
]
R0, RIN, ROUT = 22.0, 6.0, 15.0          # the shader's camera distance, disk inner edge, default outer edge
INCL, FOV = np.radians(80), np.radians(34)  # the tab's defaults
PIXELS = [(x, y) for x in (-0.7, -0.35, 0.0, 0.35, 0.7) for y in (-0.4, 0.0, 0.4)]


def camera(uvx, uvy):
    C = R0 * np.array([np.sin(INCL), 0.0, np.cos(INCL)])
    fwd = -C / R0
    rgt = np.cross(fwd, [0.0, 0.0, 1.0]); rgt /= np.linalg.norm(rgt)
    up = np.cross(rgt, fwd)
    d = fwd + 2 * np.tan(FOV / 2) * (uvx * rgt + uvy * up)
    return C, d / np.linalg.norm(d)


def step(r, w, phi, b):
    """One step of the shader's loop."""
    dl = min(max(0.05 * r, 0.02), 0.5)
    if r < 4.0:
        dl = 0.07
    before = r
    w += 0.5 * dl * b * b / r**3 * (1 - 3 / r)
    r += dl * w
    w += 0.5 * dl * b * b / r**3 * (1 - 3 / r)
    phi += dl * b / (before * r)
    return r, w, phi


def port(uvx, uvy, old_basis=False):
    """The shader's loop: leapfrog steps of r and phi in the orbit plane (n1, n2)."""
    C, d = camera(uvx, uvy)
    n1 = C / R0
    tc = d - d.dot(n1) * n1; n2 = tc / np.linalg.norm(tc)
    b = np.linalg.norm(np.cross(C, d))
    r, phi = R0, 0.0
    w = -np.sqrt(max(1 - (1 - 2 / r) * b * b / (r * r), 0.0))
    launch = w * n1 + b / r * n2
    hits = []

    def direction(w_, r_, phi_):
        if old_basis:
            v = w_ * n1 + b / max(r_, 0.1) * n2
        else:
            v = w_ * (n1 * np.cos(phi_) + n2 * np.sin(phi_)) + b / max(r_, 0.1) * (-n1 * np.sin(phi_) + n2 * np.cos(phi_))
        return v / np.linalg.norm(v)

    for _ in range(600):
        rP, phP = r, phi
        r, w, phi = step(r, w, phi, b)
        pP = rP * (n1 * np.cos(phP) + n2 * np.sin(phP)); pN = r * (n1 * np.cos(phi) + n2 * np.sin(phi))
        if pP[2] * pN[2] < 0:
            P = pP + (pN - pP) * pP[2] / (pP[2] - pN[2])
            rr = np.linalg.norm(P)
            if RIN < rr < ROUT:
                grav = np.sqrt((1 - 2 / rr) / (1 - 2 / R0))
                motion = np.sqrt(1 - 3 / rr) / (np.sqrt(1 - 2 / rr) * (1 + b * np.cross(n1, n2)[2] / (rr * np.sqrt(rr))))
                hits.append(grav * motion)
        if r < 2.05:
            return "captured", hits, None, C, launch
        if r > 42.0 and w > 0.0:
            return "escaped", hits, direction(w, r, phi), C, launch
    return "running", hits, None, C, launch


def reference(C, launch, h=0.003):
    """x'' = -3 b^2 x / r^5: the Schwarzschild null geodesic (M = 1) in Cartesian form, by RK4,
    from the port's own launch direction. Its radial part is the shader's
    r'' = b^2/r^3 (1 - 3/r) with phi' = b/r^2, but it needs no orbit-plane basis at all."""
    b2 = float(np.dot(np.cross(C, launch), np.cross(C, launch)))
    acc = lambda x: -3.0 * b2 * x / np.linalg.norm(x) ** 5
    x, v = C.copy(), launch.copy()
    hits = []
    for _ in range(200_000):
        s = h * max(np.linalg.norm(x), 1.0)
        k1x, k1v = v, acc(x)
        k2x, k2v = v + s / 2 * k1v, acc(x + s / 2 * k1x)
        k3x, k3v = v + s / 2 * k2v, acc(x + s / 2 * k2x)
        k4x, k4v = v + s * k3v, acc(x + s * k3x)
        xn = x + s / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        vn = v + s / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        if x[2] * xn[2] < 0:
            t = x[2] / (x[2] - xn[2])
            if RIN < np.linalg.norm(x + (xn - x) * t) < ROUT:
                P, vv = x + (xn - x) * t, v + (vn - v) * t
                hits.append(float(disk_shift(P[None], vv[None], camera_r=R0)[0]))
        x, v = xn, vn
        r = np.linalg.norm(x)
        if r < 2.05:
            return "captured", hits, None
        if r > 42.0 and x.dot(v) > 0:
            return "escaped", hits, v / np.linalg.norm(v)
    return "running", hits, None


def degrees(a, b):
    return float(np.degrees(np.arccos(np.clip(a.dot(b), -1.0, 1.0))))


def test_the_port_follows_the_shader():
    for line in PORTED:
        assert line in HTML, line


@pytest.fixture(scope="module")
def compared():
    out = {"escape": [], "escape_old": [], "disk": [], "status": 0, "edge": 0, "n": 0}
    for uvx, uvy in PIXELS:
        status, hits, esc, C, launch = port(uvx, uvy)
        _, _, esc_old, _, _ = port(uvx, uvy, old_basis=True)
        ref_status, ref_hits, ref_esc = reference(C, launch)
        out["n"] += 1
        b = np.linalg.norm(np.cross(C, launch))
        if status != ref_status:
            if abs(b / (3 * np.sqrt(3)) - 1) < 0.01:
                out["edge"] += 1          # grazing the photon sphere: the shader's step is too coarse there
            else:
                out["status"] += 1
        if status == ref_status == "escaped":
            out["escape"].append(degrees(esc, ref_esc))
            out["escape_old"].append(degrees(esc_old, ref_esc))
        out["disk"] += list(zip(hits, ref_hits))
    return out


def test_rays_escape_where_the_geodesic_goes(compared):
    # Captured or escaped: the same verdict on every ray, two of them within 1 % of the critical
    # impact parameter 3√3 (b = 5.227; the shader captured both until its step became a leapfrog).
    assert compared["status"] == 0 and compared["edge"] == 0
    assert len(compared["escape"]) >= 5
    assert np.median(compared["escape"]) < 0.1 and max(compared["escape"]) < 1       # degrees, at the shader's own step
    assert np.median(compared["escape_old"]) > 90                    # the phi = 0 basis: the sky looked up backwards


def test_the_disk_shifts_light_as_the_library_s_does(compared):
    mine, ref = np.array(compared["disk"]).T
    assert mine.size >= 10
    assert ref.max() > 1.2 and ref.min() < 0.6                       # both the approaching and the receding side
    off = np.abs(mine / ref - 1)
    assert np.median(off) < 0.0001 and off.max() < 0.001            # 0.003 % and 0.06 %: the shader's step


def test_the_shader_captures_light_at_the_right_impact_parameter():
    # Regression: the step kicked the radial speed once, before moving, and captured rays out to
    # 0.75 % above 3 sqrt(3) M. Two half kicks round the move bring that below 0.05 %.
    def captured(b):
        r, w = R0, -np.sqrt(1 - (1 - 2 / R0) * b * b / R0**2)
        for _ in range(600):
            r, w, _ = step(r, w, 0.0, b)
            if r < 2.05:
                return True
            if r > 42.0 and w > 0:
                return False
        return True
    low, high = 5.0, 5.5
    for _ in range(30):
        middle = (low + high) / 2
        low, high = (middle, high) if captured(middle) else (low, middle)
    assert low == pytest.approx(3 * np.sqrt(3), rel=5e-4)


def test_the_camera_draws_angles_five_percent_larger_than_a_static_observer_sees():
    # README's stated limit. For a static observer at R0 a ray at angle a from the hole has impact
    # parameter R0 sin(a) / sqrt(1 - 2/R0) (Synge 1966); the shader uses the flat-space R0 sin(a).
    C, d = camera(0.2, 0.0)
    b = np.linalg.norm(np.cross(C, d))
    angle = np.arccos(-d.dot(C) / R0)
    seen = np.arcsin(b / R0 * np.sqrt(1 - 2 / R0))
    assert angle / seen == pytest.approx(1.05, abs=0.005)
