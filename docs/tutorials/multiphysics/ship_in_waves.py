import os
from pathlib import Path

# --8<-- [start:code]
"""A ship in ocean waves: a free-floating hull in a 3-D tank of linear potential flow, and the waves it radiates."""

from types import SimpleNamespace

import jax
import numpy as np

import jno

jax.config.update("jax_enable_x64", True)  # the tank is one complex system
run = jno.setup(__file__)
SCALE = 1.0  # multiplies the mesh sizes
G, RHO = 9.81, 1.025  # kN, m, s, t: pressure in kPa
H, LAM, A_W = 60.0, 75.0, 1.2  # water depth, wave length, wave amplitude (head seas, travelling towards +x)
K = 2 * np.pi / LAM
W = np.sqrt(G * K * np.tanh(K * H))  # the dispersion relation w^2 = g k tanh(k h) fixes the frequency
L, B, T, RB, ZG = 60.0, 11.0, 4.0, 2.0, 0.5  # hull: length, beam, draft, bilge radius; centre of mass above the waterline
XCL, YCL, SPW = 150.0, 70.0, LAM  # clear tank to |x| = 150 m and y = 70 m, then a damping zone one wave length wide
SYM = 2.0  # the half y >= 0 is solved: forces on the whole ship are twice those on the half

# ---- the hull: the waterplane (bow at -x, blunt stern) extruded down and cut by a section with rounded bilges
xs = np.linspace(-L / 2, L / 2, 41)
s = (xs + L / 2) / L
half_beam = B / 2 * np.minimum(np.clip(s / 0.35, 0, 1) ** 0.6, 0.45 + 0.55 * np.clip((1 - s) / 0.1, 0, 1) ** 0.7)
hbp = lambda x: np.interp(x, xs, half_beam)  # half beam at the waterline
plan = [(x, 0.0) for x in xs] + [(x, h) for x, h in zip(xs[::-1], half_beam[::-1]) if h > 0]
arc = np.linspace(-np.pi / 2, 0, 7)[1:]
section = [(0.0, -T), (B / 2 - RB, -T)] + [(B / 2 - RB + RB * np.cos(t), -T + RB + RB * np.sin(t)) for t in arc]
section += [(B / 2, 0.0), (0.0, 0.0)]
hull = jno.shape.polygon(plan).extrude(T + 1).translate((0, 0, -T))
hull &= jno.shape.polygon(section).extrude(L + 4).rotate((0, 0, 0), (1, 1, 1), 2 * np.pi / 3).translate((-L / 2 - 2, 0, 0))
# mesh size: 1.5 m at the hull, 4 m on the surface of the clear tank (19 elements per wave length), coarser in the damping zone and with depth
near = lambda x, y, z: np.hypot(np.hypot(max(abs(x) - L / 2, 0), max(y - B / 2, 0)), max(-T - z, 0))
size = lambda x, y, z: min(
    (min(1.5 + 0.25 * near(x, y, z), 4.0) + 0.025 * max(abs(x) - XCL, y - YCL, 0)) * SCALE + 0.3 * abs(z), 15.0
)
d = (jno.shape.box(-XCL - SPW, 0, -H, XCL + SPW, YCL + SPW, 0) - hull).sized(size).domain()  # y = 0: symmetry plane
d.tag("hull", lambda x, y, z: (np.abs(x) <= L / 2 + 1e-6) & (z >= -T - 1e-6) & (y <= hbp(x) + 1e-6))
d.tag("surf", lambda x, y, z: z > -1e-9)  # the free surface, the hull's waterline included

# ---- weight = buoyancy, section by section: the section area, its centroid, the volume and the centre of gravity
yy = np.linspace(0, B / 2, 2001)
keel = np.where(
    yy <= B / 2 - RB, -T, -T + RB - np.sqrt(np.maximum(RB**2 - (yy - (B / 2 - RB)) ** 2, 0))
)  # keel height at y
integral = lambda f: np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(yy))])
area = lambda x: 2 * np.interp(hbp(x), yy, integral(-keel))  # submerged section area at x
z_sec = lambda x: 2 * np.interp(hbp(x), yy, integral(-(keel**2) / 2)) / np.maximum(area(x), 1e-9)  # height of its centroid
xq = np.linspace(-L / 2, L / 2, 2001)
VOL = np.trapezoid(area(xq), xq)
XG = np.trapezoid(area(xq) * xq, xq) / VOL

# ---- the water: psi = phi_t as a complex amplitude (e^{i w t}); eta = -psi / g, pressure p = -rho psi
cosh_ratio = lambda z: jno.np.cosh(K * (z + H)) / np.cosh(K * H)
sinh_ratio = lambda z: jno.np.sinh(K * (z + H)) / np.cosh(K * H)
psi_inc = lambda x, z: -G * A_W * cosh_ratio(z) * jno.np.exp(-1j * K * x)  # the incident Airy wave
dpsi_inc = lambda x, z, n: (
    -G * A_W * K * jno.np.exp(-1j * K * x) * (-1j * cosh_ratio(z) * n[..., 0:1] + sinh_ratio(z) * n[..., 2:3])
)
motion = lambda k, x, z, n: [n[..., 0:1], n[..., 2:3], (x - XG) * n[..., 2:3] - (z - ZG) * n[..., 0:1]][
    k
]  # surge, heave, pitch
lu = jno.solve.lu(backend="pardiso")


damp = lambda x, y, strength=1.0: (
    strength * W * jno.np.maximum(jno.np.maximum(jno.np.abs(x) - XCL, y - YCL), 0) ** 2 / SPW**2
)


def regions(
    dom, wall
):  # the coordinates (and normals) of the tank's regions, made once: the readouts below must use the same ones
    ax = lambda name: dom.variable(name, split=True)[:3]
    return SimpleNamespace(
        dom=dom, inside=ax("interior"), surf=ax("surf"), wall=ax(wall), n=dom.variable(wall, normals=True)
    )


def tank(r, flux, strength=1.0):
    """Laplace for psi in the tank, the free surface with a damping zone, and psi_n = flux on the wall (hull or wavemaker)."""
    psi = r.dom.unknown.scalar(order=2)  # quadratic elements: the phase error of a wave goes with (k h)^4
    v = psi.test()
    at = lambda f, c: f.bind(x=c[0], y=c[1], z=c[2])
    nu = damp(*r.surf[:2], strength)  # the damping rate, rising to w over one wave length
    grad = lambda f: jno.np.jacobian(at(f, r.inside), list(r.inside))
    fem = jno.fem(
        [
            jno.np.inner(grad(psi), grad(v)),  # Laplace
            -(W**2 - nu**2 - 2j * W * nu) / G * at(psi, r.surf) * at(v, r.surf),  # psi_z = (w^2 - nu^2 - 2i w nu) psi / g
            -flux(*r.wall, r.n) * at(v, r.wall),
        ]
    )
    return fem, psi, v, np.asarray(fem.solve(linear=lu))


# ---- check 1: a wave maker at one end of an empty strip of the tank sends an Airy wave through it
strip = jno.shape.box(-XCL, 0, -H, XCL + SPW, 20, 0).sized(size).domain()
strip.tag("surf", lambda x, y, z: z > -1e-9)
strip.tag("maker", lambda x, y, z: x < -XCL + 1e-6)
fem_s, *_, state_s = tank(regions(strip, "maker"), lambda x, y, z, n: dpsi_inc(x, z, n))
at_s = np.asarray(fem_s.field_points[0])
line = np.where((at_s[:, 2] > -1e-9) & (at_s[:, 1] < 1e-9) & (at_s[:, 0] < XCL))[0]
line = line[np.argsort(at_s[line, 0])]
k_fe = -np.polyfit(at_s[line, 0], np.unwrap(np.angle(state_s[line])), 1)[0]
amp = np.abs(state_s[line]) / G
print(
    f"free wave: k = {k_fe:.6f} against {K:.6f} (speed {W / k_fe:.3f} against {W / K:.3f} m/s), amplitude {amp.min():.4f} to {amp.max():.4f} m"
)
assert abs(k_fe / K - 1) < 3e-3 and np.ptp(amp) < 0.05 * A_W  # the amplitude ripple is the damping zone's ~1.5 % reflection

# ---- the four solves: the wave on the hull held still (diffraction), then unit surge, heave and pitch (radiation)
sea = regions(d, "hull")
xh, yh, zh = sea.wall
xf, yf, zf = sea.surf
nh = sea.n  # pointing out of the water, into the hull
solves = {"diffraction": tank(sea, lambda x, y, z, n: -dpsi_inc(x, z, n))}
for k, name in enumerate(("surge", "heave", "pitch")):
    solves[name] = tank(sea, lambda x, y, z, n, k=k: -(W**2) * motion(k, x, z, n))
force = lambda name, k, extra=0.0: (
    SYM
    * np.sum(  # the force on the whole ship in mode k from p = -rho psi, psi = extra + the solved field
        solves[name][0].eval(
            -RHO
            * (extra + solves[name][1].bind(x=xh, y=yh, z=zh))
            * motion(k, xh, zh, nh)
            * solves[name][2].bind(x=xh, y=yh, z=zh),
            solves[name][3],
        )
    )
)
F_exc = np.array([force("diffraction", k, psi_inc(xh, zh)) for k in range(3)])  # the wave's force on the held hull
Q = np.array(
    [[force(name, k) for name in ("surge", "heave", "pitch")] for k in range(3)]
)  # force of unit motion j in mode k
print(f"added mass and damping: heave {Q[1, 1].real / W**2:.0f} t, {-Q[1, 1].imag / W:.0f} kN s/m")

# ---- hydrostatics from the wetted surface: the rows of n_z integrate x^a z^b over the waterplane and the volume
fem_d, psi_d, v_d, state_d = solves["diffraction"]
pts = np.asarray(fem_d.field_points[0])
print(f"tank: {len(pts)} complex unknowns (quadratic elements on {len(d.mesh_connectivity['tetrahedra'])} tetrahedra)")
rows_z = np.asarray(fem_d.eval(nh[..., 2:3] * v_d.bind(x=xh, y=yh, z=zh), state_d)).real  # n_z weights at the hull nodes
A_WP, S_WP, I_WP = (SYM * ((pts[:, 0] - XG) ** a * rows_z).sum() for a in (0, 1, 2))
V_S, VZ = (-SYM * (pts[:, 2] ** a * rows_z / a).sum() for a in (1, 2))  # volume and its first moment about the waterline
print(
    f"hull: volume {V_S:.0f} m^3 against {VOL:.0f} from the sections, waterplane {A_WP:.0f} m^2, centre of buoyancy {VZ / V_S:.2f} m"
)
assert abs(V_S / VOL - 1) < 0.01

# ---- the rigid ship: (C - w^2 M - Q) X = F, the heave and pitch about the centre of mass, surge free (no mooring)
mass = RHO * V_S
pitch_inertia = RHO * np.trapezoid(area(xq) * (xq - XG) ** 2, xq)  # the weight is spread like the buoyancy
C = np.zeros((3, 3))
C[1, 1], C[1, 2], C[2, 1] = RHO * G * A_WP, RHO * G * S_WP, RHO * G * S_WP
C[2, 2] = RHO * G * (I_WP + VZ - V_S * ZG)  # waterplane + (centre of buoyancy - centre of gravity) V
X = np.linalg.solve(C - W**2 * np.diag([mass, mass, pitch_inertia]) - Q, F_exc)
print(
    f"motion: surge {abs(X[0]):.2f} m, heave {abs(X[1]):.2f} m, pitch {np.degrees(abs(X[2])):.2f} deg for a wave of amplitude {A_W} m"
)

# ---- check 2, Haskind: the exciting force from the radiation potentials and the incident wave alone, no diffraction solve
dpsi_rows = np.asarray(fem_d.eval(dpsi_inc(xh, zh, nh) * v_d.bind(x=xh, y=yh, z=zh), state_d))  # int dpsi_inc/dn v dS
F_haskind = np.array(
    [
        SYM
        * (
            np.sum(fem_d.eval(-RHO * psi_inc(xh, zh) * motion(k, xh, zh, nh) * v_d.bind(x=xh, y=yh, z=zh), state_d))
            - RHO / W**2 * np.sum(solves[name][3] * dpsi_rows)
        )
        for k, name in enumerate(("surge", "heave", "pitch"))
    ]
)
haskind = np.abs(F_haskind - F_exc).max() / np.abs(F_exc).max()
reciprocity = np.abs(Q - Q.T).max() / np.abs(Q).max()
print(
    f"Haskind: exciting force from the radiation fields differs by {haskind:.1e}; added mass and damping matrices symmetric to {reciprocity:.1e}"
)
assert haskind < 1e-6 and reciprocity < 1e-6

# ---- check 3, energy: the power the ship scatters leaves through the damping zone (hull integral against surface integral)
at = lambda f, x, y, z: f.bind(x=x, y=y, z=z)
g_rows = np.asarray(fem_d.eval(-dpsi_inc(xh, zh, nh) * v_d.bind(x=xh, y=yh, z=zh), state_d))  # int psi_n v dS on the hull
nu_rows = np.asarray(
    fem_d.eval(damp(xf, yf) * at(psi_d, xf, yf, zf) * at(v_d, xf, yf, zf), state_d)
)  # int nu psi v dS at the surface
p_hull, p_zone = (np.vdot(state_d, r) for r in (g_rows, 2 * W / G * nu_rows))
c_g = 0.5 * W / K * (1 + 2 * K * H / np.sinh(2 * K * H))
P_scat, P_wave = (
    SYM * RHO / (2 * W) * p_hull.imag,
    0.5 * RHO * G * A_W**2 * c_g,
)  # kW, and the wave's power per metre of crest
print(
    f"energy: the hull scatters {P_scat:.0f} kW, the damping zone absorbs {SYM * RHO / (2 * W) * p_zone.real:.0f} kW: as much as {P_scat / P_wave:.1f} m of the incident crest carries"
)
assert abs(p_hull.imag / p_zone.real - 1) < 1e-6 and p_zone.real > 0

# ---- check 4, the damping zone is a radiation condition: 1.5 times as strong, the exciting force changes by
fem_b, psi_b, v_b, state_b = tank(sea, lambda x, y, z, n: -dpsi_inc(x, z, n), strength=1.5)
F_b = SYM * np.array(
    [
        np.sum(
            fem_b.eval(
                -RHO * (psi_inc(xh, zh) + at(psi_b, xh, yh, zh)) * motion(k, xh, zh, nh) * at(v_b, xh, yh, zh), state_b
            )
        )
        for k in range(3)
    ]
)
reflection = np.abs(F_b - F_exc).max() / np.abs(F_exc).max()
print(f"damping zone 1.5 times stronger: exciting force changes by {reflection:.1e}")
assert reflection < 0.02

# ---- the hull girder: shear force and bending moment along the ship from the pressure on the hull, the hydrostatics and the inertia
FB, T_DECK, T_SIDE = 3.0, 0.020, 0.012  # freeboard, deck and bottom plating, side plating (m): an assumed box section
ZREF = (FB - T) / 2  # its neutral axis
parts = [("diffraction", 1.0, psi_inc(xh, zh)), ("surge", X[0], 0.0), ("heave", X[1], 0.0), ("pitch", X[2], 0.0)]
nodal = (
    lambda k: (
        SYM
        * sum(  # the pressure's force component k at every hull node, for the whole motion
            c
            * np.asarray(
                solves[nm][0].eval(
                    -RHO * (e + at(solves[nm][1], xh, yh, zh)) * nh[..., k : k + 1] * at(solves[nm][2], xh, yh, zh),
                    solves[nm][3],
                )
            )
            for nm, c, e in parts
        )
    )
)
f_x, f_z = nodal(0), nodal(2)
xst = np.linspace(-L / 2, L / 2, 121)  # stations from the bow
order = np.argsort(pts[:, 0])
left = lambda w: np.concatenate([[0], np.cumsum(w[order])])[
    np.searchsorted(pts[order, 0], xst, side="right")
]  # nodal values left of a station
xi = np.linspace(-L / 2, L / 2, 4001)
along = lambda f: np.interp(
    xst, xi, np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(xi))])
)  # integral from the bow
m_line = mass * area(xi) / VOL  # mass per metre
q_line = (W**2 * m_line - RHO * G * 2 * hbp(xi)) * (
    X[1] + (xi - XG) * X[2]
)  # inertia and the hydrostatic change of a heaving, pitching hull
tilt = m_line * G * X[2]  # the weight and the buoyancy, tilted against each other
shear = left(f_z) + along(q_line)
moment = (  # sagging +, about the neutral axis: vertical loads (x_s - x), horizontal loads their height above it
    xst * left(f_z)
    - left(pts[:, 0] * f_z)
    + left((pts[:, 2] - ZREF) * f_x)
    + xst * along(q_line)
    - along(xi * q_line)
    + along((ZG - ZREF) * (W**2 * m_line * X[0] - tilt) + (z_sec(xi) - ZREF) * tilt)
)
closure = max(abs(shear[-1]) / abs(shear).max(), abs(moment[-1]) / abs(moment).max())
I_sec = (
    2 * T_DECK * np.maximum(2 * hbp(xst), 2.0) * ((FB + T) / 2) ** 2 + 2 * T_SIDE * (FB + T) ** 3 / 12
)  # second moment of the box section
sigma_deck = (
    -moment * (FB - ZREF) / I_sec / 1e3
)  # MPa, tension positive, a complex amplitude: sagging puts the deck in compression
mid = len(xst) // 2
print(
    f"hull girder: bending moment {abs(moment).max():.0f} kN m at x = {xst[np.abs(moment).argmax()]:.1f} m, deck stress {abs(sigma_deck).max():.1f} MPa; the loads close at the stern to {closure:.1%}"
)
assert closure < 0.1
# --8<-- [end:code]

if out := os.environ.get("JNO_FIGURE_DATA"):
    from scipy.spatial import cKDTree

    mesh = d.mesh_connectivity
    pt, tet = np.asarray(mesh["points"]), np.asarray(mesh["tetrahedra"])
    assert np.allclose(pt, pts[: len(pt)])  # the first nodes of a P2 field are the mesh vertices
    faces = np.sort(tet[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3), axis=1)
    faces, count = np.unique(faces, axis=0, return_counts=True)
    faces = faces[count == 1]  # the boundary triangles
    top = faces[(pt[faces, 2] > -1e-9).all(1)]  # those on the free surface
    mid = lambda i, j: cKDTree(pts).query((pts[i] + pts[j]) / 2)[1]  # the P2 node in the middle of an edge
    ab, bc, ca = mid(top[:, 0], top[:, 1]), mid(top[:, 1], top[:, 2]), mid(top[:, 2], top[:, 0])
    a, b, c = top.T
    sub = np.concatenate(
        [np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
    )  # four per triangle
    on_surface = np.flatnonzero(pts[:, 2] > -1e-9)
    inc = -G * A_W * np.exp(-1j * K * pts[on_surface, 0])  # at z = 0
    np.savez_compressed(
        Path(out) / "ship_in_waves.npz",
        surface_nodes=pts[on_surface],
        surface_triangles=np.searchsorted(on_surface, sub),
        psi_incident=inc,
        psi_scattered=solves["diffraction"][3][on_surface],
        psi_radiated=sum(X[j] * solves[nm][3] for j, nm in enumerate(("surge", "heave", "pitch")))[on_surface],
        motion=X,
        centre=[XG, ZG],
        wave=[A_W, LAM, W, G, H, K],
        ship=[L, B, T, FB],
        stations=xst,
        moment=moment,
        shear=shear,
        sigma_deck=sigma_deck,
        half_beam=hbp(xst),
        clear=[XCL, YCL],
    )
