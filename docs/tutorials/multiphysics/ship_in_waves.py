import os
from pathlib import Path

# --8<-- [start:code]
"""A ship in ocean waves: the water's pressure on the hull, and the stress it makes as the ship hogs and sags."""

from types import SimpleNamespace

import jax
import numpy as np
import shapely

import jno

jax.config.update("jax_enable_x64", True)
run = jno.setup(__file__)
G, RHO = 9.81, 1.025  # gravity, sea-water density: kN, m, s, t, so stress is in kPa
H, A_W, L = 60.0, 2.5, 100.0  # water depth, wave amplitude, wave length = ship length at the waterline
K = 2 * np.pi / L
W = np.sqrt(G * K * np.tanh(K * H))  # the dispersion relation w^2 = g k tanh(k h) fixes the frequency
E, NU, T_PLATE, KAPPA = 2.1e8, 0.3, 0.6, 0.05  # steel (kPa), plating thickness, soft springs (kN/m^3)
XL, XR = -150.0, 150.0  # the tank ends, a wave length from the ship on both sides
ddot, dot = lambda a, c: jno.np.inner(a, c, n_contract=2), jno.np.inner
lu = jno.solve.lu(backend="host")

# ---- the ship's outline, bow at the left: keel, stern, aft deckhouse with funnel, forecastle, flared bow
OUTLINE = [(-36, -6), (44, -6), (48, -4.6), (49.7, -2.2), (50, 0), (50.4, 3), (50.6, 5)]
OUTLINE += [(45, 5), (45, 18.5), (44, 18.5), (44, 23.5), (39.5, 22.5), (39.5, 18.5), (31, 18.5), (31, 15)]
OUTLINE += [(27, 15), (27, 11), (24, 11), (24, 5), (-35, 5), (-35, 8), (-53, 8)]
OUTLINE += [(-52.2, 5.5), (-51, 2.8), (-50, 0), (-48.2, -2.3), (-44.5, -4.4)]
# the steel is the plating, T_PLATE thick, round compartments that four bulkheads and the decks divide
rooms = shapely.Polygon(OUTLINE).buffer(-T_PLATE, join_style="mitre")
for x0, x1 in [(-36.7, -35.3), (-14.7, -13.3), (7.3, 8.7), (23.3, 24.7)]:
    rooms = rooms.difference(shapely.box(x0, -10, x1, 6.5))
for x0, x1, z0, z1 in [(24, 45, 3.0, 5.9), (24, 45, 10.2, 11.2), (27, 45, 14.2, 15.2)]:
    rooms = rooms.difference(shapely.box(x0, z0, x1, z1))
ship = jno.shape.polygon(OUTLINE, size=0.3)
for room in rooms.geoms:
    ship = ship - jno.shape.polygon(list(room.exterior.coords)[:-1])
outline = shapely.LineString([*OUTLINE, OUTLINE[0]])
on_hull = lambda x, n, name: (x[:, 1] <= 1e-9) & (shapely.distance(outline, shapely.points(x[:, :2])) < 1e-6)
# mesh size: 0.5 m at the free surface and the hull, coarser with depth and away from the ship
size = lambda x, z, _: min(0.5 + 0.08 * abs(z), 0.5 + 0.05 * np.hypot(max(abs(x) - 51, 0), max(-6 - z, 0)) + 0.04 * abs(z))
tank = jno.shape.rect(XL, -H, XR, 0.0).sized(size)
steel = shapely.Polygon(OUTLINE).difference(rooms)  # mass properties: the weight is the displacement, spread over the steel
A_WET = shapely.Polygon(OUTLINE).intersection(shapely.box(-100, -100, 100, 0)).area
RHO_S, (XG, ZG) = RHO * A_WET / steel.area, steel.centroid.coords[0]
ship_d, sea_d, free_d = ship.domain(), (tank - jno.shape.polygon(OUTLINE)).sized(size).domain(), tank.domain()
ship_d.tag("wet", on_hull)  # the wetted hull, as the steel sees it and as the water sees it
sea_d.tag("hull", on_hull)


# ---- the water: potential flow at the wave frequency, psi = phi_t = Pc cos(wt) + Ps sin(wt); pressure p = -rho psi.
# The hull may move, rigidly, as surge, heave and pitch about the centre of mass: a[k] are their (complex) amplitudes
mode = lambda k, x, z, n: [n[..., 0:1], n[..., 1:2], (x - XG) * n[..., 1:2] - (z - ZG) * n[..., 0:1]][
    k
]  # mode k's motion . n
shift = lambda a, x, z: (
    a[0] - a[2] * (z - ZG),
    a[1] + a[2] * (x - XG),
)  # the hull's displacement at (x, z), real amplitudes


def waves(d, wave=A_W, a=None):
    x, z, _ = d.variable("interior", split=True)
    (xt, zt, _), (xl, zl, _), (xr, zr, _) = (d.variable(s, split=True) for s in ("top", "left", "right"))
    (Pc, vc), (Ps, vs) = (d.fem_symbols(names=(n, "v" + n)) for n in ("Pc", "Ps"))
    b = lambda f, x, z: f.bind(x=x, y=z)
    grad = lambda f: jno.np.jacobian(f, [x, z])
    inc = wave * G * jno.np.cosh(K * (zl + H)) / np.cosh(K * H)  # the incident Airy wave on the left end
    terms = [
        dot(grad(Pc), grad(vc)) + dot(grad(Ps), grad(vs)),  # Laplace: div grad psi = 0
        -(W**2) / G * (b(Pc, xt, zt) * b(vc, xt, zt) + b(Ps, xt, zt) * b(vs, xt, zt)),  # free surface: psi_z = w^2/g psi
        (2 * K * inc * jno.np.sin(K * xl) + K * b(Ps, xl, zl)) * b(vc, xl, zl),  # left: the wave in, and
        (-2 * K * inc * jno.np.cos(K * xl) - K * b(Pc, xl, zl)) * b(vs, xl, zl),  # what comes back out
        K * (b(Ps, xr, zr) * b(vc, xr, zr) - b(Pc, xr, zr) * b(vs, xr, zr)),  # right: the wave out
    ]
    if a is not None:  # the moving hull: psi_n = -w^2 (displacement . n)
        xh, zh, _ = d.variable("hull", split=True)
        n = d.variable("hull", normals=True)
        for part, v in ((np.real(a), vc), (np.imag(a), vs)):
            terms += [W**2 * sum(part[k] * mode(k, xh, zh, n) for k in range(3)) * b(v, xh, zh)]
    return jno.fem(terms), (Pc, vc), (Ps, vs)


# ---- the ship: plane-stress steel, free in space. Loaded by the water's pressure, by the weight of the steel carried
# along with the hull's motion (inertia) and by the hydrostatic pressure the motion changes; soft springs hold what is left
def girder(d, loads=None, a=None):
    x, z, _ = d.variable("interior", split=True)
    xw, zw, _ = d.variable("wet", split=True)
    n = d.variable("wet", normals=True)
    lam, mu = E * NU / (1 - NU**2), E / (2 * (1 + NU))  # plane-stress Lame parameters
    eps = lambda f, ax: jno.np.symgrad(f, ax)
    sigma = lambda f, ax: 2 * mu * eps(f, ax) + lam * jno.np.trace(eps(f, ax)) * jno.np.identity(2)
    disp = [d.fem_symbols(value_shape=(2,), order=2, names=(f"w{i}", f"u{i}")) for i in "cs"]  # cos and sin parts
    proj = [d.fem_symbols(order=1, names=(f"s{i}", f"t{i}")) for i in "cs"]  # sigma_xx, projected on the nodes
    terms = []
    for k, ((w, u), (s, t)) in enumerate(zip(disp, proj)):
        terms += [ddot(sigma(w, [x, z]), eps(u, [x, z])) + KAPPA * dot(w.bind(x=x, y=z), u.bind(x=x, y=z))]
        terms += [(s.bind(x=x, y=z) - sigma(w, [x, z])[..., 0, 0]) * t.bind(x=x, y=z)]
        if loads:  # a wave pressure p(x) on the wet side: sigma n = -p n
            terms += [loads[k](xw) * dot(n, u.bind(x=xw, y=zw), n_contract=1)]
        if a is not None:
            part = (np.real(a), np.imag(a))[k]
            dx, dz = shift(part, x, z)
            terms += [-RHO_S * W**2 * (dx * u.bind(x=x, y=z)[0] + dz * u.bind(x=x, y=z)[1])]  # the steel's inertia
            terms += [-RHO * G * shift(part, xw, zw)[1] * dot(n, u.bind(x=xw, y=zw), n_contract=1)]  # hydrostatics
    window = jno.np.maximum(1 - jno.np.abs(x) / 2, 0) / 2  # a section of the ship: weight 1 in all, centred on x = 0
    traction = lambda w: dot(sigma(w.bind(x=xw, y=zw), [xw, zw]), n, n_contract=1)
    pull = lambda w, lever: (
        sigma(w, [x, z])[..., 0, 0] * window * lever
    )  # force (lever 1) or moment (lever z - zref) of a section
    spring = lambda w, u: KAPPA * dot(w.bind(x=x, y=z), u.bind(x=x, y=z))
    return SimpleNamespace(
        fem=jno.fem(terms), disp=disp, proj=proj, n=n, traction=traction, pull=pull, spring=spring, x=x, z=z, window=window
    )


# ---- check 1, the wave tank without the ship: a free wave runs at the speed the dispersion relation gives
tank_fem, (Pc, _), (Ps, _) = waves(free_d)
sol = np.asarray(tank_fem.solve(linear=lu))
at = np.asarray(tank_fem.field_points[tank_fem.block_index(Pc)])
top = np.where(np.abs(at[:, 1]) < 1e-9)[0]
top = top[np.argsort(at[top, 0])]
eta = [-sol[tank_fem.blocks[tank_fem.block_index(P)]][top] / G for P in (Pc, Ps)]  # eta = -psi/g at z = 0
k_tank = np.polyfit(at[top, 0], np.unwrap(np.arctan2(eta[1], eta[0])), 1)[0]
amp = np.hypot(*eta)
print(
    f"free wave: k = {k_tank:.6f} against {K:.6f} (speed {W / k_tank:.4f} against {W / K:.4f} m/s), amplitude {amp.min():.4f} to {amp.max():.4f} m"
)
assert abs(k_tank / K - 1) < 2e-3 and np.ptp(amp) < 1e-3 * A_W

# ---- check 2, the ship half alone: a box barge on a wave, the midship bending moment against beam theory
DRAFT, TOP = 6.0, 5.0
box = lambda t: jno.shape.rect(-L / 2 + t, -DRAFT + t, L / 2 - t, TOP - t, size=0.3)
barge_d = (box(0) - box(T_PLATE)).domain()
barge_d.tag("wet", lambda x, n, name: (x[:, 1] <= 1e-9) & ((np.abs(x[:, 0]) >= L / 2 - 1e-9) | (x[:, 1] <= -DRAFT + 1e-9)))
q0 = RHO * G * A_W  # the wave's pressure over the whole draft, hydrostatic in a long wave, crest amidships
barge = girder(barge_d, loads=[lambda x: q0 * jno.np.cos(K * x), lambda x: 0 * x])
(wb, ub), _ = barge.disp
state_b = np.asarray(barge.fem.solve(linear=lu))
integral = lambda g, term, state: float(np.asarray(g.fem.eval(term, state)))
z_na = integral(barge, barge.z * barge.window, state_b) / integral(barge, barge.window, state_b)  # neutral axis
M_fe = integral(barge, barge.pull(wb, barge.z - z_na), state_b)
N_fe = integral(barge, barge.pull(wb, 1.0), state_b)
# beam theory: a free beam under the net load q(x) = q0 cos(kx) has M(0) = q0 / k^2 (1 + 1) = q0 L^2 / (2 pi^2), hogging;
# the pressure on the two ends pulls the barge with N = q0 DRAFT at the depth DRAFT / 2, which is off the neutral axis
M_beam = q0 * L**2 / (2 * np.pi**2) - q0 * DRAFT * (z_na + DRAFT / 2)
print(
    f"barge: midship hogging moment {M_fe:.0f} kN m/m from the stresses, {M_beam:.0f} from beam theory (ratio {M_fe / M_beam:.4f}); axial force {N_fe:.1f} against {q0 * DRAFT:.1f} kN/m"
)
assert abs(M_fe / M_beam - 1) < 0.03 and abs(N_fe / (q0 * DRAFT) - 1) < 0.03

# ---- the ship floats, held against surge: the water is solved three times (the wave on a hull held still, then unit heave
# and unit pitch of the hull) and the hull's equation of motion  (C - w^2 M - Q_rad) a = Q_wave  closes the loop
xg, zg, _ = sea_d.variable("hull", split=True)
n_sea = sea_d.variable("hull", normals=True)
p = lambda P: -RHO * P.bind(x=xg, y=zg)  # the pressure psi gives the hull, kPa
rows = lambda fem, term, field, state: np.asarray(fem.eval(term, state))[fem.blocks[fem.block_index(field)]]


def solve_water(**kw):
    fem, *syms = waves(sea_d, **kw)
    return fem, syms, np.asarray(fem.solve(linear=lu))


def hull_forces(fem, syms, state):  # the water's force on the hull, as surge, heave and pitch (complex amplitudes)
    at = np.asarray(fem.field_points[fem.block_index(syms[0][0])])
    out = []
    for P, v in syms:  # nodal force rows, then their sums and their moment about the centre of mass
        fx, fz = (rows(fem, p(P) * n_sea[..., c : c + 1] * v.bind(x=xg, y=zg), P, state) for c in (0, 1))
        out.append(np.array([fx.sum(), fz.sum(), ((at[:, 0] - XG) * fz - (at[:, 1] - ZG) * fx).sum()]))
    return out[0] + 1j * out[1]


fixed = solve_water()
Q_wave = hull_forces(*fixed)
FREE = [1, 2]  # heave and pitch; the horizontal force is left to the springs
Q_rad = np.array(
    [hull_forces(*solve_water(wave=0.0, a=np.eye(3)[k] + 0j)) for k in FREE]
).T  # column: the force of unit motion k
# the hydrostatic stiffness C_ij = rho g int (z-motion of mode j)(mode i . n) ds, and the mass matrix diag(m, m, I)
fem_f, ((Pf, vf), _), state_f = fixed
at = np.asarray(fem_f.field_points[fem_f.block_index(Pf)])
gx, gz = (
    rows(fem_f, RHO * G * n_sea[..., c : c + 1] * vf.bind(x=xg, y=zg), Pf, state_f) for c in (0, 1)
)  # rho g n_k, per node
in_mode = np.array([gx, gz, (at[:, 0] - XG) * gz - (at[:, 1] - ZG) * gx])  # rho g (mode i . n), per node
C = in_mode @ np.array([0 * at[:, 0], 1 + 0 * at[:, 0], at[:, 0] - XG]).T  # heave and pitch lift the hull
frame0 = girder(ship_d)
inertia = RHO_S * integral(frame0, (frame0.x - XG) ** 2 + (frame0.z - ZG) ** 2, np.zeros(frame0.fem.dofs))
M = np.diag([RHO * A_WET, RHO * A_WET, inertia])
amp = np.zeros(3, complex)
amp[FREE] = np.linalg.solve(
    (C - W**2 * M)[np.ix_(FREE, FREE)] - Q_rad[FREE], Q_wave[FREE]
)  # heave (m), pitch (rad), complex
print(f"hull motion: heave {abs(amp[1]):.2f} m, pitch {np.degrees(abs(amp[2])):.2f} deg; the wave has amplitude {A_W} m")

# ---- the water and the ship, coupled: the pressure on the moving hull loads the ship, one way
water, (Pc, vc), (Ps, vs) = waves(sea_d, a=amp)
frame = girder(ship_d, a=amp)
(wc, uc), (ws, us) = frame.disp
core = jno.core([water, frame.fem] + [frame.traction(w) + p(P) * frame.n for w, P in ((wc, Pc), (ws, Ps))])
state_w, state_s = (np.asarray(s) for s in core.solve(coupling=jno.solve.coupling()))

# ---- check 3, the waves: the ship does no work on the water over a period, so what it reflects and transmits adds up
at_w = np.asarray(water.field_points[water.block_index(Pc)])
surf = np.where(np.abs(at_w[:, 1]) < 1e-9)[0]
eta = sum(1j**i * -state_w[water.blocks[water.block_index(P)]][surf] / G for i, P in enumerate((Pc, Ps)))  # eta_c + i eta_s
two_waves = lambda lo, hi: np.linalg.lstsq(
    np.exp(1j * K * np.outer(at_w[surf, 0][m := (at_w[surf, 0] > lo) & (at_w[surf, 0] < hi)], [1, -1])), eta[m], rcond=None
)[0]
(incident, reflected), (transmitted, _) = two_waves(XL + 10, -75), two_waves(75, XR - 10)
R, T = abs(reflected / incident), abs(transmitted / incident)
print(f"waves: the ship reflects {R:.3f} and transmits {T:.3f} of the wave's amplitude (R^2 + T^2 = {R**2 + T**2:.4f})")
assert abs(R**2 + T**2 - 1) < 0.01

# ---- check 4, equilibrium of the free ship: the water's force, the hydrostatic change and the inertia cancel, so the
# soft springs have nothing left to carry; and the force the water exerts on the hull satisfies the equation of motion
Q_total = hull_forces(water, [(Pc, vc), (Ps, vs)], state_w)
motion_residual = np.abs((Q_total - C @ amp + W**2 * M @ amp)[FREE]).max() / np.abs(Q_wave).max()
spring = lambda w, u: rows(frame.fem, frame.spring(w, u), w, state_s).reshape(-1, 2).sum(0)  # what the springs carry, kN/m
F_spring = np.array([spring(w, u) for w, u in ((wc, uc), (ws, us))])  # cos and sin parts, (x, z)
print(
    f"net force on the free ship: the springs carry {np.abs(F_spring[:, 1]).max():.1e} kN/m vertically (the wave's vertical force is {np.abs(Q_total[1]):.0f}) and {np.abs(F_spring[:, 0]).max():.0f} kN/m horizontally; equation of motion holds to {motion_residual:.1e}"
)
assert motion_residual < 2e-3 and np.abs(F_spring[:, 1]).max() < 1e-3 * np.abs(Q_wave[1])

# ---- the bending moment of the section amidships, over one wave period: M(t) = Mc cos(wt) + Ms sin(wt)
z_ship = integral(frame, frame.z * frame.window, state_s) / integral(frame, frame.window, state_s)
Mc, Ms = (integral(frame, frame.pull(w, frame.z - z_ship), state_s) for w, _ in frame.disp)
M_peak, phase = np.hypot(Mc, Ms), np.arctan2(Ms, Mc)  # hogging +M_peak at wt = phase, sagging -M_peak half a period later
stress = (
    np.hypot(*(state_s[frame.fem.blocks[frame.fem.block_index(s)]] for s, _ in frame.proj)) / 1e3
)  # sigma_xx amplitude, MPa
print(
    f"ship: bending moment amidships {M_peak:.0f} kN m/m, {M_peak / (q0 * L**2 / (2 * np.pi**2)):.0%} of the static wave load of the barge"
)
print(f"  largest sigma_xx amplitude {stress.max():.2f} MPa; {frame.fem.dofs} DOFs in the ship, {water.dofs} in the water")
assert M_peak > 0
# --8<-- [end:code]

if out := os.environ.get("JNO_FIGURE_DATA"):
    mesh = ship_d.mesh_connectivity
    verts, tri = np.asarray(mesh["points"])[:, :2], np.asarray(mesh["triangles"])
    nv = len(verts)
    part = lambda f: state_s[frame.fem.blocks[frame.fem.block_index(f)]]
    for w, _ in frame.disp:  # the first nodes of a P2 field are the mesh vertices, a P1 field is one value per vertex
        assert np.allclose(np.asarray(frame.fem.field_points[frame.fem.block_index(w)])[:nv, :2], verts)
    top = surf[np.argsort(at_w[surf, 0])]
    np.savez_compressed(
        Path(out) / "ship_in_waves.npz",
        vertices=verts,
        cells=tri,
        displacement=np.array([part(w).reshape(-1, 2)[:nv] for w, _ in frame.disp]),  # (cos, sin), (vertices, 2), m
        sigma_xx=np.array([part(s) for s, _ in frame.proj]) / 1e3,  # (cos, sin), MPa
        outline=np.array(OUTLINE),
        motion=amp,  # surge, heave, pitch about the centre of mass (complex)
        centre=[XG, ZG],
        surface_x=at_w[top, 0],
        surface_psi=np.array([state_w[water.blocks[water.block_index(P)]][top] for P in (Pc, Ps)]),
        wave=[A_W, L, W, G, H],
        moment=[Mc, Ms],
    )
