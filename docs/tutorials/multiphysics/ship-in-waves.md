# A ship in ocean waves

<span class="tutorial-tag">FEM</span> <span class="tutorial-tag">Coupling</span> [:material-download: `ship_in_waves.py`](ship_in_waves.py){ .tutorial-download download="ship_in_waves.py" }

A 60 m ship floats free in head seas of 75 m wave length. The sea is a three-dimensional tank of linear potential flow
(`jno.fem`, quadratic elements) with the ship's wetted hull cut out of it. The wave runs into the hull and is reflected
and scattered by it; the ship, held by nothing but the water, surges, heaves and pitches, and the waves its own motion
makes are part of the sea you see. The motion is not prescribed: it comes from the rigid-body equation of motion, with
the hydrostatic stiffness of the hull, and the exciting force, the added mass and the damping from four solves of the
tank. Along the hull, the pressure and the inertia are summed into the shear force and the bending moment of the hull
girder, and beam theory turns the moment into the stress in the deck.

![The sea surface in head seas as a lit three-dimensional surface, drawn over one wave period, with a 60 m ship floating in it. The waves come from the left, the ship's bow, and are coloured by elevation from -1.2 m (brown) to 1.2 m (teal). The ship heaves, pitches and surges with the wave; the surface around it carries the wave the ship reflects, the shadow behind it and the waves it radiates. The deck is coloured by its computed stress, red in tension and blue in compression, and the strip under the sea shows the same stress along the ship: it swings between tension and compression as the ship hogs and sags.](ship_in_waves.gif)

*The computed sea surface $\eta(x, y, t)$ and the ship over one wave period. The surface is the sum of three parts the
solves give: the incident wave, the wave the held hull scatters, and the waves the moving hull radiates. Vertical
displacements (waves, heave, pitch, surge) are drawn 4 times larger than true; lengths, beam, draft and freeboard are
true. The hull above the water (topsides, deck, deckhouse, funnel) is drawn for orientation; the model sees only the wetted
hull. The deck's colour is the computed deck stress $\sigma_{xx}$ at each station, red tension and blue compression;
the strip shows the same stress (MPa) along the ship, bow at the left.*

## What is solved, and what is not

**Water.** Linear potential flow at the wave frequency $\omega$ (small waves, no viscosity, no breaking). With $\phi$ the
velocity potential and $\psi = \phi_t$, the amplitude $\hat\psi(x, y, z)$ of $\psi = \mathrm{Re}(\hat\psi e^{i\omega t})$ is
complex, and `jno.fem` solves for it directly (a complex unknown, one complex system). The elevation is $\eta = -\psi/g$,
the pressure $p = -\rho\psi$. In the water $\Delta\hat\psi = 0$; on the free surface $\hat\psi_z = \omega^2\hat\psi/g$; on the
hull $\hat\psi_n$ is the normal acceleration of the hull. The tank is 60 m deep, so $\omega^2 = g k\tanh kh$ gives
$\omega$ = 0.9065 rad/s for $\lambda$ = 75 m (period 6.93 s). The water is solved on the half $y \ge 0$ with a symmetry
plane at $y = 0$: head seas and the three symmetric motions (surge, heave, pitch) make that exact.

**Outer boundary: a damping zone.** The tank is 450 m long and the solved half 145 m wide, and what the ship sends out must leave. The
free-surface condition gets a damping term, $\hat\psi_z = (\omega^2 - \nu^2 - 2i\omega\nu)\hat\psi/g$ (kinematic and
dynamic conditions each lose $\nu$, a numerical beach), with $\nu$ rising quadratically from 0 to $\omega$ over one wave length
at all three outer sides. The walls themselves carry no flux. The incident wave is not fed in at a wall: the solves are for
the part of the field the ship adds, with the exact Airy wave subtracted, so the damping zone only ever sees outgoing
waves.

**Four solves, one equation of motion.** With the hull held still, the incident wave is diffracted: the added field has $\hat\psi_n = -\partial_n\hat\psi_{inc}$ on the
hull, and the pressure of the incident wave plus the diffracted one is the exciting force $F$. The hull moving with a unit surge, heave or pitch radiates a field with $\hat\psi_n = -\omega^2\,(\text{unit motion}\cdot n)$;
its pressure on the hull is the force of that motion, $Q$. The ship is a rigid body of the mass of the water it displaces, with weight spread like the buoyancy
along its length and the centre of gravity 0.5 m above the waterline, and no mooring:

$$\left(C - \omega^2 M - Q\right)\hat X = \hat F ,$$

with $C$ the hydrostatic stiffness (waterplane and the centre of buoyancy; $C = 0$ in surge), $M$ the mass matrix, and $\hat X$ the complex surge, heave and pitch.
Each radiation field is multiplied by its computed amplitude and added to the sea: **the waves the hull radiates are the
feedback of the ship's motion on the water, and they are in the picture.**

**The hull girder.** The loads on the hull are three parts per metre of ship: the pressure (summed from the water's
force at the hull nodes), the change of the hydrostatic pressure with heave and pitch, and the inertia of the ship's own
mass. Their sum is zero in total (that is the equation of motion), and the shear force $V(x)$ and the bending moment
$M(x)$ follow by integrating from the bow. The deck stress is beam theory on an assumed box section of the hull: deck and
bottom plating 20 mm, sides 12 mm, 3 m of freeboard, $\sigma = -M\,(z - z_{na})/I$ with $M$ positive when the ship sags.

**Not in the model.** The elastic hull does not feed back into the water: the hull is rigid for the water, and the stress
is read from the rigid-body loads. Two-way fluid-structure coupling of a deforming hull with a moving free surface is not supported in
jNO yet (gaps d926237 and 638a751). Also left out: viscosity (no roll damping, in head seas no roll anyway), nonlinear
waves and the second-order drift force (so a free ship has no steady surge), forward speed, the part of the ship above
the waterline in the water's equations (it is wall-sided at the waterline), and a mooring.

## Result

The wave has amplitude 1.2 m and wave length 75 m. The hull is 60 m long, 11 m wide and 4 m deep
(draft), displacing 2164 m³ of water. In the wave it
moves with amplitudes of 0.35 m in surge, 0.51 m in heave and 4.52 degrees in pitch. The held hull would scatter 441 kW of
wave power, as much as 11.3 m of the incident crest carries. Heave added mass and damping are 2272 t and
1606 kN s/m. The largest bending moment, 7102 kN m near amidships, gives a deck stress of 4.1 MPa. The tank has 75335 complex unknowns (quadratic elements on 46454 tetrahedra).

![The hull girder from the side at the two extreme instants of the cycle, sagging (a trough amidships) and hogging (a crest amidships), at true scale with the computed motion. The hull's side view is coloured by the axial stress in the box section from beam theory, from -4.1 MPa (blue, compression) to 4.1 MPa (red, tension): the deck is in compression and the bottom in tension when the ship sags, the other way round when it hogs. The line is the computed sea surface along the centre line.](ship_in_waves_girder.png)

*Axial stress of the hull girder (MPa) at the instants of largest sagging and hogging moment. The wave surface along the
centre line is the computed one; the ship's heave and pitch are true, the stress varies linearly over the depth of the
section.*

## The script

The ship's plan and section are in the first lines of the script: the waterplane is extruded down and cut by a rounded
section with `jno.shape` (`&` is the intersection), the box of water minus the hull is meshed with sizes graded with the
distance from the hull and the depth, and the wetted hull and the free surface are tagged.

```python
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
```

### The water

```python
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
```

`tank` is the whole water problem. The first term is Laplace, the second the free surface with the damping zone (complex coefficient), the third the flux
through the hull. The same function, with a different flux, gives the diffraction and the three radiation problems. The
function returns the finite-element object, the unknown and the test function, and the solved state.

### Check 1: a free wave runs at the dispersion relation's speed

```python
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
```

An empty strip of the tank, 20 m wide, has a wave maker with the exact Airy flux at one end and the damping zone at the
other. The phase of the field along the strip advances at $k$ = 0.083738 per metre against $0.083776$ from
$\omega^2 = g k\tanh kh$ (a relative error of $4.5\times10^{-4}$ with quadratic elements of 4 m at the surface). The amplitude varies between 1.170 and 1.215 m: the
damping zone returns about 1.5 % of the wave's amplitude, which shows as that ripple.

### The four solves and the forces

```python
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
```

`force` is the force on the whole ship in a mode (surge, heave, pitch) from the pressure of a solved field, read at the hull nodes with `fem.eval`.
The volume from the surface integral of the wetted hull ($V = -\oint z\,n_z\,dS$) agrees with the volume from the section areas to 0.14 %, which checks the hull mesh and the normals.

### The ship and the checks

```python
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
```

**Check 2, Haskind.** The exciting force on a fixed hull can be computed from the radiation fields and the incident wave alone (Green's second identity between the two, valid when both are outgoing),
$F_k = -\rho\!\int\hat\psi_{inc}\,(m_k\!\cdot\! n)\,dS + (\rho/\omega^2)\!\int\hat\psi_k\,\hat\psi_{inc,n}\,dS$. The force from this expression and the force from the diffraction solve agree to $1.6\times10^{-15}$, and the added mass and damping
matrices are symmetric to $1.2\times10^{-16}$. These are exact consequences of linear theory, but they hold to rounding because
the discretised tank operator is symmetric: they test the bookkeeping (signs, normals, the force integrals), not the radiation condition. That is checks 3 and 4.

```python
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
```

**Check 3, the energy flux balance** (the form of the optical theorem for this solve). Over a period the incident wave
gives no energy to the fixed hull; what the hull scatters leaves through the damping zone. The scattered power from the hull
integral, $\mathrm{Im}\oint\hat\psi^*_s\,\hat\psi_{s,n}\,dS\,\rho/2\omega$, and the power the damping zone absorbs, the surface integral of $2\omega\nu|\hat\psi_s|^2/g$, are equal to rounding, 441 kW. Compared with the wave's
power per metre of crest, the hull scatters like an 11.3 m wide piece of crest. This check says that no energy leaves the tank any other way, and that the damping zone absorbs (it is positive).

**Check 4, the damping zone is a radiation condition.** A zone 1.5 times as strong changes the exciting force by 0.68 %: what comes back from the zone is small.

### The hull girder

```python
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
```

The nodal pressure loads left of a station, plus the integrals of the hydrostatic and inertia loads on a fine grid in $x$, give the shear force and the bending moment at 121 stations. The moment is
the moment about the section's neutral axis; the horizontal pressure forces enter with their height above it, and the tilt of the weight against the buoyancy
with the section centroid. The loads close: the shear force and the moment are 0.6 % of their maxima at the stern, where they should vanish.

## What to notice

- **A complex unknown.** The tank is one complex system, the weak form written once with complex coefficients (the damping zone), and
  the elevation of the animation is $\mathrm{Re}(\hat\eta e^{i\omega t})$: every instant is a combination of the real and the imaginary part
  that were solved.
- **The coupling closes through the force.** The ship's motion is not an input: it is the solution of the equation of motion from forces that the four water solves
  give, and the sea is changed by it (the radiated part). The reverse, the water's force on the ship, is in the equation.
- **The region variables.** The coordinates and normals of a region (`xh`, `nh`) have to be created once and reused for the solve and for every `fem.eval` read-back; asking
  the domain for the same region again gives a variable that `fem.eval` rejects with an error about shapes (gap, issue a5b5ab2).
- **The ship's rigid-body equation and the beam statics are plain numpy.** A 3 x 3 linear system and two cumulative sums along the ship have
  no jNO spelling in this tutorial; the loads they use all come from `jno.fem`.
- **Not modelled.** An elastic hull that deforms the wetted surface (two-way coupling, gaps d926237 and 638a751), viscous
  roll damping, forward speed, mean drift, oblique seas (they add sway, roll and yaw: three more radiation solves on the full tank), and the ship above the waterline.

**Reference.** The dispersion relation is that of linear water waves in finite depth; the Haskind relation and the energy
balance are derived from Green's identities as written above. The beam theory of the girder is the Euler–Bernoulli beam.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/ship_in_waves.py:code"
    ```
