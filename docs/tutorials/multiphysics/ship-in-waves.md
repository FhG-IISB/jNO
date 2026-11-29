# A ship in ocean waves

<span class="tutorial-tag">FEM</span> <span class="tutorial-tag">Coupling</span> [:material-download: `ship_in_waves.py`](ship_in_waves.py){ .tutorial-download download="ship_in_waves.py" }

A 60 m ship floats free in an ocean of 500 m by 500 m, in waves of 36 m length (a little more than half the ship's length) that meet the bow 40 degrees off the centre line. The sea is a three-dimensional tank of linear potential flow (`jno.fem`, quadratic elements, the whole tank, both sides of the ship) with the ship's wetted hull cut out of it. The hull scatters the wave, reflecting it on the weather side and leaving a shadow in its lee; the ship, held by nothing but the water, surges, sways, heaves, rolls, pitches and yaws, and the waves its own motion makes join the sea you see. The motion is not prescribed: it comes from the rigid-body equation of motion, with the hydrostatic stiffness of the hull, and the exciting force, the added mass and the damping from seven solves of the tank. Along the hull, the pressure and the inertia are summed into the shear force and the bending moment of the hull girder, and beam theory turns the moment into the stress in the deck.

![The sea surface in oblique waves as a lit three-dimensional surface, drawn over one wave period, with a 60 m ship floating in it. The waves travel towards the upper right and meet the ship's bow, at the left, 40 degrees off its centre line; the surface is coloured by elevation from -0.6 m (brown) to 0.6 m (teal). The ship rolls and pitches with the waves; around it the sea carries the wave the hull reflects on the weather side, the shadow behind it and the waves it radiates. The deck is coloured by its computed stress, red in tension and blue in compression, and the strip under the sea shows the same stress along the ship.](ship_in_waves.gif)

*The computed sea surface $\eta(x, y, t)$ around the ship over one wave period, a window of 170 m by 112 m of the computed sea. The surface is the sum of three parts the solves give: the incident wave, the wave the held hull scatters, and the waves the moving hull radiates. Heave and the three rotations are drawn 4 times larger than true (surge, sway, the lengths, beam, draft and freeboard are true). The hull above the water (topsides, deck, deckhouse, funnel) is drawn for orientation; the model sees only the wetted hull. The deck's colour is the computed deck stress $\sigma_{xx}$ at each station, red tension and blue compression; the strip shows the same stress (MPa) along the ship, bow at the left.*

![Two plan views of the whole computed sea, 500 m by 500 m, over one wave period, on the same brown-teal colour map. Left: the sea surface, the incident wave with the ship's reflection (the checker pattern, where the reflected wave crosses the incident one) and its shadow. Right: only what the ship adds, the scattered and radiated elevation on its own colour range: a reflected wave on the weather side that leaves to the lower right and crosses the incident wave, a quiet shadow in the lee to the upper right, and rings spreading from the hull. The ship is the dark shape at the centre; the arrow gives the direction of the incident wave.](ship_in_waves_added.gif)

*The whole computed sea (500 m by 500 m, 14 wave lengths across). Left: $\eta(x, y, t)$. Right: what the ship adds to it, $\eta_{scattered} + \eta_{radiated}$, with its own colour range of $\pm$0.4 m: the wave the held hull scatters plus the waves of its computed motion. The incident wave is exact and has no part in the right panel.*

## Does the ship change the sea?

It does, and the model has it in two ways: the hull is an obstacle in the water (the incident wave is diffracted: reflected on the weather side, shadowed in the lee) and it moves (the motion radiates waves). Both are in the pictures. An earlier version of this tutorial hid it. In head seas of 75 m wave length a slender hull 10 m wide barely disturbs the wave, and a picture of the total elevation shows the incident wave, which dominates. The wave here is 36 m long, so the hull is a real obstacle (its length is 1.7 wave lengths), the sea is oblique, so the reflection leaves to one side and the shadow falls to the other, and the right-hand panel shows the ship's contribution alone. In numbers: the ship adds waves of up to 0.45 m between 45 m and 100 m from it (the incident wave has amplitude 0.6 m), still 0.30 m between 100 and 200 m, and the held hull scatters as much power as 49.7 m of the incident crest carries (check 3). What the ship adds falls off with the distance as $1/\sqrt{r}$, and the damping zone at the rim only ever sees that outgoing part.

**Why this wave length and this heading.** The wave length and the angle were chosen from short scans on a smaller tank (clear to 100 m, the same hull and 15 elements per wave length; not part of the script). At 40 degrees off the bow the largest ship-added elevation between 45 m and 80 m from the ship, as a fraction of the incident amplitude, and the motions per metre of wave amplitude, were:

| wave length | ship-added elevation, largest | roll | pitch | heave |
|---|---|---|---|---|
| 30 m (0.5 L) | 0.88 | 0.34 deg/m | 0.40 deg/m | 0.07 m/m |
| 36 m (0.6 L) | 0.76 | 2.25 deg/m | 1.95 deg/m | 0.07 m/m |
| 45 m (0.75 L) | 0.51 | 11.5 deg/m | 4.6 deg/m | 0.26 m/m |
| 60 m (1.0 L) | 0.22 | 11.5 deg/m | 4.2 deg/m | 0.55 m/m |

Shorter waves let the hull disturb the sea more but hardly move the ship; longer ones move it, and the roll resonance of this hull (49 m wave length) sits between the last two rows, where an undamped ship rolls far too much to be believable (viscous roll damping is not in the model). 36 m keeps the strong scattering and still gives a motion that shows. At 36 m, a heading of 30 degrees gave a roll of 1.1 deg/m and a yaw of 0.10 deg/m, 40 degrees 2.3 and 0.41, and 45 degrees 3.0 and 0.63, with ship-added elevations of 0.62, 0.76 and 0.87 of the incident amplitude. 40 degrees keeps the wave plainly coming from ahead (so the pitch is strong and the hull is met bow first) while the reflection and the shadow already fall well apart and roll and yaw are excited; a steeper heading would only turn the picture towards beam seas.

## What is solved, and what is not

**Water.** Linear potential flow at the wave frequency $\omega$ (small waves, no viscosity, no breaking). With $\phi$ the velocity potential and $\psi = \phi_t$, the amplitude $\hat\psi(x, y, z)$ of $\psi = \mathrm{Re}(\hat\psi e^{i\omega t})$ is complex, and `jno.fem` solves for it directly (a complex unknown, one complex system). The elevation is $\eta = -\psi/g$, the pressure $p = -\rho\psi$. In the water $\Delta\hat\psi = 0$; on the free surface $\hat\psi_z = \omega^2\hat\psi/g$; on the hull $\hat\psi_n$ is the normal acceleration of the hull. The tank is 30 m deep, which for a wave of 36 m is deep water ($kh$ = 5.24), and $\omega^2 = g k\tanh kh$ gives $\omega$ = 1.3085 rad/s (period 4.80 s). The incident wave travels towards $(\cos\beta, \sin\beta)$ with $\beta$ = 40 degrees, $\hat\psi_{inc} \propto e^{-ik(x\cos\beta + y\sin\beta)}$. The ship's mirror symmetry is no help with oblique seas, so the tank is solved whole: both sides of the ship, 799483 complex unknowns.

**Outer boundary: a damping zone.** The sea is clear to 250 m from the ship in $x$ and $y$ (a square of 500 m), and what the ship sends out must leave. The free-surface condition gets a damping term, $\hat\psi_z = (\omega^2 - \nu^2 - 2i\omega\nu)\hat\psi/g$ (kinematic and dynamic conditions each lose $\nu$, a numerical beach), with $\nu$ rising quadratically from 0 to $\omega$ over 72 m (two wave lengths) at all four outer sides. The walls themselves carry no flux. The incident wave is not fed in at a wall: the solves are for the part of the field the ship adds, with the exact Airy wave subtracted, so the damping zone only ever sees outgoing waves, and the picture shows the computed sea inside the clear square only.

**Seven solves, one equation of motion.** With the hull held still, the incident wave is diffracted: the added field has $\hat\psi_n = -\partial_n\hat\psi_{inc}$ on the hull, and the pressure of the incident wave plus the diffracted one is the exciting force $F$. The hull moving with a unit surge, sway, heave, roll, pitch or yaw radiates a field with $\hat\psi_n = -\omega^2\,(\text{unit motion}\cdot n)$; its pressure on the hull is the force of that motion, $Q$ (a $6\times6$ matrix: $\omega^2$ times the added mass plus $i\omega$ times minus the damping). The ship is a rigid body of the mass of the water it displaces, with weight spread like the buoyancy along its length, the centre of gravity 1.4 m below the waterline, a roll radius of gyration of 0.3 beams, and no mooring:

$$\left(C - \omega^2 M - Q\right)\hat X = \hat F ,$$

with $C$ the hydrostatic stiffness (waterplane, centre of buoyancy and centre of gravity: heave, roll and pitch are restored; surge, sway and yaw are free), $M$ the mass matrix, and $\hat X$ the complex surge, sway, heave, roll, pitch and yaw. Each radiation field is multiplied by its computed amplitude and added to the sea: **the waves the hull radiates are the feedback of the ship's motion on the water, and they are in the picture.** In linear theory a free ship has no steady drift, so the unrestrained modes are well posed at the wave frequency.

**The hull girder.** The loads on the hull are three parts per metre of ship: the pressure (summed from the water's force at the hull nodes), the change of the hydrostatic pressure with heave and pitch, and the inertia of the ship's own mass. Their sum is zero in total (that is the equation of motion), and the shear force $V(x)$ and the bending moment $M(x)$ follow by integrating from the bow. The deck stress is beam theory on an assumed box section of the hull: deck and bottom plating 20 mm, sides 12 mm, 3 m of freeboard, $\sigma = -M\,(z - z_{na})/I$ with $M$ positive when the ship sags. Only the vertical bending is read; the horizontal bending and the torsion that oblique seas add are not.

**Not in the model.** The elastic hull does not feed back into the water: the hull is rigid for the water, and the stress is read from the rigid-body loads. Two-way fluid-structure coupling of a deforming hull with a moving free surface is not supported in jNO yet (gaps d926237 and 638a751). Also left out: viscosity (so no viscous roll damping, and a roll resonance that is limited by radiation alone), nonlinear waves and the second-order drift force, forward speed, the part of the ship above the waterline in the water's equations (it is wall-sided at the waterline), and a mooring.

## Result

The wave has amplitude 0.6 m and wave length 36 m, and meets the bow 40 degrees off. The hull is 60 m long, 11 m wide and 4 m deep (draft), displacing 2164 m³ of water; its metacentric height is 1.68 m. In the wave it moves with amplitudes of 0.04 m in surge, 0.05 m in sway, 0.04 m in heave, 1.35 degrees in roll, 1.17 degrees in pitch and 0.24 degrees in yaw: at this short wave length the ship hardly heaves, and mostly rolls and pitches. The held hull scatters 337 kW of wave power, as much as 49.7 m of the incident crest carries; the free ship adds 334 kW. Roll added inertia and damping are 5163 t m² and 2680 kN m s. The largest bending moment, 2411 kN m, gives a deck stress of 1.4 MPa. The tank has 799483 complex unknowns (quadratic elements on 473903 tetrahedra).

![The hull girder from the side at the two extreme instants of the cycle, sagging (a trough amidships) and hogging (a crest amidships), at true scale with the computed motion. The hull's side view is coloured by the axial stress in the box section from beam theory, from -1.4 MPa (blue, compression) to 1.4 MPa (red, tension): the deck is in compression and the bottom in tension when the ship sags, the other way round when it hogs. The line is the computed sea surface along the centre line.](ship_in_waves_girder.png)

*Axial stress of the hull girder (MPa) at the instants of largest sagging and hogging moment. The wave surface along the centre line is the computed one; the ship's heave and pitch are true, the stress varies linearly over the depth of the section.*

## The script

The ship's plan and section are in the first lines of the script: the waterplane is extruded down and cut by a rounded section with `jno.shape` (`&` is the intersection), and the section is symmetric, the whole hull.

```python
# ---- the hull: the waterplane (bow at -x, blunt stern) extruded down and cut by a section with rounded bilges
xs = np.linspace(-L / 2, L / 2, 41)
s = (xs + L / 2) / L
half_beam = B / 2 * np.minimum(np.clip(s / 0.35, 0, 1) ** 0.6, 0.45 + 0.55 * np.clip((1 - s) / 0.1, 0, 1) ** 0.7)
hbp = lambda x: np.interp(x, xs, half_beam)  # half beam at the waterline
side = [(x, h) for x, h in zip(xs, half_beam) if h > 0]
plan = [(xs[0], 0.0)] + [(x, -h) for x, h in side] + [(x, h) for x, h in side[::-1]]
arc = np.linspace(-np.pi / 2, 0, 7)[1:]
right = [(B / 2 - RB, -T)] + [(B / 2 - RB + RB * np.cos(t), -T + RB + RB * np.sin(t)) for t in arc] + [(B / 2, 0.0)]
section = [(-y, z) for y, z in right[::-1]] + right
hull = jno.shape.polygon(plan).extrude(T + 1).translate((0, 0, -T))
hull &= jno.shape.polygon(section).extrude(L + 4).rotate((0, 0, 0), (1, 1, 1), 2 * np.pi / 3).translate((-L / 2 - 2, 0, 0))
```

The sea is a box of water minus the hull, meshed with sizes graded with the distance from the hull (1.5 m at the hull, 15 elements per wave length on the surface, coarser in the damping zone and with depth); the wetted hull and the free surface are tagged. `ocean` makes the whole tank for a given size of clear sea and damping zone, so the same hull can be put in a smaller tank for the frequency scan.

```python
# ---- the sea: a box of water minus the hull, meshed finer at the hull, the clear sea and the damping zone around it
def regions(
    dom, wall, xc, spw
):  # the coordinates (and normals) of the tank's regions, made once: every read-back must use the same ones
    ax = lambda name: dom.variable(name, split=True)[:3]
    return SimpleNamespace(
        dom=dom, xc=xc, spw=spw, inside=ax("interior"), surf=ax("surf"), wall=ax(wall), n=dom.variable(wall, normals=True)
    )


def ocean(xc, spw):
    """Water to |x|, |y| = xc plus a damping zone spw wide, the hull cut out."""
    near = lambda x, y, z: np.hypot(np.hypot(max(abs(x) - L / 2, 0), max(abs(y) - B / 2, 0)), max(-T - z, 0))
    size = lambda x, y, z: min(
        (min(1.5 + 0.25 * near(x, y, z), LAM / 15) + 0.025 * max(abs(x) - xc, abs(y) - xc, 0)) * SCALE + 0.3 * abs(z), 15.0
    )  # 1.5 m at the hull, 15 elements per wave length on the surface
    dom = (jno.shape.box(-xc - spw, -xc - spw, -H, xc + spw, xc + spw, 0) - hull).sized(size).domain()
    dom.tag("hull", lambda x, y, z: (np.abs(x) <= L / 2 + 1e-6) & (z >= -T - 1e-6) & (np.abs(y) <= hbp(x) + 1e-6))
    dom.tag("surf", lambda x, y, z: z > -1e-9)  # the free surface, the hull's waterline included
    return regions(dom, "hull", xc, spw)
```

### The water

```python
# ---- the water: psi = phi_t as a complex amplitude (e^{i w t}); eta = -psi / g, pressure p = -rho psi
def wavenumber(w):  # the dispersion relation solved for k by fixed-point iteration
    k = w**2 / G
    for _ in range(80):
        k = w**2 / (G * np.tanh(k * H))
    return k


cosh_ratio = lambda z, k: jno.np.cosh(k * (z + H)) / np.cosh(k * H)
sinh_ratio = lambda z, k: jno.np.sinh(k * (z + H)) / np.cosh(k * H)
psi_inc = lambda x, y, z, k=K, beta=BETA: (
    -G * A_W * cosh_ratio(z, k) * jno.np.exp(-1j * k * (x * np.cos(beta) + y * np.sin(beta)))
)
dpsi_inc = lambda x, y, z, n, k=K, beta=BETA: (
    -G
    * A_W
    * k
    * jno.np.exp(-1j * k * (x * np.cos(beta) + y * np.sin(beta)))
    * (-1j * cosh_ratio(z, k) * (np.cos(beta) * n[..., 0:1] + np.sin(beta) * n[..., 1:2]) + sinh_ratio(z, k) * n[..., 2:3])
)
MODES = ("surge", "sway", "heave", "roll", "pitch", "yaw")
motion = lambda j, x, y, z, n: [
    n[..., 0:1],
    n[..., 1:2],
    n[..., 2:3],
    y * n[..., 2:3] - (z - ZG) * n[..., 1:2],
    (x - XG) * n[..., 2:3] - (z - ZG) * n[..., 0:1],
    (x - XG) * n[..., 1:2] - y * n[..., 0:1],
][j]  # the normal velocity of the unit motion j of the hull about its centre of gravity
lu = jno.solve.lu(backend="pardiso")
```

```python
def tank(r, flux, w=W, strength=1.0):
    """Laplace for psi in the tank, the free surface with a damping zone, and psi_n = flux on the wall (hull or wavemaker)."""
    psi = r.dom.unknown.scalar(order=2)  # quadratic elements: the phase error of a wave goes with (k h)^4
    v = psi.test()
    at = lambda f, c: f.bind(x=c[0], y=c[1], z=c[2])
    nu = (
        strength
        * w
        * jno.np.maximum(jno.np.maximum(jno.np.abs(r.surf[0]), jno.np.abs(r.surf[1])) - r.xc, 0) ** 2
        / r.spw**2
    )
    grad = lambda f: jno.np.jacobian(at(f, r.inside), list(r.inside))
    fem = jno.fem(
        [
            jno.np.inner(grad(psi), grad(v)),  # Laplace
            -(w**2 - nu**2 - 2j * w * nu) / G * at(psi, r.surf) * at(v, r.surf),  # psi_z = (w^2 - nu^2 - 2i w nu) psi / g
            -flux(*r.wall, r.n) * at(v, r.wall),
        ]
    )
    state = np.asarray(fem.solve(linear=lu))
    tick()
    return SimpleNamespace(fem=fem, psi=psi, v=v, state=state, r=r)
```

`tank` is the whole water problem. The first term is Laplace, the second the free surface with the damping zone (complex coefficient), the third the flux through the hull. The same function, with a different flux, gives the diffraction and the six radiation problems. It returns the finite-element object, the unknown and the test function, the solved state and the regions it was built on.

### Check 1: a free wave runs at the dispersion relation's speed

```python
# ---- check 1: a wave maker at one end of an empty strip of the tank sends an Airy wave through it
strip = jno.shape.box(-100.0, 0, -H, 100.0 + SPW, 20, 0).sized(lambda x, y, z: min(LAM / 15 + 0.3 * abs(z), 15.0)).domain()
strip.tag("surf", lambda x, y, z: z > -1e-9)
strip.tag("maker", lambda x, y, z: x < -100.0 + 1e-6)
free = tank(regions(strip, "maker", 100.0, SPW), lambda x, y, z, n: dpsi_inc(x, y, z, n, beta=0.0))
at_s = np.asarray(free.fem.field_points[0])
line = np.where((at_s[:, 2] > -1e-9) & (at_s[:, 1] < 1e-9) & (at_s[:, 0] < 100.0))[0]
line = line[np.argsort(at_s[line, 0])]
k_fe = -np.polyfit(at_s[line, 0], np.unwrap(np.angle(free.state[line])), 1)[0]
amp = np.abs(free.state[line]) / G
print(
    f"free wave: k = {k_fe:.6f} against {K:.6f} (speed {W / k_fe:.3f} against {W / K:.3f} m/s), amplitude {amp.min():.4f} to {amp.max():.4f} m"
)
assert abs(k_fe / K - 1) < 3e-3 and np.ptp(amp) < 0.05 * A_W  # the amplitude ripple is the damping zone's reflection
```

An empty strip of the tank, 20 m wide, has a wave maker with the exact Airy flux at one end and the damping zone at the other. The phase of the field along the strip advances at $k$ = 0.174302 per metre against $0.174533$ from $\omega^2 = g k\tanh kh$ (a relative error of $1.3\times10^{-3}$ with quadratic elements of 2.4 m at the surface). The amplitude varies between 0.5955 and 0.6012 m: the damping zone returns a few per cent of the wave's amplitude, which shows as that ripple.

### The seven solves and the forces

```python
sea = ocean(XC, SPW)
xh, yh, zh = sea.wall
xf, yf, zf = sea.surf
nh = sea.n  # pointing out of the water, into the hull
at = lambda f, x, y, z: f.bind(x=x, y=y, z=z)
rows = lambda sol, f: np.asarray(
    sol.fem.eval(f * at(sol.v, xh, yh, zh), sol.state)
)  # int f v dS on the hull, for every test function v
force = lambda sol, j, extra=lambda x, y, z: 0.0: (
    np.sum(  # the force in mode j on the ship from p = -rho psi, psi = extra + the solved field
        sol.fem.eval(
            -RHO
            * (extra(*sol.r.wall) + at(sol.psi, *sol.r.wall))
            * motion(j, *sol.r.wall, sol.r.n)
            * at(sol.v, *sol.r.wall),
            sol.state,
        )
    )
)
```

```python
def hydrodynamics(w, r=sea, modes=range(6), strength=1.0):
    """The wave on the hull held still (diffraction), then unit motion in each of the `modes` (radiation), at frequency w."""
    k = wavenumber(w)
    solves = {"diffraction": tank(r, lambda x, y, z, n: -dpsi_inc(x, y, z, n, k), w, strength)}
    for j in modes:
        solves[j] = tank(r, lambda x, y, z, n, j=j: -(w**2) * motion(j, x, y, z, n), w, strength)
    F = np.array(
        [force(solves["diffraction"], j, lambda x, y, z: psi_inc(x, y, z, k)) for j in range(6)]
    )  # the wave's force on the held hull
    Q = np.array(
        [[force(solves[i], j) if i in modes else 0.0 for i in range(6)] for j in range(6)]
    )  # force in mode j of unit motion i: w^2 A - i w B
    return SimpleNamespace(w=w, solves=solves, F=F, Q=Q)
```

```python
# ---- the six radiation solves and the diffraction solve, and the forces they give
hd = hydrodynamics(W)
dif = hd.solves["diffraction"]
pts = np.asarray(dif.fem.field_points[0])
print(
    f"tank: {len(pts)} complex unknowns (quadratic elements on {len(sea.dom.mesh_connectivity['tetrahedra'])} tetrahedra)"
)

# ---- hydrostatics from the wetted surface: the rows of n_z integrate functions of x, y, z over the waterplane and the volume
rows_z = rows(dif, nh[..., 2:3]).real  # n_z weights at the hull nodes
A_WP, S_WP, I_L, I_T = (np.sum(f * rows_z) for f in (1.0, pts[:, 0] - XG, (pts[:, 0] - XG) ** 2, pts[:, 1] ** 2))
V_S, VZ = (-np.sum(pts[:, 2] ** a * rows_z / a) for a in (1, 2))  # volume and its first moment about the waterline
print(
    f"hull: volume {V_S:.0f} m^3 against {VOL:.0f} from the sections, waterplane {A_WP:.0f} m^2, "
    f"centre of buoyancy {VZ / V_S:.2f} m, waterplane inertia about the centre line {I_T:.0f} m^4 against {IT_PLAN:.0f} from the plan"
)
assert abs(V_S / VOL - 1) < 0.01 and abs(I_T / IT_PLAN - 1) < 0.01
```

`force` is the force on the whole ship in a mode (surge, sway, heave, roll, pitch, yaw) from the pressure of a solved field, read at the hull nodes with `fem.eval`; `hydrodynamics` does the diffraction solve and one radiation solve per mode at a frequency, and returns the exciting force and the force matrix. The volume from the surface integral of the wetted hull ($V = -\oint z\,n_z\,dS$) is 2164 m³ against 2167 m³ from the section areas, and the waterplane's second moment about the centre line, which sets the roll stiffness, is 4827 m⁴ against 4828 m⁴ from the plan: that checks the hull mesh and the normals.

### The ship and the checks

```python
# ---- the rigid ship: (C - w^2 M - Q) X = F, six modes about the centre of mass, no mooring
mass = RHO * V_S
pitch_inertia = RHO * np.trapezoid(area(xq) * (xq - XG) ** 2, xq)  # the weight is spread like the buoyancy
M = np.diag([mass, mass, mass, mass * KXX**2, pitch_inertia, pitch_inertia])
C = np.zeros((6, 6))  # hydrostatic stiffness: only heave, roll and pitch are restored (surge, sway, yaw are free)
C[2, 2] = RHO * G * A_WP
C[2, 4] = C[4, 2] = RHO * G * S_WP
C[3, 3] = RHO * G * (I_T + VZ - V_S * ZG)  # waterplane + (centre of buoyancy - centre of gravity) V
C[4, 4] = RHO * G * (I_L + VZ - V_S * ZG)
X = np.linalg.solve(C - W**2 * M - hd.Q, hd.F)
GM = C[3, 3] / (RHO * G * V_S)
print(
    f"metacentric height {GM:.2f} m; added mass and damping in roll {hd.Q[3, 3].real / W**2:.0f} t m^2, {-hd.Q[3, 3].imag / W:.0f} kN m s"
)
print(
    "motion per wave amplitude: "
    + ", ".join(f"{n} {abs(X[j]) * (np.degrees(1) if j in (3, 4, 5) else 1):.2f}" for j, n in enumerate(MODES))
    + f" (m, degrees) for a wave of amplitude {A_W} m"
)
```

The restoring stiffness in roll, $C_{44} = \rho g\,(I_T + V(z_B - z_G))$, gives a metacentric height of 1.68 m.

```python
# ---- check 2, Haskind: the exciting force from the radiation potentials and the incident wave alone, no diffraction solve
dpsi_rows = rows(dif, dpsi_inc(xh, yh, zh, nh))  # int dpsi_inc/dn v dS
F_haskind = np.array(
    [
        np.sum(rows(dif, -RHO * psi_inc(xh, yh, zh) * motion(j, xh, yh, zh, nh)))
        - RHO / W**2 * np.sum(hd.solves[j].state * dpsi_rows)
        for j in range(6)
    ]
)
haskind = np.abs(F_haskind - hd.F).max() / np.abs(hd.F).max()
reciprocity = np.abs(hd.Q - hd.Q.T).max() / np.abs(hd.Q).max()
print(
    f"Haskind: exciting force from the radiation fields differs by {haskind:.1e}; added mass and damping matrices symmetric to {reciprocity:.1e}"
)
assert haskind < 1e-6 and reciprocity < 1e-6
```

**Check 2, Haskind.** The exciting force on a fixed hull can be computed from the radiation fields and the incident wave alone (Green's second identity between the two, valid when both are outgoing), $F_k = -\rho\!\int\hat\psi_{inc}\,(m_k\!\cdot\! n)\,dS + (\rho/\omega^2)\!\int\hat\psi_k\,\hat\psi_{inc,n}\,dS$, here for all six modes in the oblique wave. The force from this expression and the force from the diffraction solve agree to $4.3\times10^{-15}$, and the added mass and damping matrices are symmetric to $7.9\times10^{-16}$. These are exact consequences of linear theory, but they hold to rounding because the discretised tank operator is symmetric: they test the bookkeeping (signs, normals, the force integrals), not the radiation condition. That is checks 3 and 4.

```python
# ---- check 3, energy: the power the ship adds to the sea leaves through the damping zone (hull integral against surface integral)
nu_zone = lambda x, y: W * jno.np.maximum(jno.np.maximum(jno.np.abs(x), jno.np.abs(y)) - XC, 0) ** 2 / SPW**2
c_g = 0.5 * W / K * (1 + 2 * K * H / np.sinh(2 * K * H))
P_wave = 0.5 * RHO * G * A_W**2 * c_g  # the incident wave's power per metre of crest
zone_rows = lambda state: np.asarray(dif.fem.eval(nu_zone(xf, yf) * at(dif.psi, xf, yf, zf) * at(dif.v, xf, yf, zf), state))
for name, coef in (("held hull", np.zeros(6)), ("free ship", X)):
    state = dif.state + sum(c * hd.solves[j].state for j, c in enumerate(coef))  # scattered + radiated psi
    g_rows = rows(dif, -dpsi_inc(xh, yh, zh, nh)) + sum(
        c * rows(dif, -(W**2) * motion(j, xh, yh, zh, nh)) for j, c in enumerate(coef)
    )
    p_hull, p_zone = (
        np.vdot(state, g_rows),
        np.vdot(state, 2 * W / G * zone_rows(state)),
    )  # int psi_n^* psi dS and int 2 w nu |psi|^2 / g dS
    P_hull, P_abs = RHO / (2 * W) * p_hull.imag, RHO / (2 * W) * p_zone.real  # kW
    print(
        f"energy, {name}: the hull gives the sea {P_hull:.1f} kW, the damping zone absorbs {P_abs:.1f} kW: as much as {P_hull / P_wave:.1f} m of the incident crest carries"
    )
    assert abs(P_hull / P_abs - 1) < 1e-6 and P_abs > 0

# ---- check 4, the damping zone is a radiation condition: 1.5 times as strong, the exciting force changes by
dif_b = tank(sea, lambda x, y, z, n: -dpsi_inc(x, y, z, n), strength=1.5)
F_b = np.array([force(dif_b, j, psi_inc) for j in range(6)])
reflection = np.abs(F_b - hd.F).max() / np.abs(hd.F).max()
print(f"damping zone 1.5 times stronger: exciting force changes by {reflection:.1e}")
assert reflection < 0.02
```

**Check 3, the energy flux balance** (the form of the optical theorem for this solve). Over a period the incident wave gives no energy to the fixed hull; what the hull adds to the sea leaves through the damping zone. The power from the hull integral, $\mathrm{Im}\oint\hat\psi^*_s\,\hat\psi_{s,n}\,dS\,\rho/2\omega$, and the power the damping zone absorbs, the surface integral of $2\omega\nu|\hat\psi_s|^2/g$, are equal to rounding, for the held hull (337 kW, as much as 49.7 m of the incident crest carries) and for the free ship, scattered and radiated field together (334 kW), now over the whole tank. This check says that no energy leaves the tank any other way, and that the damping zone absorbs (it is positive).

**Check 4, the damping zone is a radiation condition.** A zone 1.5 times as strong changes the exciting force by 0.037 %: what comes back from the zone is small.

### Check 5: the roll resonance

```python
# ---- check 5, the roll resonance: the frequency scanned on a smaller sea, the peak of the roll against the natural frequency
sea_s = ocean(80.0, SPW)
anti = [1, 3, 5]  # sway, roll, yaw: the modes the hull's mirror symmetry decouples from surge, heave and pitch
coupling = np.abs(hd.Q[np.ix_([0, 2, 4], anti)]).max() / np.abs(hd.Q).max()
print(f"surge, heave and pitch against sway, roll and yaw: coupling {coupling:.1e} of the largest entry")
ws = np.linspace(0.97, 1.27, 9)
roll, a_roll = [], []
for w in ws:
    hs = hydrodynamics(w, sea_s, anti)
    roll.append(abs(np.linalg.solve((C - w**2 * M - hs.Q)[np.ix_(anti, anti)], hs.F[anti])[1]))
    a_roll.append(hs.Q[3, 3].real / w**2)
roll, a_roll = np.array(roll), np.array(a_roll)
net = C[3, 3] - ws**2 * (M[3, 3] + a_roll)  # restoring minus inertia, added inertia included: zero at the natural frequency
w_nat = np.interp(0.0, net[::-1], ws[::-1])  # the zero of `net`, linearly between the scan points
i = int(roll.argmax())  # the largest roll of the scan
w_peak = ws[i] - 0.5 * (ws[1] - ws[0]) * (roll[i + 1] - roll[i - 1]) / (
    roll[i + 1] - 2 * roll[i] + roll[i - 1]
)  # vertex of the parabola through the peak
print(
    f"roll: natural frequency {w_nat:.3f} rad/s ({2 * np.pi / w_nat:.2f} s) from the hydrostatics and the added inertia, resonance of the scan at {w_peak:.3f} rad/s"
)
assert 0 < i < len(ws) - 1 and abs(w_peak / w_nat - 1) < 0.05
```

Oblique seas bring roll, which has a natural frequency of its own, and that is a check that holds only here. The hull's mirror symmetry decouples sway, roll and yaw from surge, heave and pitch (the coupling in the force matrix is $7.8\times10^{-4}$ of its largest entry), so the frequency scan solves only the diffraction and those three radiation problems, at 9 frequencies from 0.97 to 1.27 rad/s, in a smaller sea (clear to 80 m, the same mesh). The roll's natural frequency follows from the computed hydrostatics and the added inertia of the same scan, where $C_{44} = \omega^2(M_{44} + A_{44}(\omega))$: 1.095 rad/s, a period of 5.74 s. The roll response of the scan peaks at 1.090 rad/s (the vertex of a parabola through the three largest points): 0.5 % apart, and within the 5 % the script asserts. The wave of the animation, 1.31 rad/s, is above the resonance, which is why the roll stays at 1.35 degrees. The peak is only radiation-limited, as there is no viscous roll damping in the model, so it is a check of the frequency, not of the amplitude.

### The hull girder

```python
# ---- the hull girder: shear force and bending moment along the ship from the pressure on the hull, the hydrostatics and the inertia
FB, T_DECK, T_SIDE = 3.0, 0.020, 0.012  # freeboard, deck and bottom plating, side plating (m): an assumed box section
ZREF = (FB - T) / 2  # its neutral axis
parts = [(dif, 1.0, psi_inc(xh, yh, zh))] + [(hd.solves[j], X[j], 0.0) for j in range(6)]
nodal = (
    lambda k: sum(  # the pressure's force component k at every hull node, for the whole motion
        c
        * np.asarray(
            sol.fem.eval(-RHO * (e + at(sol.psi, xh, yh, zh)) * nh[..., k : k + 1] * at(sol.v, xh, yh, zh), sol.state)
        )
        for sol, c, e in parts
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
    X[2] + (xi - XG) * X[4]
)  # inertia and the hydrostatic change of a heaving, pitching hull
tilt = m_line * G * X[4]  # the weight and the buoyancy, tilted against each other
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
print(
    f"hull girder: bending moment {abs(moment).max():.0f} kN m at x = {xst[np.abs(moment).argmax()]:.1f} m, deck stress {abs(sigma_deck).max():.1f} MPa; the loads close at the stern to {closure:.1%}"
)
assert closure < 0.1
```

The nodal pressure loads left of a station, plus the integrals of the hydrostatic and inertia loads on a fine grid in $x$, give the shear force and the bending moment at 121 stations. The moment is the moment about the section's neutral axis; the horizontal pressure forces enter with their height above it, and the tilt of the weight against the buoyancy with the section centroid. The loads close: the shear force and the moment are 1.0 % of their maxima at the stern, where they should vanish. Sway, roll and yaw do not enter the vertical bending of the mirror-symmetric hull, but their pressures are in the sums.

## What to notice

- **A complex unknown.** The tank is one complex system, the weak form written once with complex coefficients (the damping zone), and the elevation of the animation is $\mathrm{Re}(\hat\eta e^{i\omega t})$: every instant is a combination of the real and the imaginary part that were solved.
- **The coupling closes through the force.** The ship's motion is not an input: it is the solution of the equation of motion from forces that the seven water solves give, and the sea is changed by it (the radiated part). The reverse, the water's force on the ship, is in the equation.
- **What the ship adds is large, and the sum hides it.** In the right panel of the second animation the ship's waves reach three quarters of the incident amplitude between 45 m and 100 m from the hull; in the left panel they are the checker pattern and the faded lane behind the ship, and the rest is the incident wave.
- **The region variables.** The coordinates and normals of a region (`xh`, `nh`) have to be created once and reused for the solve and for every `fem.eval` read-back; asking the domain for the same region again gives a variable that `fem.eval` rejects with an error about shapes (gap, issue a5b5ab2).
- **The ship's rigid-body equation and the beam statics are plain numpy.** A 6 x 6 linear system and two cumulative sums along the ship have no jNO spelling in this tutorial; the loads they use all come from `jno.fem`.
- **Not modelled.** An elastic hull that deforms the wetted surface (two-way coupling, gaps d926237 and 638a751), viscous roll damping, forward speed, mean drift, and the ship above the waterline.

**Reference.** The dispersion relation is that of linear water waves in finite depth; the Haskind relation and the energy balance are derived from Green's identities as written above. The beam theory of the girder is the Euler–Bernoulli beam.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/ship_in_waves.py:code"
    ```
