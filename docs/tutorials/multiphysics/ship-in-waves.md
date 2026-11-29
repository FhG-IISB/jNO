# A ship in ocean waves

<span class="tutorial-tag">FEM</span> <span class="tutorial-tag">Coupling</span> [:material-download: `ship_in_waves.py`](ship_in_waves.py){ .tutorial-download download="ship_in_waves.py" }

A cargo ship of 100 m, with a flared bow, a forecastle, four bulkheads and a deckhouse with a funnel, floats in a
wave of its own length. The sea is a two-dimensional wave tank of linear potential flow (`jno.fem`); the ship is a
plane-stress hull girder of steel plating (`jno.fem`), free in space. The wetted hull is part of the tank's boundary,
and the water's pressure on it, hydrostatic and dynamic, is the load of the girder. As the wave passes, the ship
hogs (crest amidships) and sags (trough amidships), and the stress in deck and keel swings between tension and
compression.

![A cargo ship in a wave of its own length, drawn over one wave period: the sea in blue with the computed free surface, the ship's steel coloured by the axial stress sigma xx in MPa from -8 to 8, blue for compression and red for tension. The deck and the keel swing between the two as the ship hogs and sags. The picture shows the wave at true height and the bending of the hull magnified by 100.](ship_in_waves.gif)

*Computed free surface and axial stress $\sigma_{xx}$ (MPa) of the hull over one wave period. The wave elevation is
drawn at true scale (factor 1). The hull's rigid heave and pitch are true; its bending, which is a few centimetres, is
magnified by 100. The colours saturate at the 97th percentile of the stress, so the few points where plates
meet at a corner clip.*

## What is solved, and how the two halves are coupled

The coupling is **one-way**: the water loads the ship, and the ship does not feed back into the water except through
the rigid motion of its hull (heave and pitch, found from the water's own forces; below). The bending of the hull,
a few centimetres, changes the wetted surface by less than the mesh resolves, so it is left out of the water.

**Water.** Linear potential flow at the wave frequency: the velocity potential $\phi$ has $\psi = \phi_t = P_c\cos\omega t +
P_s\sin\omega t$, two real fields. Each satisfies $\Delta\psi = 0$ in the tank, the free-surface condition
$\psi_z = (\omega^2/g)\,\psi$ on the top, and $\psi_n = -\omega^2\,\mathbf{d}\cdot\mathbf{n}$ on the hull for a hull
displacement $\mathbf{d}$. The tank is a wave length of 150 m to each side of the ship. On the left end the incident Airy wave
comes in and whatever comes back leaves again (a radiation condition that couples the cosine and sine fields); on
the right end the wave leaves. The surface elevation is $\eta = -\psi/g$ and the pressure on the hull is
$p = -\rho\psi$ (hydrostatic plus $-\rho\phi_t$; the hydrostatic part of the *change* is the restoring force below).

**Ship.** Plane-stress steel ($E = 210$ GPa, $\nu = 0.3$) in the form of its plating, 0.6 m thick, round compartments
that four bulkheads and the decks divide. The load on its wetted face is the water's pressure, $\sigma\mathbf{n} = -p\,\mathbf{n}$.
The ship is free in space. It is held in quasi-static equilibrium by the steel's own inertia (the hull's rigid
motion times the mass density of the steel, the displaced mass spread over the steel), by the change of the
hydrostatic pressure with that motion, and by uniform soft springs ($\kappa = 0.05$ kN/m$^3$) that carry what is left. For a body
in equilibrium that leftover is zero, so the springs are a numerical anchor and the page checks that they carry nothing
vertically (check 4).

**Why the frequency domain.** The natural statement is in time: $\psi_{tt}/g$ on the free surface and nothing but
Laplace inside. A time derivative on a boundary term alone is not accepted by a transient `jno.fem`
(filed as a gap, see below), so the wave is solved at its frequency instead. For a linear problem at one
frequency that is exact: every instant of the animation is the linear combination
$c\cos\theta + s\sin\theta$ of the two solved fields.

## Result

The wave has amplitude 2.5 m and wave length 100 m in 60 m of water, so $\omega = 0.785$ rad/s (period 8.0 s,
speed 12.49 m/s from $\omega^2 = g k \tanh kh$). A fixed 100 m hull in a wave of its own length is a strong
reflector: it reflects 0.887 of the wave's amplitude and transmits 0.460 ($R^2 + T^2 = 0.9987$, as energy
conservation requires), so the wave upstream is nearly standing. The hull heaves by 0.22 m and pitches by 2.82
degrees. The midship section carries a bending moment of 5202 kN m per metre of width, hogging at one end of the cycle and
sagging half a period later, which is 41 % of the 12 736 kN m that the same wave would impose on a long box barge
without any diffraction. The axial stress reaches 15.9 MPa at the nodes (the colours of the picture clip at 8 MPa).
The ship has 87 896 degrees of freedom, the water 15 830 (P1 elements, 0.5 m at the surface and the hull).

## The script

The ship's outline and the two domains (the steel and the sea around the hull; the wetted hull is tagged `wet` on the
steel and `hull` on the sea by the same geometric test) are at the top of the script; here are the pieces.

### The water

```python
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
```

The two components share the Laplace and free-surface terms; the left end couples them (a Sommerfeld radiation condition that also carries the incident wave), the right end is the radiation condition. The hull's term
is the prescribed normal motion of rigid surge, heave and pitch.

### The ship

```python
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
```

The weak form is the elasticity energy plus the soft springs; the wet face's load enters through the coupling below.
The projection term makes $\sigma_{xx}$ a P1 field. The `pull` helper is a hat-shaped window of 4 m width, centred
amidships, that turns the stress into the force (`lever = 1`) or the bending moment (`lever = z - z_ref`) of the
section, so no cut line has to be found in the mesh.

### Check 1: a free wave runs at the dispersion relation's speed

```python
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
```

Before the ship goes in, the tank alone carries a free wave. Its phase advances at $k$ = 0.062771 per metre against
$0.062832$ from $\omega^2 = g k\tanh kh$ (relative error $9.7\times10^{-4}$ with linear elements of 0.5 m at the surface),
and its amplitude varies between 2.4975 and 2.4989 m.

### Check 2: the bending moment of a barge against beam theory

```python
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
```

**Beam theory.** A free beam of length $L$ carries the net upward line load $q(x) = q_0\cos kx$, $k = 2\pi/L$,
which integrates to zero over the beam, so the beam is in equilibrium. The shear force is
$V(x) = \int_{-L/2}^{x} q\,dx' = (q_0/k)\sin kx$ (it vanishes at both free ends), and the bending moment, positive when
sagging, is $M(x) = \int_{-L/2}^{x} V\,dx' = -(q_0/k^2)(1 + \cos kx)$, which also vanishes at both ends. Amidships
$M(0) = -2q_0/k^2 = -q_0L^2/(2\pi^2)$: a hogging moment of $q_0L^2/(2\pi^2)$, as it must be for a crest amidships. Here
$q_0 = \rho g a$, because in a wave long compared with the draft the pressure under the hull is the hydrostatic
pressure of the elevation. The pressure on the two end faces gives a net pull $N = q_0 D$ at the depth $D/2$ of the
draft $D$, which is off the neutral axis by $z_{na} + D/2$ and so subtracts $q_0 D (z_{na} + D/2)$ from the moment.

The barge here is a hollow box 100 m long, with a 6 m draft, 5 m above the water and 0.6 m plating. The stresses of the
girder give $M$ = 12 342 kN m/m at the section amidships against 12 358 from beam theory (ratio 0.9987), and the
axial force 149.5 against 150.8 kN/m. The script asserts both within 3 %. The same `girder` function, with the
barge's wet face loaded by $q_0\cos kx$, produces the numbers.

### The floating ship

```python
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
```

The water is solved three times: with the wave on the hull held still, and with unit heave and unit pitch of the hull and no
wave. The force of each on the hull (summed from the nodal pressure rows) gives the wave force $Q_{wave}$ and the radiation
matrix $Q_{rad}$; the hydrostatic stiffness $C$ and the mass $M$ complete the equation of motion
$(C - \omega^2 M - Q_{rad})\,a = Q_{wave}$ for heave and pitch. Surge is held by the springs: a fixed ship in a standing wave
feels a horizontal force of 253 kN/m that a ship at sea would carry by its mooring or its way through the water,
and that this model does not.

### The coupled run

```python
# ---- the water and the ship, coupled: the pressure on the moving hull loads the ship, one way
water, (Pc, vc), (Ps, vs) = waves(sea_d, a=amp)
frame = girder(ship_d, a=amp)
(wc, uc), (ws, us) = frame.disp
core = jno.core([water, frame.fem] + [frame.traction(w) + p(P) * frame.n for w, P in ((wc, Pc), (ws, Ps))])
state_w, state_s = (np.asarray(s) for s in core.solve(coupling=jno.solve.coupling()))
```

`jno.core` solves the two problems with `jno.solve.coupling()`. The condition on the ship's wet face,
`traction(w) + p(P) * n`, is the ship's own load condition; the water is probed for its pressure, and the mortar transfer
between the two meshes conserves the force.

### Checks 3 and 4: the waves and the equilibrium

```python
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
```

```python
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
```

The reflected and transmitted waves are fitted on both sides of the ship, away from the hull; the power balance
$R^2 + T^2 = 1$ holds to $1.3\times10^{-3}$. The free ship is in equilibrium: the springs carry $1.8\times10^{-2}$ kN/m
vertically against the wave's 582 kN/m, and the hull's equation of motion holds in the coupled solution to $4\times10^{-14}$ relative.
Both parts of the solution are balanced, so every instant of the cycle is.

### The moment amidships

```python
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
```

## What to notice

- **One mesh, two roles for the hull.** The wetted hull is a tag on both meshes, defined by the same geometric test,
  because the tag name of a boundary point of a hollow body is that of the nearest outline edge, which for the
  cavity's points is the wrong one.
- **Pressure is a field of the water, used as a boundary term of the ship.** The coupling reads the water's
  `fem_symbols` fields (P1); a P2 water field is refused ("an interface reads a jno.fem field as P1 nodal values").
- **A gap, filed.** A time derivative on a boundary term only (the transient free surface of the wave tank) is not
  accepted by a transient `jno.fem`; filed as a gap. The frequency-domain tank above is exact for this
  linear problem at one frequency, but cannot start from rest or take a nonlinear surface.
- **Not modelled.** Radiation and the surge of the ship, the ship's own mass distribution (the steel carries the
  displaced mass uniformly), the horizontal forces on a hull at sea, forward speed and viscous roll damping. A ship
  that is long compared with the wave length would hog and sag less; one that is much shorter would follow the wave.

**Reference.** The beam theory of the barge is derived above; the dispersion relation is the one of linear
water waves in finite depth.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/ship_in_waves.py:code"
    ```
