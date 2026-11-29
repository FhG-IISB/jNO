# Radar waves and an aircraft: the echo, and a coating that hides it

<span class="tutorial-tag">FEM</span> [:material-download: `aircraft_radar_scattering.py`](aircraft_radar_scattering.py){ .tutorial-download download="aircraft_radar_scattering.py" }

A radar sends a wave at an aircraft and listens for what comes back. How much comes back, the **echo width**, decides whether the aircraft is seen. This tutorial computes the scattering of a plane radar wave by a small jet in plan view with `jno.fem`, checks the method against the exact series for a cylinder, and then designs a thin absorbing coating along the outline, by gradient descent through the finite-element solve, to cut the echo for radar directions near the nose. The cell that makes such a coating is the subject of the [absorber cell tutorial](radar-absorber-unit-cell.md).

![Two panels of the radar wave around the jet over one period. Left: the bare conductor, with a strong interference lattice in front of the wings. Right: the jet with the designed coating, where the incoming wave keeps a clean pattern and little is reflected.](aircraft_radar_scattering.gif)

*The radar wave (travelling to the right, towards the nose) over one period, as the real total field in purple and green. Left: a perfectly conducting jet reflects it into a standing-wave lattice ahead of the wings. Right: the jet with the designed coating.*

This is a **scaled model**: the jet is 9 wavelengths long and the problem is two-dimensional (a plan view, the electric field along the axis normal to the page, the TM case). A real aircraft is hundreds of wavelengths long at X-band; the physics of the outline, the shadow and the coating carries over, the numbers do not.

![Left: a polar plot of the echo width in dB over all directions for the bare conductor, a uniform coating and the designed coating, with the radar on the left. Right: the monostatic echo width in dB against the radar direction from nose-on to 60 degrees, the design sector shaded.](aircraft_radar_scattering.png)

*Left: echo width over all directions for a radar at the nose. Right: the monostatic echo (radar and receiver in one place) against the radar direction; the shaded 0 to 30 degrees is the sector the design was asked to hide.*

## The problem

The field $u$ ($E_z$) obeys the Helmholtz equation $-\nabla\cdot(S\nabla u) - k^2\det(S)\,u = 0$ around the jet, where $S$ is a stretch that turns the outer frame into a perfectly matched layer (PML) and absorbs outgoing waves. Lengths are in wavelengths ($k = 2\pi$), impedances in the vacuum impedance $\eta_0$. The jet's surface carries the impedance (Leontovich) condition $\partial_n E = ik\,y\,E$ with the admittance $y = \eta_0/Z_s$: $y\to\infty$ is a perfect conductor, and a passive coating has $\mathrm{Re}\,y \ge 0$. The solve is for the scattered field $u_s$; the incident wave $e^{ikx}$ enters as a source term on the surface.

A perfect conductor is the limit $y = 10^6$ here: `jno.fem` does not accept a complex Dirichlet condition (git-bug 37053b6), so the conductor is the very large admittance.

## The aircraft

The outline is built from polygons and joined with `|` into one body: a fuselage with a pointed nose and tail, swept wings and a tailplane, nose to the left.

```python
# --- the aircraft: fuselage, swept wings and tailplane, nose to the left (the outline numbers are the input) ---
t = np.linspace(0, 1, 41)[1:-1]
half = 0.55 * np.sin(np.pi * t**0.75) ** 0.8 * (1 - 0.35 * t**3)  # fuselage half-width: pointed nose and tail
fuselage = np.r_[[[-4.5, 0]], np.c_[-4.5 + 9 * t, half], [[4.5, 0]], np.c_[4.5 - 9 * t[::-1], -half[::-1]]]
wings = [(-0.8, 0.3), (2.3, 3.7), (3.0, 3.7), (2.6, 0.3), (2.6, -0.3), (3.0, -3.7), (2.3, -3.7), (-0.8, -0.3)]
tail = [(2.9, 0.3), (4.3, 1.9), (4.5, 1.9), (4.4, 0.3), (4.4, -0.3), (4.5, -1.9), (4.3, -1.9), (2.9, -0.3)]
polygon = lambda pts, h: jno.shape.polygon(pts, size=h)
aircraft = lambda h: polygon(fuselage, h) | polygon(wings, h) | polygon(tail, h)  # one outline
```

## One solver for every case

`radar(body, h_sky, h_body)` meshes the sky around any body, with the PML and quadratic elements, and returns the pieces of physics: the scattered-field problem for a given radar direction and surface admittance (a number or a function of position), the **far field** as a weighted volume integral of the computed field over a ring around the aircraft (no extra mesh, and the weight is differentiable), and the power the surface absorbs. The echo width follows from the far field, and the **optical theorem** gives the power removed from the incident wave from the forward direction alone.

```python
def radar(body, h_sky, h_body):
    """The scattering problem around ``body``, as the functions that build and read one solve."""
    d = (jno.shape.rect(-LH - W, -LH - W, LH + W, LH + W, size=h_sky) - body).domain()
    x, y, _ = d.variable("interior", split=True)
    xb, yb, _, nx, ny = d.variable("body", where=inside, normals=True, split=True)  # normals point into the body
    frame = d.variable("frame", where=lambda x, y: ~inside(x, y), split=True)
    u = d.unknown.scalar(order=2)  # quadratic elements
    v = u.test()
    ui, vi, us, vs = u.bind(x=x, y=y), v.bind(x=x, y=y), u.bind(x=xb, y=yb), v.bind(x=xb, y=yb)
    Sx, Sy = (1 + 3j * (relu(t - LH) ** 2 + relu(-t - LH) ** 2) / W**2 for t in (x, y))  # PML stretch 1 + i sigma / k
    r = jno.np.sqrt((x - C0) ** 2 + y**2)

    def incident(angle):  # the plane wave travelling along `angle`, and its normal derivative, on the body
        e = (np.cos(angle), np.sin(angle))
        inc = jno.np.exp(1j * K * (e[0] * xb + e[1] * yb))
        return inc, 1j * K * (e[0] * nx + e[1] * ny) * inc

    def scatter(angle, y_s):
        """FEM problem for the scattered field; the surface admittance ``y_s`` is a number or a function y_s(xb, yb)."""
        adm = y_s(xb, yb) if callable(y_s) else y_s
        inc, dinc = incident(angle)
        weak = (Sy / Sx) * ui.x * vi.x + (Sx / Sy) * ui.y * vi.y - K**2 * Sx * Sy * ui * vi
        surface = -(1j * K * adm * us + (1j * K * adm * inc - dinc)) * vs  # dE_s/dn = ik y E_s + (ik y E_i - dE_i/dn)
        return jno.fem([weak, surface, u(*frame) - 0.0], quad_degree=4)

    def far(phi):
        """Weight w with  I(phi) = integral of u_s w dV  over the ring RA < r < RB: the far field in direction phi."""
        p = (np.cos(phi), np.sin(phi))
        s = jno.np.minimum(relu((RB - r) / (RB - RA)), 1.0)  # smooth step chi: 1 inside RA, 0 outside RB
        dchi, ddchi = -30 * s**2 * (1 - s) ** 2 / (RB - RA), 60 * s * (1 - s) * (1 - 2 * s) / (RB - RA) ** 2
        phase = jno.np.exp(-1j * K * (p[0] * x + p[1] * y))
        return phase * (
            -2j * K * dchi * ((x - C0) * p[0] + y * p[1]) / r + ddchi + dchi / r
        )  # (2 grad chi . grad + lap chi) e^{-ik p.x}

    def absorbed(angle, y_s):  # the power taken by the surface per unit incident intensity: integral of Re(y)|E|^2 ds
        adm = y_s(xb, yb) if callable(y_s) else y_s
        return adm.real * jno.np.abs(us + incident(angle)[0]) ** 2

    return SimpleNamespace(
        u=ui, xb=xb, yb=yb, scatter=scatter, far=far, absorbed=absorbed,
        I=lambda fem, field, phis: np.array([complex(np.asarray(fem.eval(ui * far(p), field))) for p in np.atleast_1d(phis)]),
    )  # fmt: skip


echo = lambda f: (f.real**2 + f.imag**2) / (4 * K)  # echo width sigma(phi) from the far-field integral
extinction = lambda I0: -I0.imag / K  # optical theorem: power removed from the incident wave
lu = jno.solve.lu()
solve = lambda fem: np.asarray(fem.solve(linear=lu))
```

## Check 1: a cylinder against the exact series

For a cylinder the field is a Bessel-Hankel series. The same solver, for a perfect conductor and for a coated cylinder, is compared with it, in the field in the sky and in the echo width over 72 directions:

```python
# --- check 1: cylinders (a perfect conductor and a coated one) against the exact Bessel-Hankel series ---
def cylinder(y_s, n=np.arange(60)):  # u_s = sum a_n H_n(kr) cos(n phi), E_z along the cylinder of radius 1
    j, dj, h, dh = (f(n, K) for f in (sp.jv, sp.jvp, sp.hankel1, sp.h1vp))
    a = -np.where(n == 0, 1, 2) * 1j**n * (dj + 1j * y_s * j) / (dh + 1j * y_s * h)
    field = lambda r, phi: (a * sp.hankel1(n, K * r[:, None]) * np.cos(n * phi[:, None])).sum(1)
    pattern = lambda phi: 4 / K * abs((a * (-1j) ** n * np.cos(n * phi[:, None])).sum(1)) ** 2  # sigma(phi)
    return field, pattern


pipe = radar(jno.shape.disk(0, 0, 1.0, size=0.05), 0.15, 0.05)
phis = np.linspace(0, 2 * np.pi, 72, endpoint=False)
for y_s in (Y_PEC, 0.8 + 0.6j):
    fem = pipe.scatter(0.0, y_s)
    u_c, pts = solve(fem), np.asarray(fem.points)
    r, th = np.hypot(*pts.T), np.arctan2(pts[:, 1], pts[:, 0])
    near = (r > 1.01) & (r < LH - 0.3)  # the sky between the cylinder and the PML
    field, pattern = cylinder(y_s)
    err_field = np.linalg.norm(u_c[near] - field(r[near], th[near])) / np.linalg.norm(field(r[near], th[near]))
    err_echo = abs(echo(pipe.I(fem, u_c, phis)) - pattern(phis)).max() / pattern(phis).max()
    print(f"cylinder, y = {y_s}: field error {err_field:.1e}, echo width error (relative to its peak) {err_echo:.1e}")
    assert err_field < 1e-2 and err_echo < 1e-2
```

The field error is $1.7\times10^{-3}$ and $1.1\times10^{-3}$ and the echo width error (relative to its peak) $1.5\times10^{-3}$ and $1.6\times10^{-3}$ for the conductor and the coating (tolerance $10^{-2}$).

## The bare aircraft

A radar wave along $+x$ meets the nose of the perfectly conducting jet. The mesh has 182,786 unknowns. A conductor absorbs nothing, so the power scattered over all directions must equal the power the optical theorem takes from the incident wave:

```python
# --- the bare aircraft: scattered and total fields, echo width over all angles, energy balance ---
H_SKY, H_BODY, ITERATIONS = 0.15, 0.06, 30
sky = radar(aircraft(H_BODY), H_SKY, H_BODY)
phis = np.linspace(0, 2 * np.pi, 180, endpoint=False)
bare = sky.scatter(0.0, Y_PEC)  # radar waves travelling along +x meet the nose
u_bare = solve(bare)
I_bare = sky.I(bare, u_bare, phis)
sigma_scattered, sigma_ext = np.mean(echo(I_bare)), extinction(I_bare[0])
print(
    f"aircraft: {bare.dofs} dofs, nose-on backscatter {echo(I_bare)[90]:.3f}, scattered width {sigma_scattered:.2f}, extinction {sigma_ext:.2f}"
)
assert abs(sigma_ext - sigma_scattered) < 0.02 * sigma_ext  # a perfect conductor absorbs nothing: scattered = extinct
```

The scattered width $15.47$ and the extinction $15.47$ agree within the $2\%$ asserted. The echo straight back to the nose is $0.356$ wavelengths, $-4.5$ dB.

## A textbook coating: the Salisbury screen

A resistive sheet of $\eta_0$ a quarter wave over the metal reflects nothing for a wave at normal incidence; as a boundary condition it is just $y = 1$. Put it on the whole outline:

```python
# --- a uniform Salisbury coating: sheet resistance eta0 a quarter wave above the metal, y = 1 + i cot(k d) = 1 ---
uniform = sky.scatter(0.0, 1.0)
u_uniform = solve(uniform)
I_uniform = sky.I(uniform, u_uniform, phis)
sigma_absorbed = float(np.asarray(uniform.eval(sky.absorbed(0.0, 1.0), u_uniform)).real)
print(
    f"uniform coating: backscatter {echo(I_uniform)[90]:.4f}; extinction - scattered {extinction(I_uniform[0]) - np.mean(echo(I_uniform)):.3f}, absorbed {sigma_absorbed:.3f}"
)
assert abs(extinction(I_uniform[0]) - np.mean(echo(I_uniform)) - sigma_absorbed) < 0.03 * sigma_absorbed  # energy balance
```

The echo straight back drops to $0.0055$ ($-22.6$ dB). Energy balance is now a check on the absorber: the power taken from the wave minus the power scattered, $7.431$, equals the integral of $\mathrm{Re}\,y\,|E|^2$ over the surface, $7.430$ (tolerance $3\%$).

## Design: a coating that varies along the outline

The design variable is the coating cell at every point of the outline: sheet resistance $\rho$ and spacer thickness $d$, so $y = 1/\rho + i\cot(kd)$ (the circuit formula of the [absorber cell tutorial](radar-absorber-unit-cell.md), where RCWA checks it). Two small networks of the position $(x, |y|)$ give $\rho \in [0.22, 4.5]\,\eta_0$ and $d \in [0.05, 0.45]$ wavelengths, so the coating is smooth along the outline and symmetric about the axis. $\mathrm{Re}\,y = 1/\rho > 0$ for any weights: **the coating is passive by construction**.

The objective is the monostatic echo width, in dB, averaged over three radar directions (0, 15 and 30 degrees off the nose). The three scattering solves run on a coarser mesh of the same sky and are differentiated, through the finite-element solve and the far-field integral, with respect to the network weights:

```python
# --- the coating as a design field along the outline: a Salisbury cell, sheet resistance rho and spacer d, at each point ---
nets = [jno.nn(foundax.mlp(in_features=2, hidden_dims=24, num_layers=3, key=jax.random.PRNGKey(i))) for i in (0, 1)]
cell = lambda xb, yb: (  # (rho, d) at a point of the outline; the design is mirror-symmetric, so the nets see |y|
    jno.np.exp(1.5 * jno.np.tanh(0.25 * nets[0](xb / 5, jno.np.abs(yb) / 5))),  # rho in [0.22, 4.5] eta0
    0.05 + 0.2 * (1 + jno.np.tanh(0.25 * nets[1](xb / 5, jno.np.abs(yb) / 5))),  # d in [0.05, 0.45] lambda
)
admittance = lambda xb, yb: (lambda rho, d: 1 / rho + 1j / jno.np.tan(K * d))(
    *cell(xb, yb)
)  # y = 1/rho + i cot(k d): Re y > 0

# the design problem: the same sky on a coarser mesh; the radar directions to hide are nose-on +-30 degrees
design = radar(aircraft(0.08), 0.2, 0.08)
SECTOR = np.deg2rad([0.0, 15.0, 30.0])  # the aircraft is mirror-symmetric, and so is the design
fems = [design.scatter(a, admittance) for a in SECTOR]
sigma = [echo((design.u * design.far(a + np.pi)).integrate(f)) for a, f in zip(SECTOR, fems)]  # monostatic echo width
backscatter_dB = sum(10 * jno.np.log(s) / np.log(10) for s in sigma) / len(sigma)
for net in nets:
    net.optimizer(optax.adam(optax.exponential_decay(5e-2, 12, 0.6)))
crux = jno.core([backscatter_dB.name("backscatter_dB")])
rho, spacer = cell(design.xb, design.yb)
designs = []
for _ in range(ITERATIONS):
    crux.solve(1, log=False)
    designs.append(np.asarray(crux.eval([rho, spacer])))
```

## The designed coating on the finer mesh

The design is evaluated on the fine mesh, with the same energy balance and the passivity check:

```python
# --- the designed coating on the finer mesh: fields, echo width over all angles, energy balance ---
designed = sky.scatter(0.0, admittance)
u_designed = np.asarray(crux.eval([designed.solve()]))
I_designed = sky.I(designed, u_designed, phis)
sigma_absorbed = float(np.asarray(crux.eval([sky.absorbed(0.0, admittance).integrate(designed)])).real)
print(
    f"designed coating: backscatter {echo(I_designed)[90]:.5f}; extinction - scattered {extinction(I_designed[0]) - np.mean(echo(I_designed)):.3f}, absorbed {sigma_absorbed:.3f}"
)
assert abs(extinction(I_designed[0]) - np.mean(echo(I_designed)) - sigma_absorbed) < 0.03 * sigma_absorbed
rho_final, spacer_final, xb_final, yb_final = (np.ravel(a) for a in crux.eval([*cell(sky.xb, sky.yb), sky.xb, sky.yb]))
assert (1 / rho_final).min() > 0  # passive by construction: Re y = 1/rho > 0 for any weights
```

The echo straight back is $0.0039$ ($-24.0$ dB); the absorbed power $7.036$ equals extinction minus scattered, $7.036$.

![The designed coating drawn along the outline of the jet: left, the sheet resistance in ohms per square, highest at the nose; right, the spacer thickness in wavelengths, thinnest at the nose.](aircraft_radar_scattering_coating.png)

*The coating the optimiser found. Left: sheet resistance of the cell at each point of the outline (ohm per square). Right: spacer thickness (wavelengths). The nose, where the radar looks first, gets the highest resistance and the thinnest spacer.*

The design is nearly uniform along the wings and changes at the nose: the sheet resistance runs from about $270$ to $770$ ohm per square and the spacer from $0.22$ to $0.24$ wavelengths (a uniform quarter wave is $0.25$). The gain over the uniform sheet comes from this adjustment at the nose.

![The coating forming over the 30 optimiser iterations on the coarse mesh: sheet resistance on the left, spacer thickness on the right.](aircraft_radar_scattering_design.gif)

*The coating after each of the 30 optimiser iterations.*

## All directions: bare, uniform, designed

Finally the monostatic echo width of the three cases for radar directions from nose-on to 60 degrees, on the fine mesh:

```python
# --- the monostatic echo width of the three coatings, radar direction swept from nose-on to 60 degrees off ---
sweep = np.deg2rad(np.arange(0, 61, 5))
mono = {name: [] for name in ("bare", "uniform", "designed")}
for a in sweep:
    for name, y_s in (("bare", Y_PEC), ("uniform", 1.0), ("designed", admittance)):
        fem = sky.scatter(a, y_s)
        field = np.asarray(crux.eval([fem.solve()])) if callable(y_s) else solve(fem)
        mono[name].append(echo(sky.I(fem, field, a + np.pi))[0])
mono = {name: np.array(v) for name, v in mono.items()}
mean_dB = {name: np.mean(10 * np.log10(v[sweep <= np.deg2rad(30)])) for name, v in mono.items()}  # over the sector
print(
    "mean monostatic echo width over nose-on +-30 deg (dB re wavelength): "
    + ", ".join(f"{n} {v:.1f}" for n, v in mean_dB.items())
)
assert mean_dB["designed"] < mean_dB["uniform"] < mean_dB["bare"]  # the design beats the textbook coating
```

Averaged over the design sector (0 to 30 degrees) the monostatic echo width is $-6.1$ dB for the bare conductor, $-19.3$ dB for the uniform Salisbury coating and $-25.8$ dB for the designed coating. The right panel of the main figure shows the limit of the design: outside the sector it loses its edge. At 40 degrees the designed coating returns $+3$ dB against $+19$ dB for the bare conductor, but at 45 degrees the uniform coating is better: the optimiser improved the directions it was asked about.

## What to notice

- The method is checked on a cylinder and the energy balance on the jet, so the gain of the coating is not an artefact of the PML or the far-field ring.
- The impedance condition is a local model of a thin coating that does not know the angle at which the wave arrives. The [absorber cell tutorial](radar-absorber-unit-cell.md) shows how well a real cell follows it: well to about 15 degrees, optimistically beyond.
- The design sees three radar directions and has two networks of 24 units; a wider sector or more directions would give another design.
- The model is two-dimensional and a scaled one: the physics carries over, a real aircraft's echo, with its engines, cavities and edges, does not follow from it.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/aircraft_radar_scattering.py:code"
    ```
