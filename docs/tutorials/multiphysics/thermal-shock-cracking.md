# Thermal shock: a quenched slab cracks into a network

<span class="tutorial-tag">FEM</span> [:material-download: `thermal_shock_cracking.py`](thermal_shock_cracking.py){ .tutorial-download download="thermal_shock_cracking.py" }

A hot ceramic slab is dipped in cold water. Its cooled face wants to shrink and is held by the hot material
behind it, so it is stretched, and when the stretch is large enough the face cracks. The cracks do not stay
alike: many short ones start together, most of them stop, and a few run deep, evenly spaced. This tutorial
computes that whole story as **one coupled term list**: heat conduction, thermo-elasticity and a phase-field
fracture model, marched through the quench.

![A slab of width 48 and depth 27 seen from the cooled edge at the bottom, the computed temperature drop in light yellow (unchanged) to teal (cooled by the full shock), and the damage in black where it is near one. At first a cold band forms along the bottom; at t = 9 seven short cracks stand in it, side by side; at t = 36 three have run well past the others; by t = 100 two cracks reach depths of about 24 and 21, a third about 13, and the rest stopped between 4 and 6.](thermal_shock_cracking.gif)

*The temperature drop $T-T_0$ in units of the full shock (yellow to teal) and the damage $d$ (black, opaque where
$d=1$) of a slab quenched on its lower edge, one frame per step of the march from $t=0$ to $100$. Lengths are in
units of the damage length $\ell$. Only the 27 units nearest the cooled edge are drawn (the slab is 36 deep). Both fields are the computed
P1 fields, interpolated linearly onto a fine pixel grid and composed there.*

## The model

The slab is a strip cut from an infinite plate: wide ($W=48\ell$), $36\ell$ deep, in **plane strain**, with
rollers on the two sides ($u_x=0$, so the strip cannot widen) and the far edge held ($u_y=0$). The cooled edge is
at $y=0$; it drops to the quench temperature in one step and the heat flows in as in a half-space. Everything is
non-dimensional: lengths in $\ell$, $E=1$, the diffusivity $1$, the temperature drop in units of the full
shock. The thermal strain of the full shock is $\alpha\Delta T=0.01$, so the elastic stress that the quench
would build at the cooled face of an undamaged slab is

$$\sigma_0=\frac{E\,\alpha\Delta T}{1-\nu}=0.0143 .$$

Damage is the AT1 phase field: the elastic energy density is degraded by $(1-d)^2$ for the tensile part only (a
crack in compression does not weaken it), $d$ cannot decrease (the history $H$ is the running maximum of the
tensile energy), and the crack energy is $G_c\big(d/\ell+\ell|\nabla d|^2\big)\cdot 3/8$. The strength of a
material that behaves this way is $\sigma_c=\sqrt{3EG_c/(8\ell)}$. The toughness is set through the Griffith length,
$\ell_0=G_c/(E(\alpha\Delta T)^2)=0.3\ell$, which puts the face stress at $\sigma_0=4.26\,\sigma_c$: far above the
strength, so the cracks start at once and the crack pattern is decided by what comes after. The ratio $\ell_0/\ell=0.3$
is of the order that the phase-field study of quenched ceramics in arXiv:1310.0501 (whose AT1-type model this
follows) uses to match its experiments.

```python
W, DEPTH, ELL = 48.0, 36.0, 1.0  # slab width and depth, damage length: every length is in units of ELL
E, NU, KAPPA, ETA = 1.0, 0.3, 1.0, 1e-6  # Young's modulus, Poisson ratio, diffusivity, degradation floor
STRAIN, L0_OVER_ELL = 0.01, 0.3  # thermal strain of the full shock (alpha * dT), Griffith length / ELL
GC = L0_OVER_ELL * ELL * E * STRAIN**2  # toughness, from the Griffith length l0 = Gc / (E (alpha dT)^2)
T_END, N_STEPS = 100.0, 100  # the march is uniform in sqrt(t): t = T_END (tau)^2
h_min = 0.3  # mesh size at the cooled edge, graded up to 1 deep inside
lam, mu = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
K = lam + mu  # plane-strain bulk modulus
```

The unknowns are the displacement $u$, the temperature $T$, the damage $d$ and the history $H$, and the equations
are written like the book:

$$\dot T=\kappa\Delta T,\qquad \nabla\!\cdot\sigma=0,\qquad \sigma=\partial_{\varepsilon^e}\psi,\qquad
\varepsilon^e=\varepsilon(u)-(1+\nu)\,\alpha\Delta T\,T\,I,$$

with the thermal strain scaled by $(1+\nu)$ because the slab is in plane strain. The stress is the derivative of
the degraded energy with respect to the elastic strain, taken by `jno.np.diff`; so the model is the energy, not
its derivatives:

```python
# thermo-elasticity: the elastic strain is the total strain minus the thermal one (plane strain: (1 + nu) alpha)
ee = eps(u) - (1 + NU) * STRAIN * T * jno.np.identity(2)
dev = ee - tr(ee) / 2 * jno.np.identity(2)
psi_p = 0.5 * K * pos(tr(ee)) ** 2 + mu * ddot(dev, dev)  # tensile energy: drives damage
psi_m = 0.5 * K * neg(tr(ee)) ** 2  # compressive energy: never degraded
sigma = jno.np.diff(((1 - dm) ** 2 + ETA) * psi_p + psi_m, ee)  # the stress is the energy derivative
```

## The mesh: fine at the cooled edge

The cracks begin in the cooled layer, and the temperature gradient there is steep, so the mesh is $0.3\ell$ at
the cooled edge, grading to $1\ell$ from a depth of $8\ell$ on, and the march is uniform in $\sqrt t$ (the thermal
layer grows like $\sqrt{\kappa t}$, so the early steps are short and the late ones long). The geometry is one chain;
the quench clock is the pseudo-time coordinate `tau` of the domain:

```python
size = lambda x, y, z: np.minimum(1.0, h_min + 0.03 * np.maximum(y - 8.0, 0.0))
d = jno.shape.rect(0, 0, W, DEPTH).sized(size).domain(tau=(0.0, 1.0, N_STEPS + 1))  # tau: the quench clock
x, y, tau = d.variable("interior", split=True)
cold, top, left = (d.variable(s, split=True) for s in ("bottom", "top", "left"))
sides = d.variable("sides", where=lambda x, y: (x < 1e-9) | (x > W - 1e-9), split=True)
```

## Heat by hand, damage by the term list

A history state (`.evolves`) cannot be combined with a real time derivative (`.t`) in one coupled `jno.fem` (a
known gap, filed in the project's issue tracker as git-bug 86b6d21). So the heat equation is written as a
backward-Euler step on the `tau` grid, with the step $\Delta t$ built from `tau`, and the damage and its history
use `.i(-1)` and `.evolves`:

```python
dtau = 1.0 / N_STEPS
dt = T_END * (2 * jno.np.maximum(tau, dtau) - dtau) * dtau  # t = T_END tau^2, so dt = T_END (tau^2 - (tau - dtau)^2)
heat = (T - T.i(-1)) / dt * S + KAPPA * dot(grad(T), grad(S))  # backward Euler
momentum = ddot(sigma, eps(v))
damage = 3 * GC / 8 * (q / ELL + 2 * ELL * dot(grad(dm), grad(q))) - 2 * (1 - dm) * Hs.i(-1) * q  # AT1
```

The terms, and the one solve:

```python
fem = jno.fem(
    [
        heat,
        momentum,
        damage,
        Hs.evolves(jno.np.maximum(Hs.i(-1), psi_p)),  # irreversibility: a crack cannot heal
        dm.bounds(0.0, 1.0),
        T(*cold) - (-1.0 * jno.np.minimum(cold[-1] / dtau, 1.0)),  # the quench: the cold edge drops to -dT at once
        u(*sides)[0] - 0.0,  # rollers: a strip cut from an infinite slab
        u(*top)[1] - 0.0,  # the far edge holds the vertical position
    ]
)
alt = jno.solve.staggered([T, u, dm], max_sweeps=60, rtol=1e-6, atol=1e-9, direct=True)
traj = np.asarray(fem.solve(nonlinear=alt, linear=jno.solve.lu(backend="pardiso")))
```

The quench is the Dirichlet term on the cooled edge: the temperature falls to $-1$ over the first step. The
three fields couple in both directions (the temperature drives the stress, the stress drives the damage, the
damage softens the stress), so the solve is a staggered one: each step sweeps $T$, $u$ and $d$ until the
residual falls under the tolerance, with a direct sparse solve of each block.

## Checks

The mesh has 40 336 degrees of freedom and the march takes 100 steps. The script checks the thermal and the elastic
parts against closed forms before the cracks are looked at, then counts the cracks:

```python
# check 1: the temperature against the half-space solution T = -erfc(y / (2 sqrt(kappa t))), before the far edge matters
k = N_STEPS // 5
err_T = np.abs(temp[k] + erfc(pts[:, 1] / (2 * np.sqrt(KAPPA * t[k])))).max()

# check 2: the undamaged stress. In the first step nothing is damaged and the state is one-dimensional, so
# sigma_xx = -E alpha dT T / (1 - nu): the force on a roller side is that stress integrated over the depth
sigma_c = np.sqrt(3 * E * GC / (8 * ELL))  # AT1 strength
sigma_0 = E * STRAIN / (1 - NU)  # the elastic stress at the cooled surface, E alpha dT / (1 - nu)
force = abs(np.asarray(fem.eval(momentum, traj[1]))[fem.region_dofs("left", field=u, component=0)].sum())
expected = sigma_0 * abs(np.asarray(fem.eval(T * S, traj[1]))[fem.blocks[it]].sum()) / W  # integral of |T| over the depth
print(f"temperature vs erfc at t = {t[k]:.1f}: max error {err_T:.4f}")
print(f"surface stress {sigma_0:.5f} = {sigma_0 / sigma_c:.2f} sigma_c; roller force {force:.6f} vs {expected:.6f}")
```

```
temperature vs erfc at t = 4.0: max error 0.0091
surface stress 0.01429 = 4.26 sigma_c; roller force 0.001774 vs 0.001774
depth  4.0: 7 cracks, mean spacing 6.9
depth  6.0: 4 cracks, mean spacing 12.0
depth 10.0: 3 cracks, mean spacing 16.0
depth 14.0: 2 cracks, mean spacing 24.0
depth 20.0: 2 cracks, mean spacing 24.0
```

* **The temperature** at $t=4$ is the half-space solution $T=-\operatorname{erfc}\big(y/2\sqrt{\kappa t}\big)$ to
  $0.009$ (the assert allows $0.02$): the thermal layer is still far from the far edge at that time, so the slab
  behaves like a half-space.
* **The stress.** In the first step nothing is damaged, the state is one-dimensional, and the stress is
  $\sigma_{xx}=-E\alpha\Delta T\,T/(1-\nu)$. The force that the roller side carries is that stress integrated over the
  depth: the weak form's residual, evaluated by `fem.eval` on the roller degrees of freedom, is $0.001774$, and the
  integral of $|T|$ times $\sigma_0/W$ is $0.001774$ (the assert allows $10^{-3}$ relative). That checks the
  thermo-elastic coupling, the scaling $(1+\nu)\alpha\Delta T$, and that the damage has not yet touched the stress.
* **The crack pattern.** The cracks are counted at five depths as clusters of badly damaged nodes ($d>0.5$) in a
  strip of height $2\ell$. The count falls with depth, from 7 at $4\ell$ to 2 at $14\ell$ and $20\ell$, so the
  spacing between cracks grows from $6.9\ell$ to $24\ell$, and the script asserts that the counts never rise
  with depth and that the shallowest count is at least twice the deepest one. The pattern is a hierarchy: the
  deep cracks relieve the stress in a band around them, and the neighbours between them stop.

!!! note "A pattern, not a number"
    The first cracks all start at once because the face stress is several times the strength, and the slab has no
    imperfection that picks their position: the mesh itself, the way it breaks the symmetry, picks it. A different
    mesh gives a different arrangement with the same character, so the **number** of deep cracks (here two to
    three) is the one to read from the pattern, not their positions. Nothing in the script seeds the pattern
    by hand.

!!! note "What the plane-strain model leaves out"
    The cracks run in the plane of the picture only. A real slab also cracks in the plane
    of the cooled face, which a 2-D section cannot show. That needs the same term list on a 3-D mesh.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/thermal_shock_cracking.py:code"
    ```
