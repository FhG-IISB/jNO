# Two droplets merge: Cahn–Hilliard–Navier–Stokes

<span class="tutorial-tag">FEM</span> [:material-download: `droplet_merge_chns_2d.py`](droplet_merge_chns_2d.py){ .tutorial-download download="droplet_merge_chns_2d.py" }

Two liquid drops start well apart, a clear gap of fluid between them, and are thrown toward each other.
They approach, touch, fuse into a dumbbell, ring (stretched sideways, then upright) and settle into one round
drop. That is a **change of topology** — two boundaries become one — and it needs no special machinery here,
because the interface is not a mesh boundary at all. It is a field.

A phase field $\phi$ is $+1$ in the liquid and $-1$ outside, with a $\tanh$ layer of width $\sim\varepsilon$
between. It rides beside the flow (Jacqmin 1999; Yue, Feng, Liu & Shen 2004):

$$\rho\,(\partial_t\mathbf u+\mathbf u\!\cdot\!\nabla\mathbf u)=-\nabla p+\eta\,\Delta\mathbf u+\mu\nabla\phi,\qquad \nabla\!\cdot\!\mathbf u=0$$

$$\partial_t\phi+\mathbf u\!\cdot\!\nabla\phi=\nabla\!\cdot(M\nabla\mu),\qquad \mu=\lambda\Big(-\Delta\phi+\frac{\phi^3-\phi}{\varepsilon^2}\Big),\qquad \sigma=\frac{2\sqrt2}{3}\frac{\lambda}{\varepsilon}$$

The chemical potential $\mu$ is the variational derivative of the interface energy, and $\mu\nabla\phi$
is the capillary force it exerts on the fluid.

![Two drops colliding and merging in the Cahn–Hilliard–Navier–Stokes model: the computed phase field in blue, from the liquid (dark) to the surrounding fluid (white), with the contour φ = 0 as a black line. Two separate round drops approach, their facing sides flatten into a point, they touch at t = 0.13, join into a dumbbell, stretch sideways, then upright, and settle into one round drop by t = 1.2.](droplet_merge_chns_2d.gif)

*The computed phase field $\phi$ on the adapted mesh each step ran on, one frame per time step up to $t=0.4$ and every second step after that; the black line is the contour $\phi=0$ of the computed field, the interface. The colour saturates at $\pm1$; the bulk itself sits at $\pm1.03$, the known Cahn–Hilliard shift for a curved interface.*

## The model is the term list

Nothing in jNO is specific to two-phase flow. The four fields are ordinary FEM unknowns — a Taylor–Hood
velocity/pressure pair, and P1 fields for $\phi$ and $\mu$ — and each equation is a weak form:

```python
u = d.unknown.vector(2, order=2)  # P2 velocity, P1 pressure: Taylor-Hood
p, phi, mu = (d.unknown.scalar(name=n) for n in ("p", "phi", "mu"))  # pressure, phase field, chemical potential
v, q, psi, chi = u.test(), p.test(), phi.test(), mu.test()

momentum = (  # rho (u_t + u.grad u) = -grad p + eta lap u + mu grad phi, weakly
    RHO * (dot(dt(u), v) + dot(dot(grad(u), u), v))
    + ETA * ddot(grad(u), grad(v))
    - p * jno.np.trace(grad(v))
    - mu * dot(grad(phi), v)  # the capillary force
)
cahn_hilliard = (  # phi_t + u.grad phi = div(M grad mu), weakly
    (dt(phi) + dot(u, grad(phi))) * psi + MOBILITY * dot(grad(mu), grad(psi))
)
chemical_potential = mu * chi - LAM * (phi**3 - phi) / EPS**2 * chi - LAM * dot(grad(phi), grad(chi))
```

The fourth-order Cahn–Hilliard operator is split into two second-order equations through $\mu$, so plain
$H^1$ elements carry it.

## Two drops, thrown together

The initial phase field is two $\tanh$ profiles of radius $R=0.15$, centred at $x=0.27$ and $0.73$: the rims are
0.16 apart, three interface widths, so $\phi$ is $-0.90$ midway between them. A velocity field that is $+U_0$ in
the left drop and $-U_0$ in the right one, built from the same profiles, sends them toward each other; it
is not divergence-free, and the first step projects it:

```python
drop = lambda cx: jno.np.tanh((R - jno.np.sqrt((ci[0] - cx) ** 2 + (ci[1] - CY) ** 2)) / (np.sqrt(2.0) * EPS))
approach = (drop(CX1) - drop(CX2)) / 2.0  # +1 in the left drop, -1 in the right one: they move toward each other

fem = jno.fem(
    [
        momentum,
        continuity,
        cahn_hilliard,
        chemical_potential,
        u(*b) - (0.0, 0.0),  # no-slip walls
        p.pin(),  # the pressure is defined up to a constant
        u(*ci)[0] - U0 * approach,  # the drops are thrown toward each other (a vector condition with a field-valued
        u(*ci)[1] - 0.0,  # component stays two terms: git-bug e3af287)
        phi(*ci) - (drop(CX1) + drop(CX2) + 1.0),  # two separate drops
    ]
)
```

## A mesh that follows the interface

The interface is where the resolution matters, and it moves. `remesh(criterion=...)` refines on any
traced field — here $1-\phi^2$, which is $\approx 1$ on the interface and $\approx 0$ in both bulks — and on a
march it is evaluated on the **live** state at every remesh, at a fixed DOF budget (`max_dofs` counts
every unknown of the system, `fem.dofs`, not vertices):

```python
phi_now = phi.bind(x=x, y=y)
traj = fem.solve(
    adapt=jno.solve.remesh(criterion=1.0 - phi_now * phi_now, every=12, max_dofs=fem.dofs),  # follow the interface
    nonlinear=jno.solve.newton(direct=True),  # a sparse-direct Newton per step: the saddle needs it
)
```

The starting mesh is already graded toward the two rims (`size=` takes a callable: 0.008 at the interfaces, 0.058 in the bulk). Remeshing moves
resolution to where a feature *is going*; it cannot recover what a coarse first step already lost.

## What it produces

17,747 DOFs on 1,627 vertices at the start, 150 steps of 0.008, twelve remeshes (every twelfth step) — **5 min** on a CPU.

| | start | end |
|---|---|---|
| $\phi$ midway between the drops | $-0.901$ | $+1.033$ (one drop) |
| width / height of the liquid | 2.54 | 1.00 (a circle) |
| liquid area $\int(1+\phi)/2$ | 0.15116 | 0.15285 (**+1.12 %**) |

The bridge opens at $t=0.13$ ($\phi$ midway crosses zero between $t=0.120$ and $0.128$). The merged drop is
stretched sideways (width/height 2.6 at $t=0.16$), overshoots to upright (0.73 at $t=0.32$), and is round to
within 2 % from $t=0.7$ on (1.00 at $t=1.2$): a damped oscillation of the second shape mode, at a capillary
number $\eta U_0/\sigma=0.06$ and a Reynolds number $\rho U_0 R/\eta=5.6$ at the start.

!!! success "Conservation, stated exactly"
    Cahn–Hilliard conserves $\int\phi$ **exactly** on a fixed mesh: summing the $\phi$ equation over the
    P1 partition of unity leaves only $\int\phi\,\nabla\!\cdot\mathbf u$, and $\phi$ lies in the P1
    pressure-test space, so the discrete continuity equation makes that term vanish. The script asserts
    it — between remeshes the liquid area is constant to $10^{-8}$ (measured: $6\times10^{-17}$). The +1.12 % over the whole run is
    therefore entirely the twelve state transfers, not the model.

The same model passes two static checks in `tests/test_fem_chns_droplet.py`. A single drop carries the
Laplace pressure jump $\sigma/R$ to **+4.0 %** at $\varepsilon/R = 0.12$ — an $O(\varepsilon/R)$
diffuse-interface error that shrinks with $\varepsilon$ — and its chemical potential settles at the
Gibbs–Thomson value $\sigma/2R$ to +4.3 %, while the spurious currents die away to $3\times10^{-6}$ of the
capillary velocity $\sigma/\eta$.

## What this model is not

- **Planar 2-D.** A planar liquid thread cannot pinch off, so *breakup* needs an axisymmetric or 3-D run.
- **Matched density and viscosity.** A density ratio enters through $\rho(\phi)$ as a state-dependent
  mass (it assembles, and a static drop at ratio 1000 stays static), but large-ratio *dynamics* are not
  checked here.
- **A diffuse interface.** $\varepsilon/R = 0.2$ in this run; results carry an $O(\varepsilon/R)$ error,
  and a drop slowly shrinks by the Cahn–Hilliard bulk shift. The drops start three interface
  widths apart, so the flow brings them together; the last part of the approach, where the diffuse interfaces
  overlap, is helped by diffusion across the gap.


**References.** D. Jacqmin, *J. Comput. Phys.* **155** (1999) 96–127. P. Yue, J. J. Feng, C. Liu &
J. Shen, *J. Fluid Mech.* **515** (2004) 293–317.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/droplet_merge_chns_2d.py:code"
    ```
