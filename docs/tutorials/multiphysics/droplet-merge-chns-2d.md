# Two droplets merge: Cahn–Hilliard–Navier–Stokes

<span class="tutorial-tag">FEM</span> [:material-download: `droplet_merge_chns_2d.py`](droplet_merge_chns_2d.py){ .tutorial-download download="droplet_merge_chns_2d.py" }

Two liquid drops sit side by side, their rims 0.08 apart. Surface tension pulls them together; they
touch, fuse into one, and the merged drop relaxes toward a circle. That is a **change of topology** —
two boundaries become one — and it needs no special machinery here, because the interface is not a
mesh boundary at all. It is a field.

A phase field $\phi$ is $+1$ in the liquid and $-1$ outside, with a $\tanh$ layer of width $\sim\varepsilon$
between. It rides beside the flow (Jacqmin 1999; Yue, Feng, Liu & Shen 2004):

$$\rho\,(\partial_t\mathbf u+\mathbf u\!\cdot\!\nabla\mathbf u)=-\nabla p+\eta\,\Delta\mathbf u+\mu\nabla\phi,\qquad \nabla\!\cdot\!\mathbf u=0$$

$$\partial_t\phi+\mathbf u\!\cdot\!\nabla\phi=\nabla\!\cdot(M\nabla\mu),\qquad \mu=\lambda\Big(-\Delta\phi+\frac{\phi^3-\phi}{\varepsilon^2}\Big),\qquad \sigma=\frac{2\sqrt2}{3}\frac{\lambda}{\varepsilon}$$

The chemical potential $\mu$ is the variational derivative of the interface energy, and $\mu\nabla\phi$
is the capillary force it exerts on the fluid.

![Two drops merging in the Cahn–Hilliard–Navier–Stokes model: the computed phase field in blue, from the liquid (dark) to the surrounding fluid (white), with the contour φ = 0 as a black line. The drops approach, touch, fuse, and the merged drop relaxes toward a circle by t = 0.6.](droplet_merge_chns_2d.gif)

*The computed phase field $\phi$ on the adapted mesh each step ran on, one frame per time step; the black line is the contour $\phi=0$ of the computed field, the interface. The colour saturates at $\pm1$; the bulk itself sits at $\pm1.03$, the known Cahn–Hilliard shift for a curved interface.*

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

## A mesh that follows the interface

The interface is where the resolution matters, and it moves. `remesh(criterion=...)` refines on any
traced field — here $1-\phi^2$, which is $\approx 1$ on the interface and $\approx 0$ in both bulks — and on a
march it is evaluated on the **live** state at every remesh, at a fixed DOF budget (`max_dofs` counts
every unknown of the system, `fem.dofs`, not vertices):

```python
phi_now = phi.bind(x=x, y=y)
traj = fem.solve(
    adapt=jno.solve.remesh(criterion=1.0 - phi_now * phi_now, every=6, max_dofs=fem.dofs),  # follow the interface
    nonlinear=jno.solve.newton(direct=True),  # a sparse-direct Newton per step: the saddle needs it
)
```

The starting mesh is already graded toward the two rims (`size=` takes a callable: 0.012 at the interfaces, 0.062 in the bulk). Remeshing moves
resolution to where a feature *is going*; it cannot recover what a coarse first step already lost.

## What it produces

13,168 DOFs on 1,210 vertices, 72 steps, eleven remeshes (every sixth step) — **5 min** on a CPU.

| | start | end |
|---|---|---|
| $\phi$ midway between the drops | $-0.217$ | $+1.034$ (one drop) |
| width / height of the liquid | 2.23 | 0.98 (a circle) |
| liquid area $\int(1+\phi)/2$ | 0.22021 | 0.22317 (**+1.34 %**) |

!!! success "Conservation, stated exactly"
    Cahn–Hilliard conserves $\int\phi$ **exactly** on a fixed mesh: summing the $\phi$ equation over the
    P1 partition of unity leaves only $\int\phi\,\nabla\!\cdot\mathbf u$, and $\phi$ lies in the P1
    pressure-test space, so the discrete continuity equation makes that term vanish. The script asserts
    it — between remeshes the liquid area is constant to $10^{-8}$ (measured: $6\times10^{-17}$). The +1.34 % over the whole run is
    therefore entirely the eleven state transfers, not the model.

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
- **A diffuse interface.** $\varepsilon/R = 0.22$ in this run; results carry an $O(\varepsilon/R)$ error,
  and a drop slowly shrinks by the Cahn–Hilliard bulk shift. The rims start about 1.4 interface widths
  apart, so the first contact is helped by diffusion across the gap, not by flow alone.


**References.** D. Jacqmin, *J. Comput. Phys.* **155** (1999) 96–127. P. Yue, J. J. Feng, C. Liu &
J. Shen, *J. Fluid Mech.* **515** (2004) 293–317.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/droplet_merge_chns_2d.py:code"
    ```
