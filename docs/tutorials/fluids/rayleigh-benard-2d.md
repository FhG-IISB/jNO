# Rayleigh–Bénard convection: a pot heated from below

<span class="tutorial-tag">FEM</span> [:material-download: `rayleigh_benard_2d.py`](rayleigh_benard_2d.py){ .tutorial-download download="rayleigh_benard_2d.py" }

Heat a layer of fluid from below and, above a critical temperature difference, it stops merely
conducting: hot fluid becomes buoyant and rises, cold fluid sinks, and the layer organises into
**rolling convection cells**. This is the canonical multiphysics problem — incompressible flow coupled
to heat transport — and it falls out of one `jno.fem([...])`.

![A rectangular pot with the temperature in colour, from the hot floor (light) to the cold lid (dark),
and white streamlines of the computed flow: three counter-rotating convection rolls, with hot plumes
rising between them and cold ones sinking.](rayleigh_benard_2d.gif)

The colour is the computed P1 temperature; the streamlines are traced through the computed velocity
(linearly interpolated from its vertex values onto a grid), from the same start points in every frame.

## The Boussinesq model — three fields, two-way coupling

$$
\begin{aligned}
\partial_t u + (u\cdot\nabla)u &= -\nabla p + \mathrm{Pr}\,\nabla^2 u + \mathrm{Pr}\,\mathrm{Ra}\,T\,\hat e_y &&\text{(momentum + buoyancy)}\\
\nabla\cdot u &= 0 &&\text{(incompressible)}\\
\partial_t T + u\cdot\nabla T &= \nabla^2 T &&\text{(heat: advected + diffused)}
\end{aligned}
$$

Velocity $u$ (P2), pressure $p$ (P1) and temperature $T$ (P1) are three coupled fields. The coupling
is genuinely **two-way**, and that is what makes it multiphysics rather than two solves glued together:

- **buoyancy** $\mathrm{Pr}\,\mathrm{Ra}\,T$ feeds temperature into the momentum balance — a *linear*
  cross term, like the exchange term in the two-temperature example;
- **advection** $u\cdot\nabla T$ feeds the flow into the heat balance — a product of two *different*
  unknowns, so the whole system is **nonlinear** and routes through the coupled Newton path (the same
  machinery as the Navier–Stokes convective term $(u\cdot\nabla)u$).

```python
u = d.unknown.vector(2, order=2)   # velocity (P2)  ┐ Taylor-Hood
p = d.unknown.scalar(name="p")     # pressure (P1)  ┘
T = d.unknown.scalar(name="T")     # temperature (P1)

# the two-way coupling: buoyancy carries T into the momentum, advection carries u into the heat
momentum = dot(ddt(u), v) + dot(dot(grad(u), u), v) + Pr * ddot(grad(u), grad(v)) - p * div(v) - Pr * Ra * T * v[1]
heat = ddt(T) * s + dot(u, grad(T)) * s + dot(grad(T), grad(s))
fem = jno.fem([momentum, -q * div(u), heat, ...walls, ...initial conditions])
```

`fem.solve()` marches it implicitly (backward-Euler + Newton per step, internally) and returns the
forward trajectory; we watch the rolls grow from rest.

## A pot: no-slip walls, hot floor, cold lid

- **no-slip** on every wall — `u(xb, yb) - 0.0` (one all-component vector Dirichlet);
- a **hot floor / cold lid**, with the conductive profile held on the walls — `T(xb, yb) - (1 - yb / Ly)`;
- the fluid starts **at rest** from the conductive state plus a tiny perturbation that seeds the
  instability — `u(x0, y0) - 0.0` (an all-component vector initial condition) and `T(x0, y0) - T0`.

The all-component vector `u=0` Dirichlet and initial condition both exercise multifield BC/IC paths
that this work completed (a vector field's BC/IC no longer has to be spelled out per component).

## Result

Temperature is the colour (hot floor → cold lid); the white lines are streamlines of the **computed**
velocity. From rest, the conductive layer is unstable: small perturbations grow into rising hot plumes
and sinking cold ones, and the flow organises into three counter-rotating rolls — a wide one in the
middle and a narrower one at each end — whose plumes sharpen up to $t = 0.3$, the end of the run. A mesh of size 0.03 (27,030 DOFs) and 150 steps of 0.002 give a peak
speed of $\max|u| = 25.61$ and a convective heat flux $\langle u_y T\rangle = +0.895$; the run takes about
7.5 minutes on two CPU cores. Both fields are the **actual finite-element solution** — nothing
painted in.

At the coarse resolution this tutorial used to run (mesh size 0.11, 26 steps of 0.009, about a minute,
2,398 DOFs) the same script gives $\max|u| = 25.70$ and $\langle u_y T\rangle = +0.900$: the two global numbers barely
move, but a mesh that coarse is too rough to draw the roll pattern.

## What to notice

- **One coupled solve.** Velocity, pressure and temperature are assembled and Newton-solved together;
  the buoyancy and advection cross-terms are just ordinary terms in the weak form.
- **Convection genuinely onsets.** The script starts from rest (`max|u| = 0`) and asserts the flow
  grows and carries hot fluid upward — the instability is computed, not imposed.
- **Generality by reuse.** This is the nonlinear coupled-multifield path (Navier–Stokes + two
  temperatures, combined): vector + scalar fields, mixed P2/P1 orders, transient, on a real domain.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/rayleigh_benard_2d.py:code"
    ```
