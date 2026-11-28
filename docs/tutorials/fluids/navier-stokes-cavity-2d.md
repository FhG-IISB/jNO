# Lid-driven cavity: transient Navier–Stokes

<span class="tutorial-tag">FEM</span> [:material-download: `navier_stokes_cavity_2d.py`](navier_stokes_cavity_2d.py){ .tutorial-download download="navier_stokes_cavity_2d.py" }

The canonical viscous-flow benchmark — and a genuinely **nonlinear** one. The fluid starts at rest;
the top lid is set impulsively in motion and drives a recirculating vortex that spins up to steady
state, governed by the incompressible Navier–Stokes equations:

$$\partial_t\mathbf u + (\mathbf u\!\cdot\!\nabla)\mathbf u - \nu\,\Delta\mathbf u + \nabla p = 0,\qquad \nabla\!\cdot\mathbf u = 0,\qquad \mathrm{Re}=\tfrac{UL}{\nu}=200.$$

![Animation: from a fluid at rest, the moving lid spins up a single large recirculating vortex whose centre
sits above the middle and toward the moving-lid side, with a small eddy in the bottom-right corner; the colour
is the speed, from dark (still) to light (the lid), with white streamlines.](navier_stokes_cavity_2d.gif)

The colour is the speed of the computed P2 velocity at the mesh vertices, and the white lines are streamlines
traced through it (linearly interpolated onto a grid, from the same start points in every frame, so they move
continuously). The scale saturates at 0.6, so only the thin layer under the lid, where the speed rises to 1,
is clipped. 81 frames, $t = 0$ to $8$.

## The convective term is the whole point

`(u·∇)u` is written `dot(dot(grad(u), u), v)` — the unknown contracted **with itself**, a true
nonlinearity (unlike the bilinear `ddot(grad(u), grad(v))`, which is trial × *test*). `jno.fem`
detects this and routes the coupled system to its nonlinear operator, with the Jacobian from
autodiff:

```python
grad = lambda w: jno.np.jacobian(w, [x, y])
div = lambda w: jno.np.trace(grad(w))
dot, ddot = jno.np.inner, lambda a, b: jno.np.inner(a, b, n_contract=2)
dt = lambda w: w.bind(x=x, y=y, t=t).t

fem = jno.fem(
    [
        dot(dt(u), v) + dot(dot(grad(u), u), v) + NU * ddot(grad(u), grad(v)) - p * div(v),  # momentum
        -q * div(u),  # continuity
        u(xb, yb)[0] - lid,  # the moving lid on top, no slip elsewhere
        u(xb, yb)[1] - 0.0,
        p.pin(),  # fix the pressure level
        u(*ci) - 0.0,  # start from rest
    ]
)
assert fem.is_transient and not fem.is_linear  # the convective term (u.grad)u makes it nonlinear
```

## `fem.solve()` does the implicit stepping

`fem.solve()` integrates the nonlinear transient system itself — **backward Euler with a Newton solve
per step** — and returns the differentiable forward trajectory; `.eval()` reads the concrete trajectory,
one DOF vector per time level:

```python
traj = np.asarray(fem.solve(linear=jno.solve.lu()).eval())   # (time levels, dofs)
```

The momentum and continuity rows form a saddle system with no pressure diagonal, so `lu()` is the right
linear solver here (without it jNO warns that the default Jacobi-BiCGStab can return a pressure with no
correct digits); it also makes the run much faster.

## Result

From rest, a primary vortex spins up; at Re=200 its centre sits **off-centre** (a convective effect —
Stokes flow would be symmetric) and secondary **corner eddies** appear at the bottom — the textbook cavity
structure. On a mesh of size 0.025 (17,053 DOFs) with 80 steps of 0.1 the run takes about two minutes; the
last step changes the state by $2.7\times10^{-3}$ (relative) and the centre-line $u_x$ is $+0.249$ in the top
third and $-0.070$ in the bottom third. On the coarse mesh this tutorial used to run (size 0.045, 32 steps of
0.25, 5,894 DOFs) the same script gives $6.9\times10^{-3}$, $+0.261$ and $-0.064$.

## What to notice

- **The convection is actually solved.** The convective term is detected as nonlinear, so `fem.solve`
  drives a Newton iteration on it (Taylor–Hood P2/P1, autodiff Jacobian) rather than dropping it into
  a linear solve. Steady and transient both work.
- **No hand-rolled stepping** — `fem.solve()` does the backward-Euler + Newton implicit stepping
  internally; you just read the returned trajectory.
- **Verified by physics:** the flow reaches steady state (the last frames stop changing) and shows a
  genuine recirculation — the centre-line $u_x$ is $+$ near the lid and $-$ near the floor.

## Scope note

This is a **closed** (lid-driven) flow, so it is all-Dirichlet and needs no outflow boundary. Open
flows with **vortex shedding** (a cylinder in a channel) additionally need a *natural outflow*
boundary — a current jno.fem gap — and, for a developed von Kármán street, long time integration on
a fine wake mesh; in 3D that is beyond a single 8 GB GPU. The nonlinear Navier–Stokes machinery
shown here is the prerequisite for all of that.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/navier_stokes_cavity_2d.py:code"
    ```
