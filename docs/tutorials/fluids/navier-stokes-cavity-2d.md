# Lid-driven cavity: transient Navier–Stokes

<span class="tutorial-tag">FEM</span> [:material-download: `navier_stokes_cavity_2d.py`](navier_stokes_cavity_2d.py){ .tutorial-download download="navier_stokes_cavity_2d.py" }

A box of fluid at rest; its lid is suddenly set sliding. The moving lid drags the fluid round into one large
vortex that spins up until the flow is steady, with a small eddy in a bottom corner.

![Animation: from a fluid at rest, the moving lid spins up a single large recirculating vortex whose centre
sits above the middle and toward the moving-lid side, with a small eddy in the bottom-right corner; the colour
is the speed, from dark (still) to light (the lid), with white streamlines.](navier_stokes_cavity_2d.gif)

The speed of the computed P2 velocity, $t=0$ to $8$, with streamlines from the same start points in every frame.

## The problem

Incompressible Navier–Stokes at $\mathrm{Re}=UL/\nu=200$, starting from rest, no slip on the walls:

$$\partial_t\mathbf u + (\mathbf u\!\cdot\!\nabla)\mathbf u - \nu\,\Delta\mathbf u + \nabla p = 0,\qquad \nabla\!\cdot\mathbf u = 0 .$$

## The jNO code

The convective term $(\mathbf u\cdot\nabla)\mathbf u$ is the unknown contracted with itself, a true nonlinearity.
`jno.fem` detects it and builds the Newton tangent by automatic differentiation; the initial condition makes the
problem transient:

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

`fem.solve()` marches with backward Euler and one Newton solve per step, and returns the trajectory. The saddle
system has no pressure diagonal, so the linear solver is a direct one:

```python
traj = np.asarray(fem.solve(linear=jno.solve.lu()).eval())   # (time levels, dofs)
```

## Result

On a mesh of size 0.025 (17,053 unknowns), 80 steps of 0.1: the last step changes the state by
$2.7\times10^{-3}$ (relative), so the flow is steady. The centre-line $u_x$ is $+0.249$ in the top third and $-0.070$
in the bottom third, and the vortex centre sits off-centre towards the moving lid, a convective effect.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/navier_stokes_cavity_2d.py:code"
    ```
