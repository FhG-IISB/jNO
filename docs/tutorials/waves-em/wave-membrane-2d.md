# A vibrating membrane: the wave equation

<span class="tutorial-tag">FEM</span> [:material-download: `wave_membrane_2d.py`](wave_membrane_2d.py){ .tutorial-download download="wave_membrane_2d.py" }

A square drum head, clamped on all four edges, plucked into its fundamental mode and released:
$u_{tt}=c^2\Delta u$ with $u=0$ on the boundary. This is the first **second-order-in-time** FEM
problem: the unknown carries a *second* time derivative `ub.tt`, which `jno.fem` reduces to a
first-order system in $y=[u,\,v{=}u_t]$.

![Animation of the membrane displacement as a 3-D surface over one period: the plucked hump sinks, passes through flat, swings to the opposite side and returns, on one fixed colour and height range.](wave_membrane_2d.gif)

The animation is the computed displacement at each of the 120 time steps of the period, drawn as a surface
over the drum head (each triangle coloured by its mean value). The colour range and the height range are
fixed and symmetric, so the swing between the two signs is the whole motion.

## A second time derivative and two initial conditions

`ub.tt` makes the form second order; a second-order problem needs **two** initial conditions, the
displacement and the velocity. The velocity condition binds the `"initial"`-slice coordinates **and
time**, so its `.t` carries its region on the temporal variable:

```python
fem = jno.fem(
    [
        ub.tt * vb + C**2 * jno.np.inner(grad(u), grad(v)),  # int u_tt phi + c^2 grad u . grad phi = 0
        u(*b) - 0.0,
        u(*ci) - jno.np.sin(np.pi * ci[0]) * jno.np.sin(np.pi * ci[1]),  # plucked
        u.bind(x=ci[0], y=ci[1], t=ci[2]).t - 0.0,  # released from rest
    ]
)
```

## `fem.solve()` steps with $\theta=\tfrac12$, not backward Euler

The augmented block has state $y=[u;v]$ of size $2N$, split with `fem.offsets`. `fem.solve()` integrates it
itself with the energy-conserving **trapezoidal rule** ($\theta=\tfrac12$), not plain backward Euler, which
(unlike the parabolic first-order case) would spuriously damp an undamped membrane. For a transient solve
the result is a differentiable *trace node*, so the trajectory (one $y$ per step) is read through a minimal
crux and split into displacement and velocity:

```python
N = fem.offsets[1]  # the state is [u; u_t]: displacement first
sol = fem.solve()
state = np.asarray(jno.core([sol.mse]).eval([sol]))  # (steps + 1, 2N)
U, V = state[:, :N], state[:, N:]
```

The energy check $E=\tfrac12 v^\top M v+\tfrac12 u^\top K u$ takes the mass and stiffness blocks straight
from `fem.M` and `fem.operator.A`. The run uses double precision: with `float32`, `jno.fem` warns that the
frequencies of a second-order problem can be several percent wrong.

## What to notice

- `ub.tt` triggers the second-order route; `.t` on the initial slice is the velocity. The state is
  `y = [u; v]`.
- On a mesh of size 0.02 (6032 DOFs, 120 steps per period) the centre node follows the analytic standing
  wave $\sin(\pi x)\sin(\pi y)\cos(\omega t)$, $\omega=c\pi\sqrt2$, to a relative $L^2$ error of
  $4.5\times10^{-5}$ over a full period.
- The amplitude after one period is conserved ($\|u(T)\|/\|u(0)\|=1.00000$): the trapezoidal rule does not bleed energy from an
  undamped wave (Newmark average acceleration; Newmark 1959).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/wave_membrane_2d.py:code"
    ```
