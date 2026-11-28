# A struck drum: the wave equation on a disk

<span class="tutorial-tag">FEM</span> [:material-download: `wave_membrane_2d.py`](wave_membrane_2d.py){ .tutorial-download download="wave_membrane_2d.py" }

A round drum head, clamped on its rim, struck off-centre with a narrow smooth bump and released from rest:
$u_{tt}=c^2\Delta u$ with $u=0$ on the rim. A bump excites many modes at once, so the ripples travel, reflect off
the rim and interfere. This is the first **second-order-in-time** FEM problem: the unknown carries a *second*
time derivative `ub.tt`, which `jno.fem` reduces to a first-order system in $y=[u,\,v{=}u_t]$.

![Animation of a struck circular drum as a 3-D surface: the bump splits into two ring waves that run to the rim, reflect, cross and interfere, on one fixed colour and height range.](wave_membrane_2d.gif)

The animation is the computed displacement at every 4th of the 476 time steps (120 frames), drawn as a surface over the disk
(the thin circle is the clamped rim). The colour range is symmetric and clipped at the 99.5 % quantile of $|u|$, so
the strike itself saturates and the ripples show; the height range is the full amplitude. Both are fixed for
every frame. The displacement is interpolated linearly onto a polar grid so the rim is round; that is the
exact shape of the P1 field.

## A second time derivative and two initial conditions

`ub.tt` makes the form second order; a second-order problem needs **two** initial conditions, the
displacement and the velocity. The velocity condition binds the `"initial"`-slice coordinates **and
time**, so its `.t` carries its region on the temporal variable:

```python
fem = jno.fem(
    [
        ub.tt * vb + C**2 * jno.np.inner(grad(u), grad(v)),  # int u_tt phi + c^2 grad u . grad phi = 0
        u(*b) - 0.0,
        u(*ci) - jno.np.exp(-((ci[0] - R0) ** 2 + ci[1] ** 2) / (2 * S**2)),  # the strike
        u.bind(x=ci[0], y=ci[1], t=ci[2]).t - 0.0,  # released from rest
    ]
)
```

## `fem.solve()` steps with $\theta=\tfrac12$, not backward Euler

The augmented block has state $y=[u;v]$ of size $2N$, split with `fem.offsets`. `fem.solve()` integrates it
itself with the energy-conserving **trapezoidal rule** ($\theta=\tfrac12$), not plain backward Euler, which
(unlike the parabolic first-order case) would spuriously damp an undamped membrane. For a transient solve
the result is a differentiable *trace node*, so the trajectory (one $y$ per step) is read through a minimal
crux:

```python
N = fem.offsets[1]  # the state is [u; u_t]: displacement first
sol = fem.solve()
U = np.asarray(jno.core([sol.mse]).eval([sol]))[:, :N]  # (steps + 1, N)
```

The run uses double precision: with `float32`, `jno.fem` warns that the frequencies of a second-order problem
can be several percent wrong.

## The exact solution: a Bessel series

On the unit disk the modes are $J_m(k_{mn}r)\cos m\theta$ and $J_m(k_{mn}r)\sin m\theta$ with
$J_m(k_{mn})=0$, and with zero initial velocity

$$u(r,\theta,t)=\sum_{m,n}J_m(k_{mn}r)\,\bigl(a_{mn}\cos m\theta+b_{mn}\sin m\theta\bigr)\cos(c\,k_{mn}t).$$

The zeros come from `scipy.special.jn_zeros`; the coefficients are the projection of the strike onto the modes
by numerical quadrature (the strike lies on the axis $\theta=0$, so every $b_{mn}$ vanishes). The series is cut at
$k<80$, far past the bump's spectrum $e^{-k^2s^2/2}$: it reproduces the strike itself to $1\times10^{-7}$, far below the
FEM error, so what is left is the discretisation.

## What to notice

- On a mesh of size 0.015 (32 868 DOFs) with 476 steps over $t\in[0,2]$ (two diameters of travel), the FEM
  solution follows the series with a relative $L^2$ error of $8\times10^{-3}$, $1.4\times10^{-2}$ and $3.5\times10^{-2}$ at $t=0.5$, $1$ and $2$ (the error grows
  with time, as the phase error of the P1 space and of the trapezoidal rule accumulates).
- `ub.tt` triggers the second-order route; `.t` on the initial slice is the velocity. The state is
  `y = [u; v]`.
- The trapezoidal rule does not bleed energy from an undamped wave (Newmark average acceleration; Newmark 1959).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/wave_membrane_2d.py:code"
    ```
