# Transient heat with finite differences

<span class="tutorial-tag">FDM</span> [:material-download: `heat_2d_fdm.py`](heat_2d_fdm.py){ .tutorial-download download="heat_2d_fdm.py" }

The heat equation $u_t = \nu\,\Delta u$ on the unit square with $u = 0$ on the boundary, started from a
rough patchwork of hot and cold spots: a sum of 64 sine modes $\sin(m\pi x)\sin(n\pi y)$, $m, n = 1..8$,
with random amplitudes. Each mode decays on its own, at the rate $\nu\pi^2(m^2+n^2)$, so the exact solution
is the same sum with every amplitude multiplied by its exponential: the fine modes die first, and the field
smooths into the single bump of the slowest mode. Solved through `jno.fdm` by the method of lines.

![The temperature as a lit 3-D surface over the unit square, coloured on a diverging scale (hot red, cold blue, zero pale yellow). It starts as a rough landscape of peaks and dips; within a few hundredths of a time unit the small features flatten, and by t = 0.8 one smooth hill remains.](heat_2d_fdm.gif)

The animation shows 63 frames of the computed trajectory (400 steps to $t = 0.8$), denser at the start
where the field changes fastest; height and colour are both the temperature, on one fixed scale.

## Result

On a mesh of size $0.02$ (3016 nodes, 400 steps, a few seconds on a CPU) the computed field matches the
sum of decayed modes to rel-$L^2 = 2.4\times10^{-3}$ at $t = 0.02$, while the fine modes still matter,
and to $8.7\times10^{-4}$ at $t = 0.8$.

## The initial condition is a constraint

As in `jno.fem`, a problem is transient exactly when it carries an initial condition — and the IC is
*found from the constraints* (`u(xi, yi) - u0`, with `xi, yi` the `"initial"` region), never a config
flag. The time window and step count come from `domain.time = (t0, t1, n)`, and the `u.t` term marks
the time derivative:

```python
d = jno.shape.rect(0, 0, 1, 1, size=0.02).domain(time=(0.0, T, steps))
x, y, t = d.variable("interior", split=True)
xb, yb, _ = d.variable("boundary", split=True)
xi, yi, _ = d.variable("initial", split=True)  # the t = 0 slice

u = d.unknown()
ui = u.bind(x=x, y=y, t=t)
u0 = sum(a * jno.np.sin(m * np.pi * xi) * jno.np.sin(n * np.pi * yi) for a, (m, n) in zip(amp, modes))

traj = np.asarray(jno.fdm([ui.t - nu * (ui.xx + ui.yy), u(xb, yb) - 0.0, u(xi, yi) - u0]).solve())  # (steps, nodes)
```

## What to notice

- `.solve()` marches by the **method of lines**, reusing the same semidiscrete time-stepper `jno.fem`
  uses — no new time-integration code — and returns the trajectory `(n_steps, N)`.
- The time window and the number of steps are inferred from `domain.time`; the IC supplies the initial state.
- An initial condition is any expression in the initial points: here a Python `sum` over 64 modes.
- The field is audited against the exact sum of decayed modes at an early and the final time.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/first-steps/heat_2d_fdm.py:code"
    ```
