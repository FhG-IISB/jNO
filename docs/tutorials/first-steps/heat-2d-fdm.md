# Transient heat with finite differences

<span class="tutorial-tag">FDM</span> [:material-download: `heat_2d_fdm.py`](heat_2d_fdm.py){ .tutorial-download download="heat_2d_fdm.py" }

The heat equation $u_t = \nu\,\Delta u$ on the unit square with $u = 0$ on the boundary and
$u_0 = \sin(\pi x)\sin(\pi y)$, whose exact solution decays as
$u = e^{-2\nu\pi^2 t}\sin(\pi x)\sin(\pi y)$. Solved through `jno.fdm` by the method of lines.

![The temperature field on the unit square in plasma colours: a bright central bump that decays and darkens towards zero over t = 0 to 0.5, on a fixed colour scale from 0 to 1.](heat_2d_fdm.gif)

The animation shows 61 frames of the computed trajectory (200 steps) on one fixed colour scale.

## Result

The initial $\sin(\pi x)\sin(\pi y)$ bump decays smoothly under the method-of-lines march (peak
$1 \to \approx 0.61$ by $t = 0.5$). On a mesh of size $0.02$ (3016 nodes, 200 steps, a few seconds on a CPU)
the final field matches the analytic decay to rel-$L^2 \approx 8.5\times10^{-4}$; the coarser size $0.06$
(380 nodes) gives $2.6\times10^{-3}$.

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
u0 = jno.np.sin(np.pi * xi) * jno.np.sin(np.pi * yi)

traj = np.asarray(jno.fdm([ui.t - nu * (ui.xx + ui.yy), u(xb, yb) - 0.0, u(xi, yi) - u0]).solve())  # (steps, nodes)
```

## What to notice

- `.solve()` marches by the **method of lines**, reusing the same semidiscrete time-stepper `jno.fem`
  uses — no new time-integration code — and returns the trajectory `(n_steps, N)`.
- The time window and the number of steps are inferred from `domain.time`; the IC supplies the initial state.
- The final field is audited against the analytic decay
  (rel-$L^2 \approx 8.5\times10^{-4}$ at $t = 0.5$).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/first-steps/heat_2d_fdm.py:code"
    ```
