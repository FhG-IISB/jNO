# A Burgers shock

<span class="tutorial-tag">FVM</span> [:material-download: `burgers_shock_fvm.py`](burgers_shock_fvm.py){ .tutorial-download download="burgers_shock_fvm.py" }

An inviscid Burgers shock from $u = 1 \mid 0$, marched with `jno.solve.erk("ssprk3", cfl=0.5)`.

![A moving step: the computed cell values of Burgers' equation as a filled orange curve, 1 behind the shock and 0 ahead of it, with the exact step as a thin dashed line; the shock moves right from x = 0.2 to x = 0.5 over t = 0 to 0.6 and stays a few cells wide.](burgers_shock_fvm.gif)

The animation shows the cell values at each of the $101$ saved times, $t = 0$ to $0.6$, on $200$ cells; the thin dashed line is the exact solution, the step at $x_0 + t/2$.

## Result

The shock is at $x_0 + t/2$, the Rankine-Hugoniot position, to within one cell, and the solution stays within $[0, 1]$.

## The script

```python
--8<-- "tutorials/fluids/burgers_shock_fvm.py:code"
```

## What to notice

- The conservation form `(ui*ui/2).d(x, ...)` is what moves the shock at the right speed. `ui*ui.x` is evaluated with the volume gradient and warns that it is not conservative.
- `cfl=` chooses the substeps of every step from the spectral radius of the first-order operator: the classical Courant number for upwinding.
- SSPRK3 with a TVD limiter keeps the total variation from growing.

See [Finite Volume Method](../../methods/fvm.md) for how each term is read.
