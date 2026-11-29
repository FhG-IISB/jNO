# A Burgers shock

<span class="tutorial-tag">FVM</span> [:material-download: `burgers_shock_fvm.py`](burgers_shock_fvm.py){ .tutorial-download download="burgers_shock_fvm.py" }

Fast fluid runs into slow fluid and piles up into a shock, the simplest model of a traffic jam or a breaking
wave. The shock must move at exactly the speed conservation dictates.

![A moving step: the computed cell values of Burgers' equation as a filled orange curve, 1 behind the shock and 0 ahead of it, with the exact step as a thin dashed line; the shock moves right from x = 0.2 to x = 0.5 over t = 0 to 0.6 and stays a few cells wide.](burgers_shock_fvm.gif)

The cell values on 200 cells from $t=0$ to $0.6$, with the exact step dashed.

## The problem

The inviscid Burgers equation with a jump from 1 to 0:

$$u_t + \left(\tfrac12 u^2\right)_x = 0,\qquad u(x,0)=\begin{cases}1 & x<0.2\\ 0 & x>0.2\end{cases}$$

The Rankine–Hugoniot condition moves the shock at $(1+0)/2$, so it sits at $x_0+t/2$.

## The jNO code

The flux in conservation form, `(ui * ui / 2).d(x, ...)`, is what moves the shock at the right speed. The march is
explicit SSPRK3, and `cfl=` chooses the substeps of every step from the spectral radius of the operator:

```python
prob = jno.fvm(
    [
        ui.t + (ui * ui / 2).d(x, scheme=jno.fv(limiter="minmod")),
        u(xl) - 1.0,
        u(xi) - (1.0 - jno.np.tanh(1e4 * (xi - 0.2))) / 2,
    ]
)
traj = np.asarray(prob.solve(time=jno.solve.erk("ssprk3", cfl=0.5)))
```

## Result

The shock is at $x_0+t/2$ to within one cell, and with the TVD limiter the solution stays within $[0,1]$.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/burgers_shock_fvm.py:code"
    ```
