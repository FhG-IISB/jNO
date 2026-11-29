# Mach 3 flow over a forward-facing step

<span class="tutorial-tag">FVM</span> [:material-download: `forward_facing_step_fvm.py`](forward_facing_step_fvm.py){ .tutorial-download download="forward_facing_step_fvm.py" }

A supersonic wind tunnel, 3 long and 1 high, with a step 0.2 high on its floor. Gas at Mach 3 hits the step and
forms a curved bow shock in front of it; where that shock meets the ceiling it splits at a triple point into a
Mach stem, and reflected shocks bounce between the ceiling and the step.

![Numerical schlieren of the density in the Mach 3 tunnel from t = 0 to t = 4: a curved bow shock builds up in front of the step, meets the ceiling shock at a triple point, and a reflected shock bounces between the step top and the ceiling.](forward_facing_step_fvm.gif)

Numerical schlieren of the computed density, $1-\exp(-|\nabla\rho|/g_0)$: dark where the density changes fast.

## The problem

The 2-D Euler equations of an ideal gas, $\gamma=1.4$, started impulsively in the Mach 3 stream:

$$\mathbf q_t + \mathbf F(\mathbf q)_x + \mathbf G(\mathbf q)_y = 0,\qquad \mathbf q=(\rho,\ \rho u,\ \rho v,\ E),\qquad p=(\gamma-1)\left(E-\tfrac12\rho|\mathbf u|^2\right),$$

with slip walls $(\rho u,\rho v)\cdot\mathbf n=0$ on the floor, the step and the ceiling, the free stream at the
inlet and nothing at the outlet.

## The jNO code

One function builds the whole problem: a four-component unknown, the two fluxes as stacked vectors, and a slip
term on every wall edge. It is reused for the three checks and the step:

```python
q = d.unknown.vector(4)
qi = q.bind(x=x, y=y, t=t)
rho, mx, my, E = qi[0], qi[1], qi[2], qi[3]
u, v = mx / rho, my / rho
p = (GAMMA - 1) * (E - 0.5 * (mx * u + my * v))
Fx = stack([mx, mx * u + p, my * u, u * (E + p)], axis=-1)  # axis=-1: the components of every point
Fy = stack([my, mx * v, my * v + p, v * (E + p)], axis=-1)
s = jno.fv(flux="rusanov", limiter="venkat")
terms = [qi.t + Fx.d(x, scheme=s) + Fy.d(y, scheme=s), q(*ci) - (start or free)(ci)]
...
for edge in walls:  # slip: (rho u, rho v) . n = 0
    xb, yb, _ = d.variable(edge, split=True)
    n, qb = d.variable(edge, normals=True), q.bind(x=xb, y=yb)
    terms.append(qb[1] * n[..., 0] + qb[2] * n[..., 1])
return jno.fvm(terms)
```

## Result

The same `euler` problem is first run on three cases with exact answers:

| check | computed | exact |
|---|---|---|
| closed tube: drift of mass, momentum, energy | $10^{-15}$ | 0 |
| normal shock reflected by a wall: $p/p_\infty$, $\rho/\rho_\infty$ | 17.206, 4.492 | 17.208, 4.492 (Rankine–Hugoniot) |
| $15^\circ$ ramp: shock angle, $p/p_\infty$, $\rho/\rho_\infty$ | $32.21^\circ$, 2.822, 2.008 | $32.24^\circ$, 2.822, 2.032 ($\theta$-$\beta$-$M$) |

On the step, $37\,372$ cells up to $t=4$, the density stays in $[0.127,\ 8.411]$.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/forward_facing_step_fvm.py:code"
    ```
