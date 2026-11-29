# Rayleigh–Bénard convection: a pot heated from below

<span class="tutorial-tag">FEM</span> [:material-download: `rayleigh_benard_2d.py`](rayleigh_benard_2d.py){ .tutorial-download download="rayleigh_benard_2d.py" }

Heat a layer of fluid from below hard enough and it stops merely conducting: hot fluid rises, cold fluid sinks,
and the layer organises into rolling convection cells. Flow and heat are coupled both ways: the temperature drives
the flow by buoyancy, and the flow carries the heat.

![A rectangular pot with the temperature in colour, from the hot floor (light) to the cold lid (dark),
and white streamlines of the computed flow: three counter-rotating convection rolls, with hot plumes
rising between them and cold ones sinking.](rayleigh_benard_2d.gif)

The computed temperature, from the hot floor (light) to the cold lid (dark), with streamlines of the computed
velocity.

## The problem

The Boussinesq equations in a closed pot, no slip on every wall, the conductive temperature profile on the
walls, starting at rest from the conductive state plus a small perturbation:

$$
\begin{aligned}
\partial_t u + (u\cdot\nabla)u &= -\nabla p + \mathrm{Pr}\,\nabla^2 u + \mathrm{Pr}\,\mathrm{Ra}\,T\,\hat e_y, \\
\nabla\cdot u &= 0, \\
\partial_t T + u\cdot\nabla T &= \nabla^2 T .
\end{aligned}
$$

## The jNO code

Velocity (P2), pressure (P1) and temperature (P1) are three unknowns in one `jno.fem`. The buoyancy carries $T$ into
the momentum equation, the advection carries $u$ into the heat equation, and both are ordinary terms:

```python
u = d.unknown.vector(2, order=2)   # velocity (P2)  ┐ Taylor-Hood
p = d.unknown.scalar(name="p")     # pressure (P1)  ┘
T = d.unknown.scalar(name="T")     # temperature (P1)

# the two-way coupling: buoyancy carries T into the momentum, advection carries u into the heat
momentum = dot(ddt(u), v) + dot(dot(grad(u), u), v) + Pr * ddot(grad(u), grad(v)) - p * div(v) - Pr * Ra * T * v[1]
heat = ddt(T) * s + dot(u, grad(T)) * s + dot(grad(T), grad(s))
fem = jno.fem([momentum, -q * div(u), heat, ...walls, ...initial conditions])
```

The no-slip condition and the initial state of the vector velocity are each one term, `u(xb, yb) - 0.0` and
`u(x0, y0) - 0.0`. `fem.solve()` marches the coupled system with one Newton solve per step.

## Result

On a mesh of size 0.03 (27,030 unknowns), 150 steps to $t=0.3$, the flow grows from rest into three
counter-rotating rolls. The script asserts that convection sets in and carries heat upward:

| quantity | value |
|---|---|
| peak speed $\max\lvert u\rvert$ | 25.61 |
| convective heat flux $\langle u_y T\rangle$ | +0.895 |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/rayleigh_benard_2d.py:code"
    ```
