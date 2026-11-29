# Vortex shedding at Re = 100 (DFG 2D-2)

<span class="tutorial-tag">FEM</span> [:material-download: `vortex_shedding_dfg_2d2.py`](vortex_shedding_dfg_2d2.py){ .tutorial-download download="vortex_shedding_dfg_2d2.py" }

The [cylinder in a channel](navier-stokes-cylinder-dfg.md), driven five times harder. At $\mathrm{Re}=100$ the wake
goes unstable and sheds vortices from alternate sides: a von Kármán street, the pattern behind bridge piers and
the reason wires sing in the wind. The benchmark of Schäfer & Turek (1996) publishes its frequency.

![Vorticity through one shedding cycle: alternating vortices form on the cylinder and convect down the
channel as a von Karman street.](vortex_shedding_dfg_2d2.gif)

The vorticity $\omega=\partial_x v-\partial_y u$ of the computed velocity over the last shedding cycle. The colour
range is set from the wake, so the attached shear layers saturate.

## The problem

Incompressible Navier–Stokes, DFG configuration 2D-2. The shedding frequency $f$ is reported as the Strouhal number:

$$\partial_t\mathbf u + (\mathbf u\!\cdot\!\nabla)\mathbf u - \nu\Delta\mathbf u + \nabla p = 0,\qquad \nabla\!\cdot\mathbf u=0,\qquad \mathrm{St} = \frac{f D}{U_\text{mean}},\qquad \mathrm{St}_\text{ref}\approx 0.30 .$$

## The jNO code

Equal-order P1/P1 with SUPG/PSPG, marched with `jno.solve.bdf2()`. The transient $\tau$ carries the step $2/\Delta t$:

```python
G = d.cell_metric
tau = jno.lag(((2 / dt) ** 2 + dot(u, dot(G, u)) + C_I * NU**2 * ddot(G, G)) ** -0.5)
r_m = adv(u, u) - NU * jno.np.laplacian(u, [x, y]) + grad(p)
momentum = dot(ddt(u), v) + dot(adv(u, u), v) + NU * ddot(grad(u), grad(v)) - p * div(v) + tau * dot(adv(v, u), r_m)
continuity = -q * div(u) - tau * dot(grad(q), r_m)
```

The Strouhal number is the frequency of the transverse velocity at a fixed point in the wake, read from the
trajectory.

## Result

St converges from below under both mesh and step refinement:

| mesh size | unknowns | $\Delta t$ | St | against 0.30 |
|---|---|---|---|---|
| 0.040 | 2,778 | 0.005 | 0.2660 | −11.3 % |
| 0.022 | 7,767 | 0.005 | 0.2752 | −8.3 % |
| 0.016 | 13,812 | 0.0025 | 0.2899 | −3.4 % |
| 0.010 | 42,216 | 0.0025 | 0.2930 | −2.3 % |

On the same mesh and step, backward Euler gives St = 0.2712 against BDF2's 0.2752: the more damped first-order
scheme under-predicts the frequency.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/vortex_shedding_dfg_2d2.py:code"
    ```
