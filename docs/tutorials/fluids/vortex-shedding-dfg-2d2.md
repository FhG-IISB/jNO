# Vortex shedding at Re = 100 (DFG 2D-2)

<span class="tutorial-tag">FEM</span> [:material-download: `vortex_shedding_dfg_2d2.py`](vortex_shedding_dfg_2d2.py){ .tutorial-download download="vortex_shedding_dfg_2d2.py" }

The [2D-1 tutorial](navier-stokes-cylinder-dfg.md) solves the *steady* cylinder at Re = 20. Drive it
three times harder and the wake goes unstable: a von Kármán street, shedding at a frequency the
benchmark publishes. This is the external check on the stabilised-flow work — it exercises the vector
Laplacian, `dom.cell_metric` and `jno.solve.bdf2()` in one run, against a number nobody in this repo
chose.

$$\partial_t\mathbf u + (\mathbf u\!\cdot\!\nabla)\mathbf u - \nu\Delta\mathbf u + \nabla p = 0,\qquad \mathrm{St} = \frac{f D}{U_\text{mean}},\qquad \mathrm{St}_\text{ref}\approx 0.30$$

Configuration is Schäfer & Turek (1996), benchmark 2D-2.

![Vorticity through one shedding cycle: alternating vortices form on the cylinder and convect down the
channel as a von Karman street.](vortex_shedding_dfg_2d2.gif)

Vorticity `ω = ∂v/∂x − ∂u/∂y`, computed from the P1 element gradients — the exact derivative of the
velocity the run solved for, one value per cell, averaged to the nodes with the cell areas as weights so it
can be shaded smoothly. The animation is the last shedding cycle of the fine run below (6 s of flow, one
frame per two time steps). The colour range is set from the **wake** (`x > 0.35`), so the attached shear
layer on the cylinder, which is far stronger, saturates.

## Why the Strouhal number and not the drag

The 2D-1 tutorial reads drag and lift as the **reaction** conjugate to the cylinder's no-slip
constraint: `fem.eval` assembles the momentum residual with no essential elimination, and the sum over
the constrained DOFs is the force. That is the accurate route to a force from an FE solution — and it
is **steady-only**. The transient path publishes no free (pre-Dirichlet) residual, so `fem.eval`
refuses here.

The Strouhal number needs no forces. It is the frequency of the transverse velocity at a fixed point
in the wake, read straight out of the trajectory — so this benchmark is reachable anyway.

## Measured

Equal-order P1/P1, BDF2, quasi-static `tau`. `St` converges **monotonically from below** under both
mesh and step refinement:

| mesh size | DOFs | `dt` | scheme | St | vs 0.30 |
|---|---|---|---|---|---|
| 0.040 | 2,778 | 0.005 | BDF2 | 0.2660 | −11.3 % |
| 0.030 | 4,512 | 0.005 | BDF2 | 0.2730 | −9.0 % |
| 0.022 | 7,767 | 0.005 | BDF2 | 0.2752 | −8.3 % |
| 0.016 | 13,812 | 0.005 | BDF2 | 0.2827 | −5.8 % |
| 0.022 | 7,767 | **0.0025** | BDF2 | 0.2862 | −4.6 % |
| 0.016 | 13,812 | 0.0025 | BDF2 | 0.2899 | −3.4 % |
| **0.010** | **42,216** | **0.0025** | **BDF2** | **0.2930** | **−2.3 %** |

Halving `dt` at fixed mesh moves `St` about as much as refining the mesh at fixed `dt`, so **neither**
error dominates — even the last row (the one the script above runs and the animation shows; 1,827 s on
the CPU) is coarse in both, and the remaining 2.3 % is consistent with that rather than with a defect in
the formulation. The first five rows were measured with an earlier mesher; with the current one, mesh size
0.022 gives 9,423 DOFs and, at `dt` = 0.005 (1200 steps, about five minutes on the CPU), St = 0.2832.

## BDF2 versus backward Euler, on a real problem

Same mesh, same step, only the time scheme changed:

| scheme | St |
|---|---|
| backward Euler (θ = 1) | 0.2712 |
| **BDF2** | **0.2752** |

Backward Euler is more damped, so it under-predicts the shedding frequency. This is the L-stable
first-order scheme losing to the L-stable second-order one on exactly the quantity that a damped
scheme distorts — the [time-scheme note](../../methods/solvers/transient.md#transient-problems) makes the same argument
on a heat problem, and here it costs 1.5 % of a benchmark number.

## A quasi-static residual, named as one

A fully consistent transient `tau` puts `u_t` in the momentum strong residual. That makes the
stabilisation a **state-dependent mass** `c(u)·u_t`. `jno.solve.bdf2()` marches such a mass (in its
non-conservative form, second order in time), but this tutorial keeps the quasi-static residual it was
built with — a real approximation, named as one. Whether the consistent form moves the Strouhal number
has not been measured.

## Scope

- **St is still 2.3 % low** at the finest configuration run, and converging. This is not a converged
  benchmark result and is not presented as one.
- **Drag and lift are not reported** — see above. That is a jNO capability gap, not a choice.
- The wake probe sits at one point; `St` from zero crossings over the second half of the trajectory
  assumes the transient has died out by then, which the swing amplitude supports but does not prove.
- `tau` carries `2/Δt` and so assumes the fixed grid from `domain(time=…)`. It is wrong under
  `jno.solve.adaptive()`.
- `linear=jno.solve.lu(backend="host")` is not cosmetic: the device sparse factorisation ran out of
  cuSolver memory at 4,512 DOFs on an 8 GB card, and the host route was also **3.8× faster** here.

## The stabilised momentum and continuity terms

```python
G = d.cell_metric
tau = jno.lag(((2 / dt) ** 2 + dot(u, dot(G, u)) + C_I * NU**2 * ddot(G, G)) ** -0.5)
r_m = adv(u, u) - NU * jno.np.laplacian(u, [x, y]) + grad(p)
momentum = dot(ddt(u), v) + dot(adv(u, u), v) + NU * ddot(grad(u), grad(v)) - p * div(v) + tau * dot(adv(v, u), r_m)
continuity = -q * div(u) - tau * dot(grad(q), r_m)
```

SUPG is the `+ tau * dot(adv(v, u), r_m)` in the momentum row and PSPG the `- tau * dot(grad(q), r_m)` in the
continuity row, as in the [stabilised-flow tutorial](navier-stokes-stabilised-2d.md).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/vortex_shedding_dfg_2d2.py:code"
    ```
