# Flow past a cylinder (DFG 2D-1)

<span class="tutorial-tag">FEM</span> [:material-download: `navier_stokes_cylinder_dfg.py`](navier_stokes_cylinder_dfg.py){ .tutorial-download download="navier_stokes_cylinder_dfg.py" }

Steady flow past a cylinder in a channel at $\mathrm{Re}=20$: the DFG benchmark of Schäfer & Turek (1996). The
fluid splits around the cylinder and closes up behind a short recirculation bubble. The drag, the lift and the
pressure drop are checked against the published reference values.

![The pressure around a cylinder in a channel at Re = 20, highest (purple) at the front of the cylinder and
near zero behind it, with black streamlines of the velocity: the flow splits around the cylinder and closes
up behind a short recirculation bubble.](navier_stokes_cylinder_dfg.png)

The computed pressure (zero at the outlet) and streamlines, for $x\le1.2$.

## The problem

Steady incompressible Navier–Stokes, a parabolic inflow, no slip on the walls and the cylinder, and a free
outlet:

$$(\mathbf{u}\cdot\nabla)\mathbf{u} - \nu\,\Delta\mathbf{u} + \nabla p = 0,\qquad \nabla\cdot\mathbf{u}=0 .$$

The force coefficients are $c_{D,L}=2F_{D,L}/(\bar U^2 D)$.

## The jNO code

Only the inlet, the walls and the cylinder carry terms. An untagged boundary is do-nothing, the traction-free
outflow this problem wants, and it also fixes the pressure level, so no `p.pin()` is needed.

The forces are reactions. `fem.eval(term, u)` assembles the momentum residual with no essential condition
applied, so its sum over the cylinder's constrained unknowns is the force that holds the cylinder in place:

```python
free = np.asarray(fem.eval(momentum, sol))
scale = 2 / (UMEAN**2 * DIA)
cD = -scale * free[fem.region_dofs("arc", field=u, component=0)].sum()
cL = -scale * free[fem.region_dofs("arc", field=u, component=1)].sum()
```

The reaction is conjugate to the constraint, so it is more accurate than integrating the stress over the surface,
which differentiates the solution.

## Result

Taylor–Hood P2/P1 on a mesh of size 0.012, refined to 0.0025 on the cylinder (89,380 unknowns):

| quantity | jNO | reference | error |
|---|---|---|---|
| $c_D$ | 5.57763 | 5.57953523384 | 0.03 % |
| $\Delta p$ | 0.11753 | 0.11752016697 | 0.01 % |
| $c_L$ | 0.01060 | 0.010618948146 | 0.14 % |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/navier_stokes_cylinder_dfg.py:code"
    ```
