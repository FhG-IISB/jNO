# Flow past a cylinder (DFG 2D-1)

<span class="tutorial-tag">FEM</span> [:material-download: `navier_stokes_cylinder_dfg.py`](navier_stokes_cylinder_dfg.py){ .tutorial-download download="navier_stokes_cylinder_dfg.py" }

Steady Navier–Stokes past a cylinder at $Re = 20$, checked against **published reference values**
rather than against a manufactured solution or against jNO itself:

$$(\mathbf{u}\cdot\nabla)\mathbf{u} - \nu\,\Delta\mathbf{u} + \nabla p = 0,\qquad \nabla\cdot\mathbf{u}=0.$$

![The pressure around a cylinder in a channel at Re = 20, highest (purple) at the front of the cylinder and
near zero behind it, with black streamlines of the velocity: the flow splits around the cylinder and closes
up behind a short recirculation bubble.](navier_stokes_cylinder_dfg.png)

The colour is the computed P1 pressure (zero at the free outlet); the lines are streamlines traced through
the computed velocity, linearly interpolated onto a grid, from fixed start points on the inlet and in the
wake. Only the part of the channel with $x \le 1.2$ is drawn.

## Result

Configuration and reference values from Schäfer & Turek (1996), the DFG/Featflow benchmark.
Taylor–Hood P2/P1 on a mesh of size 0.012, refined to 0.0025 on the cylinder, 89,380 DOF, one direct
solve:

| quantity | jNO | reference | error |
|---|---|---|---|
| $c_D$ | 5.57763 | 5.57953523384 | **0.03 %** |
| $\Delta p$ | 0.11753 | 0.11752016697 | 0.01 % |
| $c_L$ | 0.01060 | 0.010618948146 | 0.14 % |

On the coarser mesh this tutorial used to run (size 0.035, 0.006 on the cylinder, 12,286 DOF) the same script
gives $c_D$ = 5.57173 (0.14 %), $\Delta p$ = 0.11741 (0.09 %) and $c_L$ = 0.01049 (1.24 %).

## The outflow is written by *not* writing it

Only the inlet, the walls and the cylinder carry terms. The downstream face is left untagged, and an
untagged boundary is **do-nothing** in jNO — exactly the traction-free outflow this problem wants.
That also fixes the pressure **level**, which is why no `p.pin()` appears anywhere here. (An
*enclosed* flow does have a constant pressure null space and needs a gauge — `p.pin(mean=True)`.)

## Forces are reactions, not surface integrals

`fem.eval(term, u)` assembles the momentum residual with **no essential elimination applied**, so
summing it over the cylinder's constrained DOFs gives the force holding the cylinder in place; the
force the fluid exerts is its negative:

```python
free = np.asarray(fem.eval(momentum, sol))
scale = 2 / (UMEAN**2 * DIA)
cD = -scale * free[fem.region_dofs("arc", field=u, component=0)].sum()
cL = -scale * free[fem.region_dofs("arc", field=u, component=1)].sum()
```

This is the accurate way to extract a force from a finite element solution — the reaction is exactly
conjugate to the constraint, whereas a surface stress integral differentiates the solution and loses
an order.

## A caveat worth stating: lift is not drag

$c_L$ is **not** held to a tight tolerance in the accompanying test, and should not be. The cylinder
centre sits at $y = 0.2$ in a channel of height $0.41$ — 0.005 off the axis — so the lift is a small
residue of two nearly-cancelling forces and is dominated by the random asymmetry of an unstructured
mesh. Measured over four refinements the drag error falls 0.39 → 0.10 → 0.04 → 0.02 % while the lift
error wanders 6.9 → 1.9 → 3.8 → 6.7 %. The sign and order of magnitude reproduce; the digits do not.
Getting lift to benchmark accuracy needs a symmetric or boundary-fitted mesh, which is a different
piece of work.

$\Delta p$ carries a smaller version of the same caveat: it is read at the nearest **pressure node**
to each probe point, so part of its error is the node offset rather than the solution — 0.00 % on
meshes that happen to land a node on the point, 0.3–0.7 % otherwise.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/navier_stokes_cylinder_dfg.py:code"
    ```
