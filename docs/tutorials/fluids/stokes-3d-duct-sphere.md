# Stokes flow in a duct past a sphere (3-D)

<span class="tutorial-tag">FEM</span> [:material-download: `stokes_3d_duct_sphere.py`](stokes_3d_duct_sphere.py){ .tutorial-download download="stokes_3d_duct_sphere.py" }

Slow, viscous flow through a square duct past a sphere, as honey would creep past a marble. The sphere blocks
the fast core of the flow and pushes fluid out into the slower corners. What force does the fluid put on it?

![Flow past a sphere in a square duct. Top: speed on the mid-plane in plasma, from dark blue at the walls and the sphere to yellow in the free core, with white streamlines that divide around the blank disc of the sphere. Bottom: a 3-D view of streamlines from a 5 by 5 grid of inlet points, coloured by speed, bending around a light grey sphere inside the outline of the duct.](stokes_3d_duct_sphere.png)

Top: the speed on the mid-plane, with streamlines. Bottom: streamlines from the inlet in 3-D.

## The problem

Stokes flow on Taylor–Hood P2/P1 tetrahedra, a parabolic inflow, no slip on the walls and the sphere, and a free
outlet:

$$-\nu\,\Delta \mathbf{u} + \nabla p = 0, \qquad \nabla\cdot\mathbf{u} = 0 .$$

The unbounded reference is Stokes' law, $F=6\pi\mu R U$.

## The jNO code

The geometry is constructive: the sphere is subtracted from the box, and the cut names the sphere's surface:

```python
duct = jno.shape.box(0, 0, 0, L, H, H) - jno.shape.sphere(CX, CY, CZ, R)
d = duct.size(H_MESH).domain()
```

The outlet carries no term: an untagged boundary is the traction-free outflow, and it fixes the pressure level.
The drag is the reaction on the sphere: `fem.eval` assembles the momentum residual with no essential condition
applied, and its sum over the sphere's unknowns is the force holding the sphere in place:

```python
R_free = np.asarray(fem.eval(momentum, sol))
drag = -float(R_free[fem.region_dofs("surface", field=u, component=0)].sum())
```

## Result

On a mesh of size 0.03 (152,340 unknowns) the drag is 3.56 times Stokes' law: the duct is only twice the sphere's
diameter across, so the walls add a large correction. The maximum speed in the sphere's plane is 0.95, below the
inflow peak of 1.00, because the sphere blocks the fast core.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/stokes_3d_duct_sphere.py:code"
    ```
