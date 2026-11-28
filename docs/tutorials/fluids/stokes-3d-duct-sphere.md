# Stokes flow in a duct past a sphere (3-D)

<span class="tutorial-tag">FEM</span> [:material-download: `stokes_3d_duct_sphere.py`](stokes_3d_duct_sphere.py){ .tutorial-download download="stokes_3d_duct_sphere.py" }

Creeping flow through a rectangular duct past a sphere, on inf-sup-stable Taylor–Hood
tetrahedra — P2 velocity over P1 pressure:

$$-\nu\,\Delta \mathbf{u} + \nabla p = 0, \qquad \nabla\cdot\mathbf{u} = 0.$$

![Flow past a sphere in a square duct. Top: speed on the mid-plane in plasma, from dark blue at the walls and the sphere to yellow in the free core, with white streamlines that divide around the blank disc of the sphere. Bottom: a 3-D view of streamlines from a 5 by 5 grid of inlet points, coloured by speed, bending around a light grey sphere inside the outline of the duct.](stokes_3d_duct_sphere.png)

The mesh has size $0.03$: $152{,}340$ DOFs ($145{,}548$ velocity, $6{,}792$ pressure), solved with a direct factorisation in about six minutes on the CPU. The speed and the streamlines come from the nodal P2 velocity interpolated linearly between nodes (derived quantities); the streamlines start from the inlet face and are integrated through that field.

## The geometry is CSG

The obstacle needs no bespoke mesh — subtract it:

```python
duct = jno.shape.box(0, 0, 0, L, H, H) - jno.shape.sphere(CX, CY, CZ, R)
d = duct.size(H_MESH).domain()
```

## The outflow is written by *not* writing it

The downstream face is left untagged. An untagged boundary is **do-nothing** in jNO, which is
exactly the traction-free condition Stokes flow wants at an outlet:

```python
inlet = d.variable("left", split=True)[:3]
walls = [d.variable(side, split=True)[:3] for side in ("bottom", "top", "front", "back")]
ball = d.variable("surface", split=True)[:3]  # the sphere's surface, named by the CSG cut
```

That also settles the pressure **level**, which is why this problem carries no `p.pin()`. An
*enclosed* flow — every wall Dirichlet — has a constant pressure null space and does need a gauge;
use `p.pin(mean=True)` there, not a point pin, or the pressure will not converge in 3-D.

## Drag as a reaction, not a surface integral

`fem.eval(term, u)` assembles the momentum residual with **no essential elimination applied**, so
the sum over the sphere's constrained DOFs is the force holding it in place. The force the fluid
exerts is its negative:

```python
R_free = np.asarray(fem.eval(momentum, sol))
drag = -float(R_free[fem.region_dofs("surface", field=u, component=0)].sum())
```

This is the accurate way to get a force out of a finite element solution — more so than integrating
the stress over the surface, because the reaction is exactly conjugate to the constraint.

## What to notice

- **It is a saddle system.** `fem.solve()` warns if you point the matrix-free default at it; a
  direct factorization is used here, and past this size the block/Schur preconditioners in
  `jno.precond` are what scale.
- **The peak speed does not rise.** A *centred* sphere blocks the fast core of a parabolic profile
  and pushes fluid into the slower corners, so the maximum speed in the sphere's plane (0.95) is
  below the inflow peak (1.00). Blockage does not always mean acceleration.
- **The drag is a confined-sphere drag.** At 3.56× the unbounded Stokes-law value $6\pi\mu R U$,
  it reflects a duct only twice the sphere diameter across. That ratio is a sanity band, not a
  benchmark match — the wall correction at 50 % blockage is large. It also still moves with the
  mesh: 3.40, 3.47 and 3.56 for mesh sizes $0.06$, $0.04$ and $0.03$ ($24{,}549$, $68{,}262$ and $152{,}340$ DOFs), so
  it is not converged at the size shown.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/stokes_3d_duct_sphere.py:code"
    ```
