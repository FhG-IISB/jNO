# Two droplets coalesce: a sharp interface that changes topology

<span class="tutorial-tag">FEM</span> [:material-download: `droplet_coalescence_ale_2d.py`](droplet_coalescence_ale_2d.py){ .tutorial-download download="droplet_coalescence_ale_2d.py" }

Two drops sit in a void, their rims 0.02 apart. Surface tension pulls them together; they touch, fuse, and the merged
drop rings and settles into one circle. Here the liquid **is** the mesh: its surface is a real boundary, and the
topology changes because the mesh is re-triangulated on its own moving nodes. The
[Cahn–Hilliard tutorial](droplet-merge-chns-2d.md) does the same physics with the interface as a field.

![Two drops merging: the liquid (teal) on its own mesh (thin lines) at each step, from two drops 0.02 apart, through the bridge and the opening neck, the dumbbell stretching and then bulging sideways to upright, to a single round drop at 5.3 capillary times.](droplet_coalescence_ale_2d.gif)

The liquid on the mesh each step ran on, from two drops through the opening neck to one round drop.

## The problem

Navier–Stokes in arbitrary Lagrangian–Eulerian form, with $\mathbf w$ the mesh velocity and $\mathbf D$ the
symmetric gradient:

$$\rho\Big(\left.\frac{\partial\mathbf u}{\partial t}\right|_X+((\mathbf u-\mathbf w)\!\cdot\!\nabla)\mathbf u\Big)=-\nabla p+\nabla\!\cdot\!\big(2\eta\,\mathbf D(\mathbf u)\big),\qquad \nabla\!\cdot\!\mathbf u=0,$$

$$\mathbf T\mathbf n=-\sigma H\mathbf n \quad\text{and}\quad \frac{d\mathbf X}{dt}=\mathbf u \quad\text{on the whole surface.}$$

There is no Dirichlet condition and no pressure pin: the traction sets the pressure level.

## The jNO code

The capillary traction is a boundary term and the kinematic condition a geometry term, both ordinary entries in the
list. Inside the weak form `xi.d(ti)` is $\mathbf w$, so the convection is by $\mathbf u-\mathbf w$:

```python
capillary = SIGMA * surface_div  # T n = -sigma H n, integrated by parts onto the test function
us = u.bind(x=xs, y=ys).freeze(np.zeros((len(np.asarray(d.mesh.points)), 2)))  # the solved velocity, delivered each step

fem = jno.fem(
    [
        momentum,
        continuity,
        capillary,  # the traction also fixes the pressure level: no Dirichlet condition anywhere
        u(*ci) - (0.0, 0.0),  # both drops start at rest
        xs.d(ts) - us[0],  # the surface is Lagrangian: dX/dt = u
        ys.d(ts) - us[1],
    ]
)
```

The topology changes in the `adapt=` slot. `alpha=` re-triangulates the moved nodes, keeping the triangles whose
circumradius is below $\alpha h$ (the alpha shape of the Particle Finite Element Method); when the gap between two
bodies closes below about $2\alpha h$, the bridging triangles survive and two meshes become one. Long edges gain
their midpoints and crowded interior nodes are dropped, so the mesh stays usable:

```python
traj = fem.solve(
    nonlinear=jno.solve.newton(direct=True),
    adapt=jno.solve.remesh(alpha=1.2, every=1),  # re-triangulate the moved nodes every step: the topology can change
)
```

## Result

300 steps, 5.30 capillary times $\sqrt{\rho R^3/\sigma}$, 177 reconnections, the mesh growing from 701 to 827 nodes:

| $t/t_\sigma$ | bodies | area | width | height | neck |
|---|---|---|---|---|---|
| 0.00 | 2 | 0.25084 | 0.820 | 0.399 | 0.086 |
| 0.27 | 1 | 0.25538 | 0.817 | 0.395 | 0.198 |
| 1.06 | 1 | 0.25523 | 0.759 | 0.390 | 0.357 |
| 2.65 | 1 | 0.25508 | 0.585 | 0.554 | 0.554 |
| 5.30 | 1 | 0.25508 | 0.567 | 0.573 | 0.573 |

The merged drop swings past round to upright and ends round to 1 % (the circle of the same area: 0.570). The bridge
fills the 0.02 gap and adds 1.83 % of liquid in the first steps; after the merge the area is conserved to −0.13 %
across 177 re-triangulations. The smallest angle in any saved frame is 7.8°.

**References.** S. R. Idelsohn, E. Oñate & F. Del Pin, *Int. J. Numer. Methods Eng.* **61** (2004) 964–989 (PFEM).
H. Edelsbrunner & E. P. Mücke, *ACM Trans. Graph.* **13** (1994) 43–72 (alpha shapes). E. Bänsch, *Numer. Math.*
**88** (2001) 203–235 (free-surface finite elements).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/droplet_coalescence_ale_2d.py:code"
    ```
