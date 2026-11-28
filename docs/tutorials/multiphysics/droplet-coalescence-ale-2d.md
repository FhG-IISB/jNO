# Two droplets coalesce: a sharp interface that changes topology

<span class="tutorial-tag">FEM</span> [:material-download: `droplet_coalescence_ale_2d.py`](droplet_coalescence_ale_2d.py){ .tutorial-download download="droplet_coalescence_ale_2d.py" }

Two drops sit in a void, their rims 0.02 apart. Surface tension pulls them together; they touch, fuse, and
the merged drop rounds itself, rings and settles into one circle. The [Cahn–Hilliard tutorial](droplet-merge-chns-2d.md) does the same
physics the *capturing* way — the interface is a field, so topology costs nothing. This is the other route:
the liquid **is** the mesh, its surface is a real boundary, and the topology changes because the mesh is
re-triangulated on its own moving nodes.

$$\rho\Big(\left.\frac{\partial\mathbf u}{\partial t}\right|_X+((\mathbf u-\mathbf w)\!\cdot\!\nabla)\mathbf u\Big)=-\nabla p+\nabla\!\cdot\!\big(2\eta\,\mathbf D(\mathbf u)\big),\qquad \nabla\!\cdot\!\mathbf u=0$$

$$\mathbf T\mathbf n=-\sigma H\mathbf n \quad\text{on the whole surface},\qquad \frac{d\mathbf X}{dt}=\mathbf u \quad\text{on the whole surface}$$

with $\mathbf w$ the **mesh** velocity and $\mathbf D$ the symmetric gradient. There is no Dirichlet condition
anywhere and no pressure pin: the traction sets the pressure level by itself.

![Two drops merging: the liquid (teal) on its own mesh (thin lines) at each step, from two drops 0.02 apart, through the bridge and the opening neck, the dumbbell stretching and then bulging sideways to upright, to a single round drop at 5.3 capillary times.](droplet_coalescence_ale_2d.gif)

*The computed mesh each step ran on (every frame through the first 16 saved steps, then every second and third); the liquid is the mesh, and the surface is its boundary. The bridge forms in the first three steps and the neck opens from 0.09 to 0.57 across the run.*

## The surface is a term, and so is its motion

The capillary traction is a boundary term; the kinematic condition is a geometry term. Both are ordinary
entries in the `jno.fem([...])` list:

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

(The fields come from `d.fem_symbols(..., order=1)` rather than `d.unknown`, because `.freeze()` is not on `d.unknown` fields yet: git-bug 0c07399.) `xs.d(ts) - us[0]` moves the mesh, and inside the weak form `xi.d(ti)` **is** $\mathbf w$, so the convective
velocity is $\mathbf u-\mathbf w$ — the ALE form. The nodal values ride with their vertices; nothing is
projected between meshes.

## How the topology changes

```python
traj = fem.solve(
    nonlinear=jno.solve.newton(direct=True),
    adapt=jno.solve.remesh(alpha=1.2, every=1),  # re-triangulate the moved nodes every step: the topology can change
)
```

`alpha=` re-triangulates the **nodes** — a Delaunay triangulation filtered to the triangles whose
circumradius is below $\alpha h$, the alpha shape of the Particle Finite Element Method. When the gap
between two bodies closes below about $2\alpha h$, the bridging triangles survive the filter and two meshes
become one.

Re-triangulating is not enough on its own, though, and the reason is worth knowing: Delaunay already
maximises the smallest angle **for the points it is given**, so it cannot repair a bad point *distribution*.
A body that stretches thins its nodes; one that merges inherits whatever spacing the two surfaces happened
to have. Left alone, a run degrades: the cells get slivers lined up along the plane where the drops joined. So nodes
are inserted and dropped as well — an edge longer than $1.5h$ gains its midpoint (on a boundary edge that midpoint lies *on* the
edge, so the liquid area is untouched), and an interior node crowding within $0.55h$ of another is removed,
never a boundary node. With that, the mesh stays usable over 300 steps: the smallest angle in any saved frame is **7.2°** (8.1° at the
end) and the largest cell is 11× the smallest, for 18 % more nodes (701 to 828).

When the node set is unchanged the P1 state carries across **by identity**; when nodes are inserted or
dropped it is interpolated from the old mesh, the same transfer a remesh uses.

## What it produces

300 steps of $5\times10^{-4}$ — 5.30 capillary times $t_\sigma=\sqrt{\rho R^3/\sigma}$ — in about **10 minutes** on a CPU
(a loaded one), with **183 reconnections** and the mesh growing from 701 to 828 nodes (2,484 DOFs at the end).
That is a mesh of $h=0.022$, against $0.04$ before, and a run five times longer.

| $t/t_\sigma$ | bodies | area | width | height | neck | nodes |
|---|---|---|---|---|---|---|
| 0.00 | **2** | 0.25084 | 0.820 | 0.399 | 0.086 | 701 |
| 0.27 | **1** | 0.25538 | 0.818 | 0.395 | 0.198 | 711 |
| 1.06 | 1 | 0.25523 | 0.759 | 0.390 | 0.357 | 748 |
| 2.65 | 1 | 0.25508 | 0.586 | 0.554 | 0.554 | 814 |
| 5.30 | 1 | 0.25508 | 0.567 | 0.573 | 0.573 | 828 |

The neck opens from 0.086 to 0.573 — as tall as the drop itself. The merged drop is stretched sideways
(width 0.82 against a height of 0.40), swings past round to upright (0.586 against 0.554 at 2.65 $t_\sigma$, and
0.560 against 0.580 at 3.7) and is round to within 1 % at the end: 0.567 across against 0.573 up, for the circle of
the same area, 0.570. The free surface shrinks from 2.512 to 1.791, which is what surface tension is for, and
never lengthens by more than **0.00 %** in a single step, so nothing is being bitten out of it.

Area is **two** statements, and conflating them would flatter the scheme. Merging *adds* liquid: the bridge
fills the 0.02 gap the drops left between them, +1.83 % here, all of it in the first three steps. That is the
contact model, not an error in the solver. What the solver owes is conservation once the topology has settled,
and there it holds to **−0.13 %** from just after the merge to the end, across 183 re-triangulations that each
rebuild the problem.

!!! danger "Three things that are silently wrong if you get them wrong"
    **The viscous term must be $2\eta\,\mathbf D(\mathbf u)\!:\!\mathbf D(\mathbf v)$.** The
    $\eta\,\nabla\mathbf u\!:\!\nabla\mathbf v$ form — correct behind Dirichlet walls, and what the
    stabilised-flow and Cahn–Hilliard tutorials use — makes the natural condition a *pseudo-traction*. A
    rigidly rotating drop then loses its spin: $\omega$ decays from 2.0 to 1.17 in 0.1 time units.

    **The SUPG/PSPG $\tau$ must be scaled for this regime.** A capillary drop is nearly stagnant, the opposite of
    advection-dominated flow, and in the oscillation tests ($\eta=0.01$) nearly inviscid. With the unscaled recipe a
    drop does not oscillate at all — the fitted frequency collapses from Lamb's 63.9 to 0.23 — while a spurious
    $n=4$ mode grows sevenfold. Scaling $\tau$ by $10^{-4}$ recovers the physics.

    **Reconnection must run every step.** At `every=2` the mesh tangles (after 352 s at $h=0.05$, 224 s at
    $h=0.04$, measured at the earlier, low viscosity): the neck opens faster than the triangulation is refreshed.

## What this model is not

- **A viscous drop, so that it settles.** The viscosity is $\eta=1$ (Ohnesorge number $\eta/\sqrt{\rho\sigma R}=0.7$):
  the earlier run used 0.01, where the merged drop rings for tens of capillary times and had not relaxed
  after one. Here the oscillation of the second shape mode is damped within about four. The physics of the
  drop (Lamb's frequency, the viscous decay) is pinned by the tests at the low viscosity; this run changes the
  regime, not the method.
- **The safe time step depends on the viscosity.** The estimate $\sqrt{\rho h^3/2\pi\sigma}$ gives $4\times10^{-4}$
  at $h=0.022$ and this run uses $5\times10^{-4}$. At the earlier $\eta=0.01$ the estimate was not safe:
  $10^{-4}$ at $h=0.04$ (estimate $10^{-3}$), and $5\times10^{-4}$ tangled at $h=0.03$. In trial runs at
  $\eta=0.5$, $8\times10^{-4}$ held at $h=0.028$ and agreed with $4\times10^{-4}$ in the shape to 0.1 %.
- **Merging is a mesh-length contact model.** Bodies join when their gap is comparable to the element size
  ($\approx 2\alpha h$), not by resolving film drainage. A larger $\alpha$ merges earlier and adds area
  through wider bridges: at $1.06\,t_\sigma$, in the earlier setup ($h=0.04$, $\eta=0.01$), the liquid had grown +3.3 % at $\alpha=1.2$, +3.6 % at 1.6 and
  +6.4 % at 2.2 — most of it the bridge that fills the initial 0.02 gap.
- **Two mechanisms keep the filter steady, and both are needed.** Re-deciding every cell each step makes a
  triangle sitting near $\alpha h$ drop out and return, so the surface loses and regains wedges: with one
  threshold and no node management, the worst one-step change in surface length was **+25 %** (at $h=0.04$). Holding an
  existing cell to a wider threshold (hysteresis) brought that to +13 % over 2 steps of 300; adding node
  insertion and removal brought it to **+0.00 %**, because the edges that sat near the threshold are the
  over-long ones that now get split.
- **2-D and P1 only.** Reconnection refuses P2 — a new edge bridging two bodies has its midpoint in the void
  — and 3-D, where Delaunay plus an alpha filter leaves sliver tetrahedra.

The same machinery is pinned by tests: `tests/test_fem_free_surface_tension.py` (the Laplace jump, per-drop
curvature, a rigid rotation, and the pseudo-traction trap), `tests/test_fem_drop_oscillation.py` (Lamb's
frequency to −0.4 % and the viscous decay to +4 %), `tests/test_fem_droplets_merge.py` and
`tests/test_reconnect_alpha.py` (the merge threshold and the alpha filter itself).


**References.** S. R. Idelsohn, E. Oñate & F. Del Pin, *Int. J. Numer. Methods Eng.* **61** (2004) 964–989
(PFEM). H. Edelsbrunner & E. P. Mücke, *ACM Trans. Graph.* **13** (1994) 43–72 (alpha shapes). H. Lamb,
*Hydrodynamics*, 6th ed. (1932), §275 (drop oscillation). E. Bänsch, *Numer. Math.* **88** (2001) 203–235
(free-surface finite elements).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/droplet_coalescence_ale_2d.py:code"
    ```
