# Topology optimisation of a bracket on a deformable mesh

<span class="tutorial-tag">FEM</span> [:material-download: `topology_optimisation_bracket.py`](topology_optimisation_bracket.py){ .tutorial-download download="topology_optimisation_bracket.py" }

A plate is bolted down through two holes and carries a deck load that rises from 1 at its left end to 3 at its
right. Where should 30 % of the plate's material go to make it as stiff as possible? The optimiser moves the
material and the mesh at once: next to a density per triangle, the position of every interior node is a design
variable, so the boundary of the material is resolved by moving nodes onto it. This is the method of K. Jung and
D.-N. Kim, *Density-based topology optimization using a deformable mesh*, Computers & Structures (2025),
[doi:10.1016/j.compstruc.2025.107879](https://doi.org/10.1016/j.compstruc.2025.107879).

![An animation over 400 iterations of the design forming: the physical density, black material on white, on the deforming mesh of a 60 by 30 plate with two bolt holes (outlined in orange) near the bottom and arrows on the top whose length grows from left to right with the load. A uniform grey plate separates within about forty iterations into two tree-like supports, one rising from each bolt and branching up to the deck; the right one, under the heavier load, is the larger. The branches then sharpen.](topology_optimisation_bracket.gif)

The physical density, black material on white, one value per triangle on the triangles' current positions. The
final design, with a window on the left bolt and the mesh the optimiser moved:

![The final design: two branching supports from the bolt holes to the deck, the right one wider. Below, a window on the left bolt with the mesh drawn: the triangles have moved so that their edges line up with the boundary of the material.](topology_optimisation_bracket.png)

## The problem

Minimise the compliance, the strain energy of the loaded plate, over the densities $\rho_e$ and the node
positions $\mathbf X$:

$$\min_{\rho,\mathbf X}\ C = \int_\Omega \sigma(u):\varepsilon(u)\,d\Omega
\quad\text{subject to}\quad
\frac{\sum_e \rho_e V_e}{0.3\,\sum_e V_e}\le 1,\qquad \theta_{\min}\le\theta,\qquad V_{\min}\le V_e\le V_{\max},$$

with the stiffness scaled by $\bar\rho^3$ (SIMP). The angle and area constraints keep the moving mesh valid, each
aggregated with a $p=50$ norm. A perimeter penalty $-\beta\log(P^\*-P)$, with $P$ the density jump summed over the
interior edges, sets a minimum feature size.

## The jNO code

**Coordinates as design variables.** `.trainable()` turns the interior node coordinates into parameters; it comes
before `jno.fem(...)`, because the assembler reads the coordinates when it builds:

```python
inside = lambda x, y: (x > TOL) & (x < L - TOL) & (y > TOL) & (y < H - TOL) & ~rim(x, y)
xm, ym, _ = d.variable("mv", where=inside, split=True)
mesh_x, mesh_y = xm.trainable(name="mesh_x"), ym.trainable(name="mesh_y")  # before jno.fem(...)
```

**The constraints are arithmetic.** `d.cell_angles()` and `d.cell_volume()` are differentiable in the node
coordinates:

```python
cellv, angles, rho_e = d.cell_volume(), d.cell_angles(), rho.reshape(-1)
volume = (rho_e * cellv).sum / (VOLFRAC * cellv.sum)
g_ang = ((2 * jnp.pi - angles) / (2 * jnp.pi - THETA_MIN)).reshape(-1).pnorm(PNORM, normalize=True)
```

**The patch filter and the perimeter.** The patch filter (the paper's eq. 17–19) removes one-node connections and
lone dense elements; the deck and a washer around each bolt stay solid. `jno.le(...)` marks a constraint the
optimiser handles but does not add to the loss:

```python
solid = jnp.asarray(fixed(d))
patch = d.patch_filter()  # eq. (17)-(19): no one-node connections, no lone dense elements
physical = lambda r: jnp.where(solid, 1.0, patch(r))
perim = rho.perimeter(zeta=0.1)
...
terms = [compliance, (beta[0] * perim.log_barrier(PSTAR)).name("R")]
terms += [jno.le(volume, 1.0), jno.le(g_ang, 1.0), jno.le(g_vmx, 1.0), jno.le(g_vmn, 1.0)]
```

All three design variables are stepped by `jno.optimizers.mma`, the Method of Moving Asymptotes (Svanberg 1987).
Every sensitivity comes from automatic differentiation through `fem.solve()`.

**The reanalysis.** The final density is transferred to a clean, undistorted mesh twice as fine and the same bracket
is solved there, so distorted elements cannot fake stiffness:

```python
d_ref = plate(h / 2).domain()
rho_ref = d.transfer_cell_field(rho_f, d_ref, points=pts_f, outside=1e-3)  # points= -> deformed source
rho_ref = np.where(fixed(d_ref), 1.0, rho_ref)  # the deck and washers are solid on any mesh
```

## Result

16,668 elements, 400 iterations:

| quantity | value |
|---|---|
| compliance, own deformed mesh | 1.4943 |
| compliance, clean mesh (65,544 elements) | 1.5284 (+2.3 %) |
| same comparison for a uniform density (discretisation alone) | +0.1 % |
| volume fraction / inverted elements | 0.2989 / 0 |
| perimeter $P$ | 415.3 against $P^\*=700$ |

Each bolt grows a tree: a trunk from the washer that splits into branches meeting the deck every few units. The
right tree, under the heavier end of the load, is the larger. The
[notes on the method](../../methods/fem/topology-optimisation.md) go further into the perimeter control and the
patch filter.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/inverse-design/topology_optimisation_bracket.py:code"
    ```
