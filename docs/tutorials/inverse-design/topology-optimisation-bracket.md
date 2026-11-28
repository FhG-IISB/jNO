# Topology optimisation of a bracket on a deformable mesh

<span class="tutorial-tag">FEM</span> [:material-download: `topology_optimisation_bracket.py`](topology_optimisation_bracket.py){ .tutorial-download download="topology_optimisation_bracket.py" }

A plate is bolted down through two holes and carries a deck load that rises along its top, from 1 at
the left end to 3 at the right. Where should $30\%$ of the plate's material go to make it as stiff as
possible? That is SIMP topology optimisation, except that the **mesh is a design variable too**. The
optimiser drives one vector $[\rho, d_x, d_y]$: an element density per triangle, plus the position of
every interior node. The boundary of the material is resolved by *moving nodes onto it* rather than by
refining until the staircase stops mattering. This is the method of K. Jung and D.-N. Kim,
*Density-based topology optimization using a deformable mesh*, Computers & Structures (2025),
[doi:10.1016/j.compstruc.2025.107879](https://doi.org/10.1016/j.compstruc.2025.107879).

![An animation over 400 iterations of the design forming: the physical density, black material on white, on the deforming mesh of a 60 by 30 plate with two bolt holes (outlined in orange) near the bottom and arrows on the top whose length grows from left to right with the load. A uniform grey plate separates within about forty iterations into two tree-like supports, one rising from each bolt and branching up to the deck; the right one, under the heavier load, is the larger. The branches then sharpen.](topology_optimisation_bracket.gif)

The animation draws the **physical density** $\bar\rho$ (after the patch filter, below), one value per
triangle, flat, on the triangles' current positions; black is material, and nothing is thresholded. The
bolt holes are clamped on their rims; the arrows show the load. The final design, with a window on the
left bolt and the mesh the optimiser moved:

![The final design: two branching supports from the bolt holes to the deck, the right one wider. Below, a window on the left bolt with the mesh drawn: the triangles have moved so that their edges line up with the boundary of the material.](topology_optimisation_bracket.png)

## The bracket as a function

The problem is a function of the domain and the density, so the optimisation and the reanalysis at the
end solve literally the same weak form on different meshes. The holes are cut out of the plate, the
bolts are clamped on the hole rims, and the load is a pressure on the top edge with unit resultant:

```python
--8<-- "tutorials/inverse-design/topology_optimisation_bracket.py:bracket"
```

Compliance is the strain energy $C = a(u,u) = \int \sigma(u):\varepsilon(u)\,d\Omega$, written as exactly
that: the bilinear form of the weak statement, integrated at the solution. `.integrate(fem)` uses the
quadrature the operator was assembled with, and every functional over one `fem` shares a single solve.

## Three design variables, one optimiser

Densities live on elements (`space="P0"`, one value per triangle). Node coordinates become parameters
through `.trainable()`, which must be called *before* `jno.fem(...)` because the assembler reads the
coordinate registry when it builds. The outline of the plate and the hole rims stay put:

```python
inside = lambda x, y: (x > TOL) & (x < L - TOL) & (y > TOL) & (y < H - TOL) & ~rim(x, y)
xm, ym, _ = d.variable("mv", where=inside, split=True)
mesh_x, mesh_y = xm.trainable(name="mesh_x"), ym.trainable(name="mesh_y")  # before jno.fem(...)
```

All three are stepped by `jno.optimizers.mma`, the Method of Moving Asymptotes (Svanberg 1987). It is
detected by `solve()` rather than being a plain optax transform, because it needs the individual
constraint values and gradients that a scalar-loss transform never sees. `jno.optimizers.gcmma` takes
the same arguments and is the globally convergent variant (Svanberg 2002), for when MMA oscillates about
a curved constraint.

## The constraints that make it legal

Free nodal movement will happily invert an element, so the mesh needs its own constraints: a minimum
interior angle, and a maximum and minimum element area (the paper's eq. 24/26/28), aggregated with a
$p=50$ norm. `d.cell_angles()` and `d.cell_volume()` are differentiable in the node coordinates, so they
are written as the arithmetic they are:

```python
cellv, angles, rho_e = d.cell_volume(), d.cell_angles(), rho.reshape(-1)
volume = (rho_e * cellv).sum / (VOLFRAC * cellv.sum)
g_ang = ((2 * jnp.pi - angles) / (2 * jnp.pi - THETA_MIN)).reshape(-1).pnorm(PNORM, normalize=True)
```

`jno.le(...)` marks a constraint the optimiser **handles but does not add to the loss**; without it every
constraint doubles as a soft penalty and fights MMA's own dual handling. `normalize=True` matters: summing
$N$ terms at $p=50$ overshoots the true maximum by a factor growing with $N$, so an unnormalised aggregate
reads as a violation from the first iteration and freezes MMA.

!!! warning "`reshape(-1)` is load-bearing, and omitting it fails silently"
    A P0 parameter evaluates to `(n_cells, 1)` while `cell_volume()` is `(n_cells,)`, so `rho * cellv`
    broadcasts to an `(n_cells, n_cells)` **outer product** whose `.sum` is `n_cells` times too large.
    Nothing raises. The volume constraint then reads as satisfied at a design carrying almost no
    material, and the compliance climbs instead of falling.

## Manufacturability: the patch filter and perimeter control

The **patch filter** (the paper's eq. 17-19) drives to zero exactly those elements whose neighbourhood
makes the layout unbuildable, a one-node connection or a lone dense element, and leaves the rest alone.
It is non-local, so it cannot live inside the weak form; it goes in as a reparameterisation that the
physics sees. The deck and a washer ring around each bolt are not designed, they stay solid:

```python
solid = jnp.asarray(fixed(d))
patch = d.patch_filter()  # eq. (17)-(19): no one-node connections, no lone dense elements
physical = lambda r: jnp.where(solid, 1.0, patch(r))
```

**Perimeter control** is the feature-size knob. $P$ sums the smoothed density jump across every interior
edge (Haber, Jog and Bendsøe 1996); holding it under $P^\*$ stops the optimiser from buying stiffness with
ever finer members. It enters as an interior penalty $R=-\beta\log(P^\*-P)$ whose weight decays, not as a
`jno.le` constraint:

```python
perim = rho.perimeter(zeta=0.1)
...
terms = [compliance, (beta[0] * perim.log_barrier(PSTAR)).name("R")]
terms += [jno.le(volume, 1.0), jno.le(g_ang, 1.0), jno.le(g_vmx, 1.0), jno.le(g_vmn, 1.0)]
```

`log_barrier` extends the logarithm quadratically once $P$ comes close to the bound; a plain
`log(max(P* - P, eps))` is constant above the bound, its gradient there is zero, and the barrier silently
stops doing anything.

Every sensitivity is automatic. The paper derives $\partial C/\partial\rho$ and the derivative of each
element stiffness with respect to its nodes by hand, over two pages; here `fem.solve()` is a
differentiable node of the graph and the coordinates are ordinary parameters, so MMA gets its gradients
from automatic differentiation.

## Always reanalyse, and calibrate the reanalysis

An optimiser that moves nodes can lower compliance by improving the structure or by distorting elements
until they under-integrate the strain energy, and **it cannot tell those apart from the inside**. So the
script transfers the converged density to a clean, undistorted mesh twice as fine and solves the same
bracket there:

```python
d_ref = plate(h / 2).domain()
rho_ref = d.transfer_cell_field(rho_f, d_ref, points=pts_f, outside=1e-3)  # points= -> deformed source
rho_ref = np.where(fixed(d_ref), 1.0, rho_ref)  # the deck and washers are solid on any mesh
```

A raw gap is not by itself a distortion measurement: the finer mesh is less stiff on its own. The script
therefore also runs a **control** with no design and no distortion (a uniform density on both meshes);
whatever the control shows is discretisation, and the rest of the gap is what the moved nodes bought that
was not real.

## Result

16,668 elements, 17,090 dofs (mesh size $0.5$), 400 iterations, about 4 minutes on a CPU:

| quantity | value |
|---|---|
| compliance, own deformed mesh | $1.4943$ |
| compliance, clean mesh (65,544 elements) | $1.5284$ &nbsp; (raw gap $+2.3\%$) |
| control, uniform density, no distortion | $23.336 \to 23.348$ &nbsp; ($+0.1\%$ discretisation) |
| over-report attributable to the moved nodes | $+2.2\%$ |
| perimeter $P$ | $415.3$ against $P^\*=700$ |
| volume fraction / $M_{nd}$ / inverted elements | $0.2989$ / $0.024$ / $0$ |

Each bolt grows a tree: a trunk from the washer that splits into branches meeting the deck every few
units, so the deck never spans far unsupported. The right tree carries the heavier end of the load and is
the larger. The compliance and the volume fraction are what such a run pins down; the perimeter and the
over-report vary between runs by more than their printed digits, because the problem is non-convex and
MMA's history-dependent asymptotes let a last-bit difference send it into a different local optimum. The
[notes on the method](../../methods/fem/topology-optimisation.md) measure that spread, what the
perimeter control and the patch filter buy, and what the solver choice costs.

## What to notice

- `.trainable()` on coordinates must precede `jno.fem(...)`.
- `space="P0"` gives one design value per element; `jno.np.parameter` sizes it from the symbol.
- `jno.le(...)` is a constraint the optimiser sees but does not descend; `rho.constrain(...)` is a
  reparameterisation the *physics* sees. MMA only gets a multiplier for the former.
- The non-designable cells are defined by geometry (`fixed(d)`), so they are solid on the reanalysis mesh
  too; a transferred density alone would leave the cells at the hole rims void, and the bolts would hold
  nothing.
- `x64` is on: the $p=50$ aggregation needs the exponent range.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/inverse-design/topology_optimisation_bracket.py:code"
    ```
