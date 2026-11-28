# Topology optimisation on a deformable mesh

<span class="tutorial-tag">FEM</span> [:material-download: `topology_optimisation_cantilever.py`](topology_optimisation_cantilever.py){ .tutorial-download download="topology_optimisation_cantilever.py" }

The classic SIMP cantilever — minimise compliance at a $40\%$ volume fraction — except the **mesh
is a design variable too**. The optimiser drives one vector $[\rho, d_x, d_y]$: an element density
per triangle, plus the position of every interior node. The boundary is resolved by *moving nodes
onto it* rather than by refining until the staircase stops mattering. This is the method of
K. Jung and D.-N. Kim, *Density-based topology optimization using a deformable mesh*,
Computers & Structures (2025), [doi:10.1016/j.compstruc.2025.107879](https://doi.org/10.1016/j.compstruc.2025.107879).

![An animation over 400 iterations of the design forming: the physical density, black material on white, on the deforming mesh of a 60 by 30 cantilever clamped on the left with a downward load at the lower right. A uniform grey slab separates into a truss of thick members within about forty iterations and the members then sharpen.](topology_optimisation_cantilever.gif)

The animation draws the **physical density** $\bar\rho$ (after the patch filter, below), one value per triangle, flat, on the triangles' current positions; black is material. The still frame at the end of the run (final design above, and a window on the root with the mesh the optimiser moved below) is [topology_optimisation_cantilever.png](topology_optimisation_cantilever.png).

## Three design variables, one optimiser

Densities live on elements (`space="P0"`, one dof per triangle, their eq. 12). Nodal coordinates
become parameters through `.trainable()`, which must be called *before* `jno.fem(...)` because the
assembler reads the coordinate registry when it builds. Both kinds are discovered and stepped
together by `jno.core`:

```python
xm, ym, _ = d.variable("mv", where=interior, split=True)
mesh_x, mesh_y = xm.trainable(name="mesh_x"), ym.trainable(name="mesh_y")  # before jno.fem(...)
...
rho = jno.np.parameter(d.unknown.scalar(space="P0", name="r").test(), name="rho").initialize(density)
...
rho.optimizer(jno.optimizers.mma(move=0.15, lower=1e-3, upper=1.0, move_gamma=0.9985, move_min=0.0075))
```

`jno.optimizers.mma` is the Method of Moving Asymptotes (Svanberg 1987) — a *sentinel* optimiser,
detected by `solve()` rather than being a plain optax transform, because it needs the individual
constraint values and gradients that a scalar-loss transform never sees.

`jno.optimizers.gcmma` takes the same arguments and is the globally convergent variant (Svanberg
2002): it evaluates the objective and constraints at each trial design and re-solves with a more
convex approximation wherever that approximation was optimistic. From a feasible start every
accepted design then stays feasible and the objective never rises, at the cost of one extra
evaluation of values (not gradients) per re-solve. Reach for it when MMA oscillates about a curved
constraint such as the angle aggregate below.

## The constraints that make it legal

Free nodal movement will happily invert an element, so the mesh needs its own constraints — minimum
interior angle, and maximum/minimum element volume (their eq. 24/26/28), aggregated with a $p=50$
norm. `d.cell_angles()` and `d.cell_volume()` are trace nodes, so they are differentiable in the
nodal coordinates, which is exactly what makes them usable as constraints — and being nodes, they
are written as the arithmetic they are:

```python
cellv, angles, rho_e = d.cell_volume(), d.cell_angles(), rho.reshape(-1)
g_ang = ((2 * jnp.pi - angles) / (2 * jnp.pi - THETA_MIN)).reshape(-1).pnorm(PNORM, normalize=True)
...
terms += [jno.le(volume, 1.0), jno.le(g_ang, 1.0), jno.le(g_vmx, 1.0), jno.le(g_vmn, 1.0)]
```

`jno.le` marks a constraint the optimiser **handles but does not add to the loss**. Without it every
constraint doubles as a soft penalty and fights MMA's own dual handling. `normalize=True` matters
more than it looks: summing $N$ terms at $p=50$ overshoots the true maximum by a factor growing with
$N$, so an unnormalised aggregate reads as a violation from iteration 0 and freezes MMA before it
takes a step. (Measured at $+7.7\%$ on a coarser version of this problem, and it grows with the mesh.)

## Manufacturability: the patch filter and perimeter control

Two separate levers, and they enter the pipeline in two *different* ways.

The **patch filter** (their eq. 17–19) replaces the usual density filter. It drives to zero exactly
those elements whose neighbourhood makes the layout unbuildable — a one-node connection, or a lone
dense element — and leaves everything else alone. It is **non-local**, so it cannot live inside the
weak form, where the kernel sees one element at a time. It goes in as a reparameterisation:

```python
patch = d.patch_filter()  # eq. (17)-(19): no one-node connections, no lone dense elements
physical = lambda r: jnp.where(loaded, 1.0, patch(r))
...
rho.constrain(physical)  # the physics sees the physical density
```

(`loaded` marks the elements under the load, which stay solid: without them the optimiser empties the
loaded elements and the compliance then measures that artefact rather than the structure.)

**Perimeter control** is the feature-scale knob. $P$ sums the smoothed density jump across every
interior edge (Haber, Jog & Bendsøe 1996); holding it under a target $P^\*$ forbids the optimiser
from buying stiffness with ever-finer members. It enters as an **interior penalty**,
$R=-\beta\log(P^\*-P)$, not as a `jno.le` constraint:

```python
perim = rho.perimeter(zeta=0.1)
...
terms = [compliance, (beta[0] * perim.log_barrier(PSTAR)).name("R")]
```

with the weight `beta` decaying geometrically through a callback, `jno.optimizers.geometric_decay(beta, GAMMA, start=BETA, minimum=BETA_MIN)`.

`log_barrier` extends the logarithm quadratically once $P$ comes within $\tau$ of the bound. This is
not a detail: a plain `log(max(P* - P, eps))` is **constant** above the bound, so its gradient there
is exactly zero and the barrier silently stops doing anything — the failure mode is a satisfied-looking
run whose perimeter sits far above target.

### Perimeter is a *global* budget, and converged designs exploit that

A design can meet $P^\*$ exactly and still be locally serrated, paying for a spike here with
flatness elsewhere. Measured on a converged 3-D bracket with the barrier active and satisfied, the
angle between adjacent surface facets had a **median of $33.5^\circ$, a 99th percentile of
$88.9^\circ$, and $27\%$ of adjacent pairs above $60^\circ$** — a surface nobody would machine,
scoring as well on eq. (38) as a smooth one would. Neither cheap lever fixes it: un-throttling node
migration un-pinned the nodes ($27.3\% \to 6.2\%$ sitting at their move bound) and moved the
roughness only $33.5^\circ \to 32.0^\circ$, while tightening $P^\*$ from 44 to 31 bought $26.9^\circ$
at $91\%$ worse compliance. Both also collapsed the volume constraint, to $V=0.705$ and $0.635$
against the baseline's $0.998$.

`rho.curvature(zeta=0.1)` is the local measure the perimeter is not — the discrete bending energy
of a triangle mesh (Grinspun, Hirani, Desbrun & Schröder, *Discrete Shells*, SCA 2003, §3), summed
over pairs of interior facets sharing a **ridge** (a mesh vertex in 2-D, a mesh edge in 3-D). Each
pair costs $|\Delta_i||\Delta_j|(1-\cos\theta_{ij})$ in the sharp limit, so it is zero unless *both*
facets carry boundary and then grows with the angle between them. It is orientation-free (facet
normal and density jump flip signs together), non-negative by construction, and exactly zero both on
a flat boundary and where there is no boundary at all.

Add it as a penalty rather than a constraint — MMA already has the volume and the geometric bounds
to trade against, and that trade is where the volume collapses:

```python
S = rho.curvature(zeta=0.1)
terms.append(WEIGHT * S)          # weight in compliance units; see the scale note below
```

(This one is a sketch, not part of the script: the script uses perimeter control only.)

A weight needs a scale and the *design* cannot supply one, because at iteration 0 the density is
uniform and the bending is exactly zero. Take it from the **mesh** instead — what a single flat cut
already costs, purely from its own faceting. That floor is real (an unstructured interface zig-zags
between tetrahedra rather than lying in the plane it approximates, the same reason a straight bar's
perimeter measures above its length) but it does **not** track refinement: measured $50.7$ at
$h=0.5$ against $52.4$ at $h=0.35$, across a $2.6\times$ change in tet count. So `WEIGHT = w / S_ref`
keeps $w$ comparable across meshes.

The comparison that shows the two functionals are genuinely different: under a monotone staircase
boundary the perimeter *telescopes* to one horizontal unit per column plus the total rise, whatever
route the staircase takes. Three designs of identical volume and identical perimeter — $14.0000$ to
every decimal place — score $S = 2$, $10$, $12$, exactly their right-angle counts.

| | one big step | five small ones | a staircase |
|---|---|---|---|
| perimeter $P$ | $14.0000$ | $14.0000$ | $14.0000$ |
| bending $S$ | $2$ | $10$ | $12$ |

In 3-D the separation is milder and the honest number is the ratio *between* the functionals: a
square corrugation at fixed volume raises $P$ by $1.59\times$ and $S$ by $1.90\times$; scrambling
the same material raises $P$ by $14.6\times$ and $S$ by $48.2\times$. So bending is about
$1.2\times$ sharper on a fold and $3.3\times$ sharper on noise — worth its own term, and **not** a
replacement for perimeter control.

Under a deformable mesh the term is also differentiable in the node coordinates, which is half the
point: it gives node migration a reason to *align* the boundary rather than merely shorten it.

### The patch filter has a size limit, and it is lower than it looks

Eq. (18) is a **geometric mean** over $N-2$ factors, and a mean dilutes a single outlier by $1/N$.
So the criterion's discriminating power is set by how many elements meet at the vertex. Measured on
the shipped kernel (`tests/test_patch_filter_scaling.py`), with $f_\text{solid}=1$ throughout:

| $N$ | lone dense element | one-node connection | uniform grey | hinge / solid |
|---|---|---|---|---|
| 5 (3-D edge fan, $6T/E$) | 0.100 | 0.013 | 0.831 | 0.01 |
| **6** (2-D vertex, $3T/V$) | **0.178** | **0.038** | **0.842** | **0.04** |
| 8 | 0.316 | 0.112 | 0.853 | 0.11 |
| 12 | 0.501 | 0.755 | 0.862 | 0.76 |
| 27 (3-D vertex, $4T/V$) | 0.758 | 0.845 | 0.870 | 0.85 |

At the size a 2-D triangulation actually produces ($N\approx6$) the filter separates a defect from
a grey patch by a factor of $4.7$, which is what makes it work. **By $N=12$ three-quarters of that
is gone**, and a valence-12 vertex is not exotic on an unstructured mesh — so on a badly graded 2-D
mesh the filter quietly weakens where the patches are largest. At $N\approx27$, the size of a
tetrahedral **vertex** patch, a hinge sits within $3\%$ of uniform grey and nothing downstream can
act on it; SIMP cannot finish the job either, since $0.758^3 = 0.44$ of solid against $0.006$ for
the $0.178$ of a six-element patch.

This is a property of *any* mean — a density-weighted geometric mean with exponent $1/\sum\rho$
behaves the same — so it is not recoverable by reweighting. The practical consequences: a 3-D
**vertex** criterion needs an order statistic rather than eq. (18), while a 3-D **edge fan**
($6T/E\approx5.2$) sits in the regime where the formula is at its *strongest* — it discriminates a
hinge three times more sharply than the 2-D vertex patch it was designed for — and so transfers
verbatim. This is the extension Jung, Yun & Kim leave open in their §2.3.2.

## The objective is an integral

Compliance is the strain energy `C = a(u,u) = ∫ σ(u):ε(u) dΩ`, and it is written as exactly that —
the same bilinear form the weak statement is built from, integrated at the solution:

```python
eps = lambda w: jno.np.symgrad(w, [x, y])
a = lambda p, q: LAM * jno.np.trace(p) * jno.np.trace(q) + 2 * MU * jno.np.inner(p, q, n_contract=2)
E = EMIN + rho**penal * (E0 - EMIN)  # SIMP

fem = jno.fem(
    [
        E * a(eps(u), eps(v)),
        u(xl, yl) - (0.0, 0.0),
        jno.np.inner(jnp.array([0.0, 1.0 / SPAN]), v.bind(x=xt, y=yt)),
    ],
    quad_degree=2,
)
return rho, (E * a(eps(u), eps(u))).integrate(fem).name("C"), fem
```

and, in the script's main body, `rho_e = rho.reshape(-1)` (`(n_cells, 1)` to `(n_cells,)`; see below) and
`volume = (rho_e * cellv).sum / (VOLFRAC * cellv.sum)`, which is not an `.integrate(fem)` — see below. The
problem is a function, `cantilever(d, density, penal, physical)`, so the optimisation and the reanalysis
below solve literally the same weak form on different meshes.

!!! warning "`reshape(-1)` is load-bearing, and omitting it fails silently"
    A P0 parameter evaluates to `(n_cells, 1)` while `cell_volume()` is `(n_cells,)`, so
    `rho * cellv` broadcasts to an `(n_cells, n_cells)` **outer product** whose `.sum` is
    `n_cells` times too large. Nothing raises — it is a valid shape. The volume constraint then
    reads as satisfied at a design carrying almost no material, and compliance climbs instead of
    falling. Measured on a 128-cell 2-D problem: the constraint reported `1.0000` while the design
    it accepted had a volume fraction of `0.0078`, and compliance ran to `4.5e4` against the `18.6`
    the flattened form reaches on the same 12 iterations.

`.integrate(fem)` inherits the quadrature the operator was assembled with, so this equals `f·u`
exactly rather than to within a quadrature error nothing reports. The `fem` is named because it is
the one thing the expression cannot supply: a trial symbol carries its basis, but not the solution
values, the assembly quadrature, or which system to differentiate through. Every functional over one
`fem` shares a single solve.

**Use it where quadrature is actually needed.** `rho.integrate(fem)` gives the right volume, but ρ is
piecewise constant, so `∫ρ dΩ` is exactly `Σ ρ_k |K|` — and routing it through the functional runs a
full element map, plus its backward pass, to compute a weighted sum. Measured on this problem, at 400
iterations: compliance as an integral costs **84 s against 80 s** for the frozen-load-vector version,
about 4 %; adding the volume as an integral too pushed the same run past **7 minutes**. The rule that
falls out is not "avoid the functional" but "use it for what has an integrand" — an energy density
needs the basis and the quadrature, a per-element sum does not.

This matters past tidiness. The objective used to be a dot product against a load vector evaluated
outside the trace, and the volume a lambda over `cell_volume()` — so every new objective needed its
own reduction over the DOF vector. As integrals, a stress constraint
(`((sigma_vm/SIG_Y)**p).integrate(fem)`), a compliant mechanism's output displacement, and multiple
load cases are all the same one construct.

### Pick the solver — in 3-D it is most of the run

`integrate(fem, solver=...)` selects the backend for the solve every functional over that `fem`
shares. It is the single biggest lever on a design loop, because the solve runs once forward and
once adjoint per iteration on a **sparsity that never changes** — relocation moves nodes, not
connectivity — so a backend that caches its symbolic analysis pays only the numeric
re-factorisation:

```python
C = (E * a(eps(u), eps(u))).integrate(fem, solver=jno.solve.lu(backend="pardiso"))
```

Measured on the 3-D cantilever, per design iteration, against the default:

| tetrahedra | default | `backend="pardiso"` | speed-up |
|---|---|---|---|
| 2,847 | 620 ms | 335 ms | 1.9x |
| 8,802 | 2,115 ms | 665 ms | 3.2x |
| 14,063 | 4,014 ms | 810 ms | **5.0x** |

The margin grows with the mesh because the two scale differently on this operator — the default's
SuperLU costs $O(n^{1.9})$ against PARDISO's $O(n^{1.55})$ — so it is worth most exactly where it is
needed. Two reasons the headroom is there: the stiffness is symmetric positive definite (to
$5.6\times10^{-17}$) while the default throws a general LU at it, and the default re-runs its
symbolic analysis every call.

!!! warning "`backend="pardiso"` is not usable with the patch filter yet"
    Those timings are measured on **plain SIMP with a volume constraint** — no
    `rho.constrain(d.patch_filter())`. With the patch filter in place the PARDISO backend aborts the
    process with a glibc `double free or corruption`, at every mesh size tried. Controlled A/B, with
    no CUDA device visible: pardiso alone works, the filter alone works under the default backend,
    the *pair* dies. It is not the GPU, not MKL threading, not `pure_callback` concurrency, not the
    adjoint/transpose path, and not cache eviction — each was checked and ruled out; the cause is
    still open.

    So on a **design** run today the default backend is the one that works, and the speed-up above
    is available only to problems that do not reparameterise their density. That is what bounds a
    30-minute run to roughly **14k elements at ~350 iterations** rather than 65k.

An **iterative** solver is not the answer here, which is worth stating because it is the usual
advice at this size: smoothed-aggregation AMG with elasticity's near-nullspace converges fine
(residual $10^{-11}$) but needs 103–145 CG iterations against the $10^3$ SIMP contrast, landing at
244–1250 ms — an order of magnitude worse than the direct factorisation. Contrast is what makes a
SIMP system hard for a multigrid hierarchy, and it is exactly what topology optimisation creates.

## Every sensitivity is automatic

The paper hand-derives $\partial C/\partial\rho$ and $\partial C/\partial d_{x_i} = -\sum_{j\in
S_i}(u^j)^{\mathsf T}(\partial k^j_0/\partial d_{x_i})u^j$ — the derivative of each element stiffness
with respect to its three nodes' coordinates — across two pages. None of that is written here.
`fem.solve()` is a differentiable trace node and trainable coordinates are ordinary parameters, so
MMA gets its gradients from AD.

## Always reanalyse — and calibrate the reanalysis

An optimiser that moves nodes can lower compliance either by improving the structure or by distorting
elements until they under-integrate strain energy, and **it cannot tell those apart from the inside**.
The check is to transfer the converged density to a clean, undistorted mesh and re-solve:

```python
d_ref = jno.shape.rect(0, 0, L, H, size=h / 2).domain()
rho_ref = d.transfer_cell_field(rho_f, d_ref, points=pts_f, outside=1e-3)  # points= -> deformed source
```

The clean problem is `cantilever(d_ref, ...)`, whose compliance is the strain-energy integral on the fine
mesh. A raw gap is not by itself a distortion measurement — the reference mesh is finer, and a coarse mesh
is over-stiff on its own. The script therefore also runs a **control** carrying no design and no
distortion at all (the uniform density $0.4$ on the undeformed mesh and on the clean one). Here that
control shows only $+0.3\%$, so the reference mesh is genuinely converged and the excess is attributable
to the moved nodes. Skipping this control is how a load-application bug or a plain refinement effect gets
reported as a method result.

??? note "The standalone reanalysis script"
    The optimisation script already ends with this check. The separate script below does it again on a
    *saved* design, and adds one thing: the same comparison with the density thresholded at 0.5 into a
    binary layout. It is a **CLI tool**, not a runnable example — it takes the converged design and
    re-solves it on a clean mesh:

    ```bash
    python topology_optimisation_reanalysis.py --design <design>.npz [--h-design 0.5] [--h-fine 0.25] [--threshold 0.5]
    ```

    The optimisation script writes that `.npz` (`pts`, `cells`, `rho_e`: the final node positions, the
    triangles and the physical density) next to its figure data when it is run with the environment
    variable `JNO_FIGURE_DATA` set to a folder. On the design of the result below it gives, from the same
    weak form as the run (clamped root, unit load over the tip): $C=79.5897$ on the design's own mesh,
    $81.5348$ on the clean mesh of 66,626 elements ($+2.44\%$), and for the binary layout $76.91$ against
    $79.21$ ($+2.98\%$). The first two are the numbers of the table below.

    ```python
    --8<-- "tutorials/inverse-design/topology_optimisation_reanalysis.py:code"
    ```

## Result

16,828 elements, 17,190 dofs (mesh size $0.5$), 400 iterations, about 3.5 minutes on a CPU:

| quantity | value |
|---|---|
| compliance, own deformed mesh | $79.59$ |
| compliance, clean mesh (66,626 elements) | $81.53$ &nbsp; (raw gap $+2.4\%$) |
| control, uniform density, no distortion | $666.87 \to 668.70$ &nbsp; ($+0.3\%$ discretisation) |
| over-report attributable to the moved nodes | $+2.2\%$ &nbsp; (**but see below**) |
| perimeter $P$ | $531.0$ against target $P^\*=650$ |
| volume fraction / $M_{nd}$ / inverted elements | $0.3998$ / $0.034$ / $0$ |

The page used mesh size $1$ (4,226 elements) before. On this machine the rewritten script at that size
reproduces the earlier script's numbers to every printed digit (compliance $77.8387$, clean mesh $81.8457$,
control $661.2830\to666.8664$, over-report $+4.3\%$, $P=390.695$, $M_{nd}=0.0553$), so the new
numbers are a finer mesh and not a different code path. The load patch keeps its height of 2 at the
finer mesh; the other constants scale with the edge length as in the paper (node move bound $2h$,
element-volume bounds in $h^2$).

### Which of these numbers are reproducible

Not all of them, and the difference matters more than any single value. Four runs of this script —
one before the objective was rewritten as an integral, two after, differing only in the Python
and JAX build they ran on, and run D on a later jNO (parameters float64 since #123). All four are at mesh
size $1$ (4,226 elements), the mesh of the earlier version of this page; the run in the table above is at
size $0.5$ and is a fifth sample of the same kind (compliance $79.59$ with a $0.5$ mesh, $P=531$,
over-report $+2.2\%$):

| | run A | run B | run C | run D |
|---|---|---|---|---|
| compliance | $78.45$ | $78.33$ | $78.64$ | $78.41$ |
| volume fraction | $0.400$ | $0.3998$ | $0.3999$ | $0.4000$ |
| $M_{nd}$ | $0.075$ | $0.066$ | $0.071$ | $0.062$ |
| perimeter $P$ | $587.2$ | $504.1$ | $530.7$ | $445.9$ |
| over-report | $+13.6\%$ | $+5.4\%$ | $+10.2\%$ | $+4.2\%$ |

**Compliance and volume fraction are stable** to a fraction of a percent — they are what the problem
actually pins down. **The perimeter and the reanalysis gap are not**: they span $446$–$587$ and
$+4.2$–$+13.6\%$. Runs B and C are the *same source code*, so this is not the rewrite; it is the
problem. It is non-convex, and MMA's asymptote update is *history-dependent with a branch in it* — a
variable that just reversed direction has its asymptotes pulled in, one moving steadily has them
pushed out — so a change in the last bit of a floating-point operation flips that test for some
variable, and the trajectories separate from there into different local optima.

(It is **not** the SIMP continuation, which would be the obvious suspect. Measured on this
configuration at mesh size $1$: `penal` stays at $3.0$ and the continuation fires **zero** times in 400
iterations.)

The practical consequence: quote the over-report as a range, "$+4$ to $+14\%$", and not to three figures, and
treat a single run's perimeter as one sample rather than a measurement. ($C = f\cdot u$ and
$C = \int \sigma(u){:}\varepsilon(u)\,d\Omega$ agree in value and in gradient analytically — both
reduce to $-u^{\mathsf T}(\partial K/\partial\rho)u$ — so the rewrite changes the arithmetic path,
not the objective.)

Perimeter control earns its place, though not in every column. Running the same script with
`PSTAR = 0.0` gives $P=849.2$, $C=80.23$, $M_{nd}=0.127$ and an over-report of $+21.6\%$ (measured on
the previous spelling of the objective and not re-run since). Against the spread above, the
**binariness** separates cleanly — $M_{nd}$ $0.127$ uncontrolled against $0.062$–$0.075$ controlled —
and the perimeter obviously does. The **over-report comparison does not**: $+21.6\%$ against a
controlled range of $+4.2$–$+13.6\%$ is a difference of the same size as the run-to-run scatter, so
one uncontrolled run is not enough to claim it. What survives is the binariness, and the mechanism
behind it: a design held to a length scale has fewer fine features to farm discretisation error with.

Do **not** read the accompanying drop in compliance ($80.23 \to 78.45$) as perimeter control being
free. Without a length-scale restriction the continuum problem is not well posed — that is exactly
why Ambrosio & Buttazzo introduced the perimeter constraint and Haber, Jog & Bendsøe implemented it —
and numerically the unregularised run fragments instead of converging. On the companion half-MBB
problem the uncontrolled run measurably fails to settle: doubling the iteration budget moved
compliance the *wrong* way, $209.9 \to 224.5$, with perimeter rising $1274 \to 1302$. An
uncontrolled baseline is therefore a poor reference point, and the honest claim here is that
perimeter control makes the problem tractable enough to converge — not that it costs nothing.

For scale, the paper reports $+17.6\%$ for conventional elements on its own cantilever and closes the
gap to $-0.5\%$ with the interpolation-cover enrichment of its 2026 follow-up
(Computers & Structures **331** (2026) 108403), which this tutorial does not implement.

## What to notice

- `.trainable()` on coordinates must precede `jno.fem(...)`.
- `space="P0"` gives one design value per element; `jno.np.parameter` sizes it from the symbol.
- `jno.le(...)` = constraint the optimiser sees but does not descend; `rho.constrain(...)` =
  reparameterisation the *physics* sees. They are not interchangeable — MMA only gets a multiplier
  for the former.
- A near-point traction must be applied over a span that the node predicate actually covers: `y < SPAN`
  drops the facet ending exactly at `SPAN`, which silently scales the load by $(\mathrm{SPAN}-h)/\mathrm{SPAN}$.
- `x64` is on — the $p=50$ aggregation needs the exponent range.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/inverse-design/topology_optimisation_cantilever.py:code"
    ```
