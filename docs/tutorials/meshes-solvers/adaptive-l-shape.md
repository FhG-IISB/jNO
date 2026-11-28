# Adaptivity: h, r and p on one problem

<span class="tutorial-tag">FEM</span> [:material-download: `adaptive_l_shape.py`](adaptive_l_shape.py){ .tutorial-download download="adaptive_l_shape.py" }

jNO adapts a discretisation three ways, all through the same `adapt=` slot on `fem.solve`:

- **h** — `jno.solve.remesh()` / `refine()`: **add** elements where the error is.
- **r** — `jno.solve.relocate()`: **move** a fixed node set down a differentiable objective.
- **p** — `jno.solve.enrich()`: **raise the local order**, leaving the mesh alone, by switching
  interpolation covers on at the marked nodes (`space="cover"`).

They are being compared, so they all run on the **same problem**, from the same coarse mesh, against the
same reference, measured by the same functional:

$$-\Delta u = f \quad\text{on the L-shape},\qquad u=0 \ \text{on } \partial\Omega$$

with $f$ a compact $C^3$ bump in the lower-right arm. That carries **two features of different
character at once** — the re-entrant corner's $r^{2/3}$ singularity, and a smooth localized bump — so one
run exercises both regimes. The boundary condition is homogeneous on purpose: a cover field's trace is
only the P1 interpolant of an *inhomogeneous* $g$, so $u=0$ keeps that documented scope limit out of a
comparison it would otherwise distort.

![The three adaptive methods on the L-shaped domain, from the same coarse mesh: h adds elements (left, the mesh refining around the bump and the re-entrant corner), r moves a fixed node set (middle), p switches on higher-order covers at marked nodes (right, orange dots). The blue circle is the bump, the orange cross the corner.](adaptive_l_shape.gif)

*The computed meshes after each adaptation step (h: four refinement rounds; r: 31 relocation iterations; p: five enrichment rounds). The still below shows the reference solution next to the end states.*

![The reference solution u on the L-shape (corner marked), the final h mesh with 698 nodes, the relocated mesh, and the p-enriched node set (59 % of the nodes).](adaptive_l_shape.png)

## Result

| method | error $E_\text{ref}-E$ | active DOFs | |
|---|---|---|---|
| coarse start | 5.590e-03 | 147 | |
| **h** | 6.082e-04 | 614 | 9.2× lower |
| **r** | 7.996e-03 | 147 (+0) | **worse than the start** |
| **p** | 1.918e-04 | 357 (59 % enriched) | 29.1× lower |
| **h then p** | **1.202e-04** | 771 (62 %) | **46.5× lower** |

The run takes about 5 minutes on a CPU (reference 11,805 DOFs).

p reaches **3.2× lower error than h with 58 % of the DOFs**, and composing the two beats either alone.

!!! warning "The r row is worse than the start, and the objective is why"
    Relocation descends a *mesh functional*, and the default one — arclength equidistribution — targets
    **resolution**, not this error. It keeps the mesh sane (smallest angle 42.7° → 33.0°) and does not
    help here.

    `objective="energy"` descends the **Ritz functional** $J(v)=\tfrac12 a(v,v)-(f,v)$ instead. Galerkin
    orthogonality gives $J_h-J_\text{exact}=\tfrac12\|u-u_h\|_E^2$, so lowering $J_h$ lowers the error
    itself: on this problem it cuts it to **0.70×** at fixed DOFs (smallest angle 42.7° → 28.1°), against
    1.43× for the default. That needs the bump integrated accurately, `jno.fem(..., quad_degree=4)`. At
    the default degree $J_h$ is computed with the quadrated load, and the descent lowered it by moving
    vertices so the quadrature over-counted the bump. It landed *above* the converged energy, an
    improvement that exists only in the quadrature.

    (Until #114 `objective="energy"` descended $a(u_h,u_h)$ whatever the load. With a source that is
    $-2J_h$, so it walked away from the solution: the true error rose 3.6× and the smallest angle fell to
    3.2°.)

## Where each method spent its DOFs

This is the interesting half, and one problem with two features is what makes it visible:

```
p put its covers:    corner  81% | bump 100% | elsewhere  49%
h put its elements:  corner 0.0239 | bump 0.0128 | elsewhere 0.0281  (mean cell size)
```

Both concentrate on the **bump**, because at this resolution the bump dominates the error budget — the
smooth feature is simply where the error is. What separates them is the price: p buys its accuracy at
1.5 extra DOFs per marked node, h by adding nodes and elements outright.

The corner is what neither fully resolves alone, and it is why **h then p** wins: refine the mesh where
regularity is the limit, then raise the order where smoothness pays.

## Choosing between them

| the solution is… | reach for | why |
|---|---|---|
| singular (corner, crack, shock) | **h** | order cannot buy a rate the regularity does not support |
| smooth, resolved, the feature moves | **r** | no new DOFs; the mesh follows the feature |
| smooth, localized, under-resolved | **p** | order is far cheaper per DOF than nodes |

The first row is measured, not asserted: on the pure singular-mode L-shape (all error at the corner,
nothing smooth to enrich) h cuts the energy error by **72 %** while p manages **4 %** for 75 % more DOFs.
$r^{2/3}\notin H^2$, and a higher-order space buys its rate from smoothness the solution does not have.

## What to notice

- **All three are one argument.** `remesh()`, `relocate()` and `enrich()` all return an `AdaptSpec` for
  the same `adapt=` slot; the weak form — the physics — is untouched by the choice.
- **The functional has to be space-agnostic.** $E=\tfrac12\int|\nabla u_h|^2$ is read off the assembled
  form, `0.5 * u @ fem.eval(stiff, u)`, so P1, a relocated mesh and an enriched space are measured the
  same way. A geometric formula on the vertex values is **blind to p**: a cover's coefficients are the
  local gradient, so they move $u_h$ *between* nodes and barely move the nodal values. Measured that
  way, enriching 5 % of the nodes and enriching all of them are indistinguishable.
- **The reference must out-resolve everything measured against it.** A P1 reference is not good enough
  here — an enriched run beats a much larger P1 reference outright, which shows up as a *negative*
  error. The reference is a fully enriched (third-order) solve, and an assert fails if it ever fails to
  bound a run.
- **`theta` means the same thing everywhere** — Dörfler bulk marking, over cells for h and over **nodes**
  for p. For p it runs over the *unenriched* nodes only: splitting a cell drops its indicator, so an
  h-loop can re-rank the whole field each round, but enriching a node does not move a geometric
  criterion at all, and ranking globally would re-mark the same nodes forever.
- **`n_dofs` in a p-run's history is the ACTIVE count.** The padded layout gives every node its cover
  slots whether or not it is enriched, so the total never changes; an unenriched node has its slots
  pinned, and `max_dofs` budgets against the free count.
- **A fresh `enrich` starts from plain P1.** Calling it on a field that is already uniformly
  `space="cover"` therefore *removes* enrichment before adding it back selectively — the active DOF
  count goes **down** at that call (the active count of the h-then-p run drops at that call and ends at 771). A fresh cover field carries
  no mask, and a loop that began fully enriched would have nothing left to select. Calling `enrich` a
  **second** time is the other case: it resumes from the mask the first call left, so two budgeted
  runs compose instead of the second undoing the first.
- **Two API frictions worth knowing.** `adapt=` does not take the `linear=` slot on a steady problem, so
  a non-default linear solver is passed positionally as `solve_fn`; and an `adapt=` driver returns the
  *vertex view*, which for a cover field is only the value slots — re-solve on the final space (the loop
  leaves `fem` bound to it) when you need the full coefficient vector.

## The script

```python
--8<-- "tutorials/meshes-solvers/adaptive_l_shape.py:code"
```
