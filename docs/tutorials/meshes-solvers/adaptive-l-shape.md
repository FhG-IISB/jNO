# Adaptivity: h, r and p on one problem

<span class="tutorial-tag">FEM</span> [:material-download: `adaptive_l_shape.py`](adaptive_l_shape.py){ .tutorial-download download="adaptive_l_shape.py" }

Where should a finite-element solution spend its unknowns? jNO adapts a discretisation three ways: **h** adds
elements where the error is, **r** moves a fixed set of nodes, and **p** raises the local order of the
approximation. All three run on one problem with two features of different character: the singularity at a
re-entrant corner and a smooth, localised bump.

![The three adaptive methods on the L-shaped domain, from the same coarse mesh: h adds elements (left, the mesh refining around the bump and the re-entrant corner), r moves a fixed node set (middle), p switches on higher-order covers at marked nodes (right, orange dots). The blue circle is the bump, the orange cross the corner.](adaptive_l_shape.gif)

The meshes after each adaptation step, from the same coarse start: h refines (left), r moves the nodes (middle), p
switches on higher-order covers at the marked nodes (right).

![The reference solution u on the L-shape (corner marked), the final h mesh with 698 nodes, the relocated mesh, and the p-enriched node set (59 % of the nodes).](adaptive_l_shape.png)

## The problem

$$-\Delta u = f \quad\text{on the L-shape},\qquad u=0 \ \text{on } \partial\Omega,$$

with $f$ a compact $C^3$ bump in the lower-right arm. Near the re-entrant corner the solution behaves like
$r^{2/3}$. The error is measured in energy, $E_\text{ref}-E$ with $E=\tfrac12\int|\nabla u_h|^2$, against a fully
enriched reference with 11,805 unknowns.

## The jNO code

The three methods are one argument, the `adapt=` slot of `fem.solve`; the weak form is untouched by the choice:

- `jno.solve.remesh()` / `refine()`: h, Dörfler marking over cells;
- `jno.solve.relocate(objective="energy")`: r, descending the Ritz functional $J(v)=\tfrac12a(v,v)-(f,v)$, which by
  Galerkin orthogonality lowers the energy error itself;
- `jno.solve.enrich()`: p, switching on interpolation covers (`space="cover"`) at the marked nodes.

The energy is read off the assembled form, so P1, a relocated mesh and an enriched space are measured the same way:

```python
energy = 0.5 * u @ fem.eval(stiff, u)
```

## Result

| method | error $E_\text{ref}-E$ | active unknowns | |
|---|---|---|---|
| coarse start | 5.590e-03 | 147 | |
| h | 6.082e-04 | 614 | 9.2× lower |
| r (default arclength objective) | 7.996e-03 | 147 | worse than the start |
| p | 1.918e-04 | 357 (59 % enriched) | 29.1× lower |
| h then p | 1.202e-04 | 771 (62 %) | 46.5× lower |

The default relocation objective targets resolution, not this error; `objective="energy"` cuts the error to 0.70×
at fixed unknowns. p reaches 3.2× lower error than h with 58 % of the unknowns, and h then p beats both: refine
where the regularity is the limit, raise the order where smoothness pays. On a pure corner singularity, with
nothing smooth to enrich, h cuts the error by 72 % and p by 4 %.

| the solution is… | reach for |
|---|---|
| singular (corner, crack, shock) | h |
| smooth and resolved, the feature moves | r |
| smooth, localised, under-resolved | p |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/meshes-solvers/adaptive_l_shape.py:code"
    ```
