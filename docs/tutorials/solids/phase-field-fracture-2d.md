# Brittle fracture: a fourth-order phase field on the Morley element

<span class="tutorial-tag">FEM</span> [:material-download: `phase_field_fracture_2d.py`](phase_field_fracture_2d.py){ .tutorial-download download="phase_field_fracture_2d.py" }

A cracking solid minimizes elastic energy plus fracture (crack-surface) energy. The **variational
phase-field** model regularizes the sharp crack by a smooth damage field $d\in[0,1]$ (0 = intact, 1 = broken)
over a length $\ell$. Borden, Hughes, Landis & Verhoosel (2014) use a **fourth-order** regularization whose
crack-surface density carries a second-derivative term, giving the damage a biharmonic operator with the 1D
optimal profile

$$
d(x) = \left(1 + \tfrac{|x|}{\ell}\right) e^{-|x|/\ell}.
$$

A 4th-order weak form needs a **special biharmonic element**: plain $C^0$ Lagrange is non-convergent. Two
work: the conforming $C^1$ **Argyris** (21 DOF, accurate) and the **non-conforming Morley** triangle (6 DOF:
value at the 3 vertices + normal derivative at the 3 edge midpoints). This tutorial uses **Morley**: at ~3.5×
fewer DOF it clears the Argyris construction memory ceiling and scales to the **fine mesh a sharp crack
needs**. Because Morley is non-conforming, the biharmonic form is the **full-Hessian inner product**
`ddot(hess(di), hess(qi))`; the Laplacian form $\int\Delta d\,\Delta\varphi$ is *singular* for Morley.

![The damage field of a square plate with three round holes and a notch cut into its left side, pulled in tension, in greys from white (intact) to black (broken). A dark band starts at the notch tip, bends towards the first hole, passes it and runs on to the right edge beside the third hole, so that the plate ends in two pieces; the holes are white discs with a thin outline.](phase_field_fracture_2d.gif)

The specimen is a unit square with a notch cut into its left side (a real slit, 0.25 long and 0.02 wide, not a
seeded damage) and three round holes (radii 0.09, 0.09 and 0.07), clamped at the bottom and pulled at the top
by an imposed displacement $\delta$. Each frame is the damage solved at one load step, drawn on the mesh
itself: the vertex values of the Morley damage field (clipped to $[0,1]$ as in the solve). The thin grey line is
the edge of the plate: outer sides, notch and holes. The animation runs until the plate is broken through.

## Alternate minimization: two linear solves, coupled by two scalar fields

We use the *canonical* **alternate minimization** (Bourdin–Francfort–Marigo). With the AT2 degradation
$g(d)=(1-d)^2+\eta$ each sub-problem is **linear** given the other field. The elasticity problem is
degraded by $g(d)$ and loaded by a unit top displacement (by linearity $u=\delta\,\hat u$); the damage
problem is driven by the tensile strain-energy history $H=\max_t\psi^+(\varepsilon(u))$ (irreversible: no
crack healing):

```python
u, dd, g = d.unknown.vector(2), d.unknown.scalar(space="Morley"), d.unknown.scalar(name="g")
v, q = u.test(), dd.test()
H = jno.np.parameter(g.test(), name="H")  # tensile-energy history, drives damage
gd = jno.np.parameter(g.test(), name="gd")  # stiffness degradation g(d)

eps = lambda w: jno.np.symgrad(w, [x, y])
ddot, tr = lambda a, b: jno.np.inner(a, b, n_contract=2), jno.np.trace
hess = lambda w: jno.np.hessian(w, [x, y])
di, qi = dd.bind(x=x, y=y), q.bind(x=x, y=y)
# Morley is non-conforming: the biharmonic term is the full Hessian product, not the Laplacian one
regularization = 2 * Gc * ell * (di.x * qi.x + di.y * qi.y) + Gc * ell**3 * ddot(hess(di), hess(qi))

damage = jno.fem([(2 * H + Gc / ell) * di * qi + regularization - 2 * H * qi])
elasticity = jno.fem(  # unit top displacement; by linearity u = delta * u_hat
    [gd * (lam * tr(eps(u)) * tr(eps(v)) + 2 * mu * ddot(eps(u), eps(v))), u(*cb) - (0.0, 0.0), u(*ct) - (0.0, 1.0)]
)
```

The fields couple through two scalars, $g(d)$ and $H$, both passed to `fem.solve` by name through
`jno.np.parameter` (the field-coefficient path). Each Morley assemble and solve is wrapped in `jax.jit`, so it
compiles **once** (eager re-assembly in a Python loop is ~100× slower); the sparse-direct `lu` slot solves them.

!!! note "A hand-written loop"
    The second-order [SENT tutorial](phase-field-fracture-sent.md) is a single term list (history, bound and
    alternating solver are terms and slots). That load-path march does not yet carry a Morley or Argyris
    block, so this tutorial keeps its own Python loop over the load steps and the tensile energy as a few
    lines of numpy. The gap is filed as a git-bug issue.

## The load path, and when the plate is broken

The load steps are adaptive, written as a plain loop: a step is halved and repeated when the damage jumps by
more than 0.03 anywhere, and doubled (up to 0.005) when it moves by less than 0.01, so the steps are small
exactly where the crack runs. The loop ends when the plate is **separated**: the vertices with $d>0.5$ contain
a connected path from the notch tip to the right edge (a connected-components test on the mesh edges), and the
reaction has fallen below a tenth of its peak.

```python
def separated(dvals):  # a connected set of vertices with d > 0.5 runs from the notch tip to the right edge
    dead = (dvals > 0.5)[edges].all(1)
    label = connected_components(coo_matrix((np.ones(dead.sum()), tuple(edges[dead].T)), shape=(nv, nv)), directed=False)[1]
    tip = (np.abs(nodes[:, 1] - 0.5) < 0.05) & (np.abs(nodes[:, 0] - 0.25) < 0.05) & (dvals > 0.5)
    return bool(set(label[tip]) & set(label[(nodes[:, 0] > 1 - 1e-9) & (dvals > 0.5)]))
```

## Result

The mesh has 8749 vertices and 17 098 triangles (34 598 damage DOFs), graded from $h=0.008$ in the band where
the crack may run ($h/\ell=0.13$) to $0.05$ far from it; the 68 load steps take about 14 minutes.

```
fracture of a plate with holes, Morley: nv=8749 nc=17098 damage dofs=34598  ell=0.06  h_min/ell=0.13
  profile RMS vs 4th-order 0.001, vs 2nd-order 0.193  (156.1x better)
  68 load steps to delta=0.100; peak reaction 3.349e-02 at delta=0.073; final 3.002e-03
  plate separated by the crack: True  (2603/8749 damaged)
```

Two checks stay from the single-notch version. The **profile**: with $d=1$ and $\partial_n d=0$ pinned on one
edge of a strip and no source, the computed damage lies on $(1+r/\ell)e^{-r/\ell}$ to $\text{RMS}\approx
10^{-3}$, over 150 times closer than the kinked 2nd-order shape: the non-conforming Morley element captures the
smooth 4th-order profile. And the **separation**: the crack runs from the notch through the plate to the free
edge, so the plate is in two pieces and the reaction has fallen to 9 % of its peak (not to zero: the
degradation floor $\eta$ keeps a little stiffness). The reaction force is the textbook brittle response: a
peak at $\delta=0.073$ as the crack leaves the notch, then softening (it is an energy-based proxy
$\propto \sum g(d)\,\psi^+\,\mathrm{area}$, so its *shape* is meaningful rather than its calibrated
magnitude). The "damaged" count is the number of vertices with $d>0.5$ at the last load step.

!!! note "References"
    L.S.D. Morley, *The triangular equilibrium element in the solution of plate bending problems*, Aeronautical
    Quarterly **19** (1968) 149–169 — the non-conforming element. M.J. Borden, T.J.R. Hughes, C.M. Landis,
    C.V. Verhoosel, CMAME **273** (2014) 100–118 — the fourth-order phase-field model. B. Bourdin, G.A.
    Francfort, J.-J. Marigo, *The variational approach to fracture*, J. Elasticity **91** (2008) 5–148 —
    alternate minimization. C. Miehe, M. Hofacker, F. Welschinger, CMAME **199** (2010) 2765–2778 — the
    tension/compression (spectral) split.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/phase_field_fracture_2d.py:code"
    ```
