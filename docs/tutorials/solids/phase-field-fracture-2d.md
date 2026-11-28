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

![The damage field of a square specimen pulled in tension, in greys from white (intact) to black (broken): a dark band grows from the notch on the left edge towards the right edge. It is shown for the load step at which the d = 0.5 contour first spans the specimen; the animation steps through all 60 load steps.](phase_field_fracture_2d.gif)

Each frame is the damage solved at one of 60 load steps, drawn on the mesh itself: the vertex values of the
Morley damage field (clipped to $[0,1]$ as in the solve), refined along the crack path $y=0.5$.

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

## Result

A square specimen with a seeded notch is pulled in tension; the crack initiates at the notch and propagates
across. The mesh has 2925 vertices and 5714 triangles (11 563 damage DOFs), graded from $h=0.008$ on the crack
path ($h/\ell=0.10$) to $0.04$ far from it; the 60 load steps take about 5 minutes.

```
phase-field fracture, Morley: nv=2925 nc=5714 damage dofs=11563  ell=0.08  h_min/ell=0.10
  profile RMS vs 4th-order 0.004, vs 2nd-order 0.136  (33.2x better)
  crack front x: 0.41 -> 1.00  (2153/2925 damaged)
  peak reaction 2.950e-02 at delta=0.073; final 2.576e-03 (softening)
```

A controlled profile check confirms that the non-conforming Morley element **captures the smooth 4th-order
profile**: with $d=1$ and $\partial_n d=0$ pinned on one edge and no source, the computed damage lies on
$(1+r/\ell)e^{-r/\ell}$ to $\text{RMS}\approx4\times10^{-3}$, more than 30 times closer than the kinked
2nd-order shape. Because Morley is cheap (6 DOF vs Argyris's 21), the coupled solve runs on a fine mesh that the
conforming $C^1$ element cannot reach (its construction runs out of memory there), and the crack band is set
by $\ell$ rather than by the mesh. The reaction force shows the textbook brittle response: a peak at
$\delta=0.073$ as the crack advances, then softening (the reaction is an energy-based proxy
$\propto \sum g(d)\,\psi^+\,\mathrm{area}$, so its *shape* is meaningful rather than its calibrated
magnitude). The "damaged" count in the log is the number of vertices with $d>0.5$ at the last load step, after
the crack has spanned the specimen.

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
