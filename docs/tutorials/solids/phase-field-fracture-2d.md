# Brittle fracture: a fourth-order phase field on the Morley element

<span class="tutorial-tag">FEM</span> [:material-download: `phase_field_fracture_2d.py`](phase_field_fracture_2d.py){ .tutorial-download download="phase_field_fracture_2d.py" }

A plate with three holes and a notch is pulled apart. A crack starts at the notch, bends towards a hole, passes it
and runs on to the free edge until the plate is in two pieces. The crack is a smooth damage field, and its
fourth-order regularisation needs a special biharmonic element: the non-conforming Morley triangle.

![The damage field of a square plate with three round holes and a notch cut into its left side, pulled in tension, in greys from white (intact) to black (broken). A dark band starts at the notch tip, bends towards the first hole, passes it and runs on to the right edge beside the third hole, so that the plate ends in two pieces; the holes are white discs with a thin outline.](phase_field_fracture_2d.gif)

The damage at each load step, from white (intact) to black (broken), on a unit square clamped at the bottom and
pulled at the top. The notch is a real slit, and the holes are cut out of the geometry.

## The problem

A cracking solid minimises its elastic energy plus the crack-surface energy. The variational phase field smears the
crack over a length $\ell$ with a damage $d\in[0,1]$. The fourth-order model of Borden, Hughes, Landis & Verhoosel
(CMAME 273, 2014) has a crack density with a second-derivative term, so the damage equation is biharmonic,

$$\Big(2H+\frac{G_c}{\ell}\Big)d - 2G_c\ell\,\Delta d + G_c\ell^3\,\Delta^2 d = 2H,$$

with the optimal 1-D profile $d(x)=\left(1+|x|/\ell\right)e^{-|x|/\ell}$. The elasticity is degraded by
$g(d)=(1-d)^2+\eta$ and driven by the tensile energy history $H=\max_t\psi^+(\varepsilon(u))$, so cracks cannot heal.

## The jNO code

A fourth-order weak form needs a biharmonic element; the Morley triangle (value at the vertices, normal slope at
the edge midpoints) has six unknowns, few enough for the fine mesh a sharp crack needs. Being non-conforming, it
takes the full-Hessian product rather than the Laplacian one. The two sub-problems of alternate minimisation
(Bourdin, Francfort & Marigo) are linear given the other field, and they couple through two field coefficients,
$g(d)$ and $H$:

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

The load steps adapt: a step is halved when the damage jumps by more than 0.03 anywhere and doubled when it moves by
less than 0.01. The run ends when a connected path of broken vertices links the notch to the right edge.

## Result

8749 vertices, 17 098 triangles (34 598 damage unknowns), $h_{\min}/\ell=0.13$, 68 load steps:

| check | result |
|---|---|
| 1-D profile against $(1+r/\ell)e^{-r/\ell}$ | RMS $10^{-3}$ (156 times closer than the second-order shape) |
| plate separated by the crack | yes |
| reaction: peak / final | $3.35\times10^{-2}$ at $\delta=0.073$ / 9 % of the peak |

## References

L.S.D. Morley, *Aeronautical Quarterly* **19** (1968) 149–169. M.J. Borden, T.J.R. Hughes, C.M. Landis,
C.V. Verhoosel, *CMAME* **273** (2014) 100–118. B. Bourdin, G.A. Francfort, J.-J. Marigo, *J. Elasticity* **91** (2008)
5–148. C. Miehe, M. Hofacker, F. Welschinger, *CMAME* **199** (2010) 2765–2778.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/phase_field_fracture_2d.py:code"
    ```
