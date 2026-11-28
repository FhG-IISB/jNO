# An elastic cantilever beam

<span class="tutorial-tag">FEM</span> [:material-download: `linear_elasticity_cantilever.py`](linear_elasticity_cantilever.py){ .tutorial-download download="linear_elasticity_cantilever.py" }

A real solid-mechanics solve: a slender cantilever (length $L=10$, height $H=1$) clamped at the
root and loaded by a downward shear traction on the tip. The unknown is the **vector**
displacement $u=(u_x,u_y)$, and the equation is isotropic plane-stress elasticity,
$\int \sigma(u):\varepsilon(v) = \int t\cdot v$ with $\sigma(u)=\lambda\,\mathrm{tr}\,\varepsilon(u)\,I+2\mu\,\varepsilon(u)$.

![The cantilever drawn deformed (displacement multiplied by 5) and coloured by von Mises stress in plasma: highest at the top and bottom faces next to the clamped root, zero along the neutral axis; a thin grey outline marks the undeformed beam.](linear_elasticity_cantilever.png)

The beam is drawn deformed with the displacement multiplied by 5 (the real tip deflection is 0.40,
so the factor makes the bending visible). The colour is the **von Mises stress**, a derived quantity:
the exact gradient of the computed P2 displacement at the vertices of every triangle, averaged to the
vertices with the cell areas as weights. The colour scale ends at the 99.5th percentile of the
stress, so the singular clamped corners saturate.

## Vector field, traction, isotropic elasticity

`d.unknown.vector(2, order=2)` gives a P2 vector field (constant-strain TRI3 is too stiff in
bending). The strain and the double contraction are aliased once, so the weak form reads as the
equation $\lambda\,\mathrm{tr}\,\varepsilon(u)\,\mathrm{tr}\,\varepsilon(v)+2\mu\,\varepsilon(u){:}\varepsilon(v)$; the tip
load is a traction term, and the root is clamped with one all-component condition:

```python
u = d.unknown.vector(2, order=2)  # P2: constant-strain TRI3 is too stiff in bending
v = u.test()

eps = lambda w: jno.np.symgrad(w, [x, y])
ddot, tr = lambda a, b: jno.np.inner(a, b, n_contract=2), jno.np.trace

fem = jno.fem(
    [
        lam * tr(eps(u)) * tr(eps(v)) + 2 * mu * ddot(eps(u), eps(v)),  # sigma(u) : eps(v)
        u(xl, yl) - (0.0, 0.0),
        jno.np.inner(jnp.array([0.0, q]), v.bind(x=xr, y=yr)),  # traction (0, -q)
    ]
)
sol = np.asarray(fem.solve(linear=jno.solve.lu())).reshape(-1, 2)
```

The P2 stiffness matrix of a slender beam is too ill-conditioned for a Jacobi-preconditioned Krylov
solve, so the solve picks the sparse-direct `lu` slot, and the run switches on 64-bit floats (at
this mesh size float32 loses the answer: the tip deflection comes out at 0.17 instead of 0.40).
The interleaved solution is read with `.reshape(-1, 2)` (`[:, 0]` = $u_x$, `[:, 1]` = $u_y$),
aligned with `fem.points`.

## What to notice

- `d.unknown.vector(2)` makes `u` a vector; `u[i]` indexes components.
- A traction is `inner(t, v.bind(<edge>))`; an all-component clamp is `u(root) - (0, 0)`.
- The tip deflection matches Euler-Bernoulli $\delta=PL^3/3EI$ to about 1% (a slender-beam
  approximation; Timoshenko & Goodier, *Theory of Elasticity*).

## Result

The mesh has size $0.05$ (9274 triangles, 37 978 degrees of freedom, a solve of about a second). The
tip bends downward under the end shear. The computed tip deflection is $0.4024$ against the
Euler-Bernoulli prediction $0.4000$, a ratio of $1.006$: the P2 solve matches slender-beam theory
to about 1%.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/linear_elasticity_cantilever.py:code"
    ```
