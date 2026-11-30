# A crane hook in 3-D, checked against curved-beam theory

<span class="tutorial-tag">FEM</span> [:material-download: `crane_hook_3d.py`](crane_hook_3d.py){ .tutorial-download download="crane_hook_3d.py" }

A crane hook is a round steel bar bent into a J: a straight shank clamped at its top, a half-circle bend, and a
short tip. The load hangs in the bend and bends it open further, so the inside of the bend, next to the shank,
carries the highest stress. Curved-beam theory predicts that stress, and the 3-D solve checks it.

![A crane hook seen from the front and a little above, a lit 3-D surface coloured by the von Mises stress in plasma, from dark blue (low) to yellow (high): the shank on the left is clamped at its top, the bend is loaded at its bottom, and the stress is highest on the inside of the bend just below the shank (orange to yellow), low in the tip on the right.](crane_hook_3d.png)

The hook drawn deformed (displacement magnified 60 times), coloured by the von Mises stress of the computed P2
displacement. Steel, $E=210$ GPa, $\nu=0.3$; units mm, N, MPa.

## The problem

Linear elasticity in 3-D, clamped at the top of the shank, with a downward pressure on a patch on the inside of the
bend:

$$\int_\Omega \sigma(u):\varepsilon(v)\,dx = \int_{\Gamma_\text{load}} t\cdot v\,ds,\qquad
\sigma(u)=\lambda\,\mathrm{tr}\,\varepsilon(u)\,I+2\mu\,\varepsilon(u).$$

For a curved bar of circular section (radius $a$, centre-line radius $R$) the neutral axis moves towards the centre
of curvature, to $r_n=\tfrac12\bigl(R+\sqrt{R^2-a^2}\bigr)$. The section $\varphi$ into the bend carries a normal
force $F\cos\varphi$ and a moment $FR\cos\varphi$, so its inner fibre has the Winkler–Bach stress

$$\sigma_i(\varphi)=\frac{F\cos\varphi}{A}\left(1+\frac{R\,(r_n-R+a)}{(R-r_n)(R-a)}\right),\qquad A=\pi a^2,$$

largest at $\varphi=0$, where the shank meets the bend.

## The jNO code

The hook is a disk swept along a path of a line, an arc and a line:

```python
axis = (
    jno.Path(0, 0, 0)
    .line_to(0, 0, -shank)
    .arc_to(2 * R, 0, -shank, through=(R, 0, -shank - R))
    .line_to(2 * R, 0, -shank + tip)
)
d = jno.shape.disk(0, 0, a, size=h).sweep(axis).domain()
```

The clamp and the load patch are picked from the boundary with predicates:

```python
cx, cy, cz, _ = d.variable("clamp", where=lambda x, y, z: z > -1e-6, split=True)  # the shank's top face
inner = lambda x, y, z: (np.hypot(x - R, z + shank) < R - 0.3 * a) & (np.abs(x - R) < 0.3 * R) & (z < -shank)
px, py, pz, _ = d.variable("patch", where=inner, split=True)  # the sling rests on the inside of the bend
```

The weak form is the 2-D one with three components. The load is not set but read back: the clamp reaction is the
residual of the stiffness term summed over the clamped $z$ unknowns:

```python
u = d.unknown.vector(3, order=2)
v = u.test()
eps = lambda w: jno.np.symgrad(w, [x, y, z])
ddot, tr = lambda a, b: jno.np.inner(a, b, n_contract=2), jno.np.trace
stiffness = lam * tr(eps(u)) * tr(eps(v)) + 2 * mu * ddot(eps(u), eps(v))  # sigma(u) : eps(v)

traction = jno.np.inner(jno.np.vector(0.0, 0.0, -pressure), v.bind(x=px, y=py, z=pz))  # a downward pressure on the patch
fem = jno.fem([stiffness, u(cx, cy, cz) - (0.0, 0.0, 0.0), traction])
sol = np.asarray(fem.solve(linear=jno.solve.lu()))
residual = np.asarray(fem.eval(stiffness, sol))
load = -float(residual[fem.region_dofs("clamp", component=2)].sum())  # the clamp reaction is the load F
```

## Result

73 714 P2 tetrahedra (332 304 unknowns), load $F=29\,116$ N. The inner-fibre stress at the critical section:

| | inner fibre at $\varphi=0$ |
|---|---|
| finite elements | 184.2 MPa |
| Winkler–Bach | 187.2 MPa |
| difference | −1.6 % |

The peak sits where the theory puts it. Further into the bend the finite elements lie above the theory, because the
von Mises stress also holds the shear $F\sin\varphi$ and the load patch itself, which a beam theory does not see.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/crane_hook_3d.py:code"
    ```
