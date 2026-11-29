# Inflating a rubber balloon through the pressure maximum

<span class="tutorial-tag">FEM</span> [:material-download: `inflating_balloon.py`](inflating_balloon.py){ .tutorial-download download="inflating_balloon.py" }

Blow up a thick rubber balloon and the pressure first rises, reaches a maximum, and then falls while the balloon keeps
growing. Past the maximum a given pressure no longer fixes the size, so the solver controls the inner radius
instead: the radius is the load, and the pressure is what the wall pushes back with. The computed curve is checked
against the exact solution for the incompressible sphere.

![Left, the meridian section of the wall of a rubber balloon as the inner radius grows from 1 to 1.7 times its start (an arch, the dashed arcs are the wall before inflating), coloured by the hoop stretch from 1 (white) to about 1.75 (dark purple); the wall thins as it stretches and the stretch is highest on the inner surface. Right, the computed pressure against the inner stretch as an orange line growing to a marker, over the exact curve dashed: it rises to a maximum at an inner stretch of about 1.5 and then falls slowly.](inflating_balloon.gif)

Left: the meridian section of the wall, coloured by the hoop stretch. Right: the pressure read as a reaction, against
the exact curve (dashed).

## The problem

A nearly incompressible Neo-Hookean hemisphere of inner radius $A$ and outer radius $B=1.3A$, axisymmetric, with the
energy density

$$\psi=\tfrac{\mu}{2}\big(J^{-2/3}\,\mathrm{tr}(F^TF)-3\big)+\tfrac{\kappa}{2}(J-1)^2,\qquad \kappa/\mu=100 .$$

For the incompressible sphere every point moves radially with $r^3-a^3=R^3-A^3$, the hoop stretch is $\lambda=r/R$, and
radial equilibrium gives the exact pressure

$$\frac{p}{\mu}=2\int_a^b\left(\lambda^2-\lambda^{-4}\right)\frac{\mathrm{d}r}{r},\qquad b^3=a^3+B^3-A^3,$$

with a maximum $p/\mu=0.3227$ at $a/A=1.514$.

## The jNO code

**The meridian section** is a quarter annulus with named sides:

```python
wall = (
    jno.Path(A, 0)
    .line_to(B, 0, name="equator")
    .arc_to(0, B, through=(B / 2**0.5, B / 2**0.5), name="outer")
    .line_to(0, A, name="axis")
    .arc_to(A, 0, through=(A / 2**0.5, A / 2**0.5), name="inner")
    .face(size=h)
)
```

**The axisymmetric energy.** The deformation gradient of a body of revolution is a $3\times3$ tensor with four
in-plane entries and the hoop one, $F_{\theta\theta}=1+u_r/r$. `jno.np.diff` with respect to $F$ gives the first
Piola stress, and the volumetric pressure is a mean over each cell (`cellwise`) against locking:

```python
S = jno.np.stack


def grad3(w):  # the gradient of a body of revolution in (r, z, theta): the hoop entry is w_r / r
    zero = 0.0 * w[0].x
    return S([S([w[0].x, w[0].y, zero], -1), S([w[1].x, w[1].y, zero], -1), S([zero, zero, w[0] / r], -1)], -2)


F, dF = jno.np.identity(3) + grad3(ub), grad3(vb)
J = (F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]) * F[..., 2, 2]  # det F of the block form
psi = mu / 2 * (J ** (-2 / 3) * jno.np.sum(F * F, axis=(-2, -1)) - 3)  # Neo-Hookean, isochoric part
vary = lambda W: jno.np.sum(jno.np.diff(W, F) * dF, axis=(-2, -1))  # first variation of W along v
p_vol = kappa * (jno.np.cellwise(J) - 1)  # the pressure of the nearly incompressible rubber: a mean over each cell
mech = (vary(psi) + p_vol * jno.np.cellwise(vary(J))) * 2 * np.pi * r  # the ring measure 2 pi r
```

**The inner wall is moved** radially by a runtime parameter $g$, and `jno.solve.continuation` marches it, each solve
starting from the previous one:

```python
g = jno.np.parameter((1,), name="g")
...
steps = np.linspace(0.0, 0.7, 281)  # the inner radius A + g runs from 1 to 1.7 A, past the pressure maximum
family = jno.solve.continuation(keep="all", g=steps)  # each solve starts from the previous one
sol = np.asarray(
    fem.solve(continuation=family, nonlinear=jno.solve.newton(line_search=True, direct=True), linear=jno.solve.lu())
)
```

**The pressure is a reaction**: moving the inner wall by $\delta a$ changes the cavity volume by $2\pi a^2\delta a$, so
$p$ is the weak-form residual at the inner nodes along $e_r$, divided by $2\pi a^2$:

```python
pressure = np.array([(np.asarray(fem.eval(mech, s)).reshape(-1, 2)[rows] * e_r).sum() for s in sol]) / (
    2 * np.pi * a**2 * mu
)
```

## Result

2328 unknowns (P2), 281 steps up to $a=1.7A$:

| check | computed | exact |
|---|---|---|
| pressure maximum $p/\mu$ | 0.3197 at $a/A=1.511$ | 0.3227 at 1.514 |
| largest pressure error over the curve | 1.05 % of the peak | |
| change in the wall volume | at most 1.26 % | 0 (incompressible) |

The computed curve falls after the maximum, like the exact one.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/inflating_balloon.py:code"
    ```
