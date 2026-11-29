# Inflating a rubber balloon through the pressure maximum

<span class="tutorial-tag">FEM</span> [:material-download: `inflating_balloon.py`](inflating_balloon.py){ .tutorial-download download="inflating_balloon.py" }

Blow up a thick rubber balloon and the pressure first rises, reaches a maximum, and then **falls** while the balloon
keeps growing: from there on a given pressure does not fix the size, and a solver that raises the pressure step by
step has nothing to follow. Controlling the **inner radius** instead turns the problem round: the radius is the
load, the pressure is what the wall pushes back with, and the whole curve, the maximum included, is computed by
marching the radius. The wall is a nearly incompressible Neo-Hookean hemisphere meshed as its meridian section
(axisymmetric, 2-D), solved with finite deformation, and the pressure that comes out is checked against the exact
solution for the incompressible sphere.

![Left, the meridian section of the wall of a rubber balloon as the inner radius grows from 1 to 1.7 times its start (an arch, the dashed arcs are the wall before inflating), coloured by the hoop stretch from 1 (white) to about 1.75 (dark purple); the wall thins as it stretches and the stretch is highest on the inner surface. Right, the computed pressure against the inner stretch as an orange line growing to a marker, over the exact curve dashed: it rises to a maximum at an inner stretch of about 1.5 and then falls slowly.](inflating_balloon.gif)

*The computed wall (100 frames spread over the 281 steps of the continuation) coloured by the hoop stretch $\lambda=|x+u|/|X|$, the
current over the original distance from the centre; this is the hoop stretch of the spherical solution, evaluated
at the mesh nodes from the computed displacement. Right, the pressure the solver reads as a reaction (in units of
the shear modulus $\mu$) against the inner stretch $a/A$, with the exact curve dashed. Lengths in units of the
initial inner radius $A$.*

## The exact answer

For an incompressible Neo-Hookean sphere with the energy density $\tfrac{\mu}{2}(I_1-3)$, inflated so that the
inner radius goes from $A$ to $a$, every point moves radially: the material at the reference radius $R$ ends at $r$
with $r^3-a^3=R^3-A^3$ (the volume of the wall does not change), the hoop stretch is $\lambda=r/R$ and the radial one
is $\lambda^{-2}$. Radial equilibrium, $\mathrm{d}\sigma_{rr}/\mathrm{d}r=2(\sigma_{\theta\theta}-\sigma_{rr})/r$ with
$\sigma_{\theta\theta}-\sigma_{rr}=\mu(\lambda^2-\lambda^{-4})$, integrated from the free outer surface $r=b$ to the
pressurised inner one gives

$$\frac{p}{\mu}=2\int_a^b\left(\lambda^2-\lambda^{-4}\right)\frac{\mathrm{d}r}{r},\qquad b^3=a^3+B^3-A^3 .$$

For a wall of outer radius $B=1.3A$ the integral has a maximum, $p/\mu=0.3227$ at $a/A=1.514$, and decreases
slowly afterwards. That is the curve the finite elements have to follow, through the maximum.

## The weak form of a body of revolution

The wall is a hemisphere. By symmetry it is enough to mesh its meridian section, a quarter of an annulus
($r,z\ge 0$), with sides named for the conditions: `inner` (the cavity), `outer`, `axis` and `equator`. The
mesh is $h=0.05A$:

```python
# the meridian quarter (r >= 0, z >= 0) of the wall; revolved about the axis it is a hemisphere
wall = (
    jno.Path(A, 0)
    .line_to(B, 0, name="equator")
    .arc_to(0, B, through=(B / 2**0.5, B / 2**0.5), name="outer")
    .line_to(0, A, name="axis")
    .arc_to(A, 0, through=(A / 2**0.5, A / 2**0.5), name="inner")
    .face(size=h)
)
d = wall.domain()
r, z, _ = d.variable("interior", split=True)
inner, axis, equator = (d.variable(name, split=True) for name in ("inner", "axis", "equator"))
```

The unknown is $u=(u_r,u_z)$ with P2 elements, and the deformation gradient of a body of revolution has five
non-zero components: the four of the plane, $F_{rr},F_{rz},F_{zr},F_{zz}$, and the hoop one,
$F_{\theta\theta}=1+u_r/r$. They are kept as five scalars, and the energy is Neo-Hookean in the isochoric
invariant: $\psi=\tfrac{\mu}{2}(J^{-2/3}\,\mathrm{tr}(F^TF)-3)$ with $J=\det F$. The first variation of
any function of $F$ along the test function is the sum of its derivatives with respect to each component times
the component of the variation, which is what `vary` writes:

```python
u = d.unknown.vector(2, order=2)  # (u_r, u_z)
v = u.test()
ub, vb = u.bind(x=r, y=z), v.bind(x=r, y=z)
# the components of F = I + grad u of a body of revolution: F_rr, F_rz, F_zr, F_zz and the hoop F_tt = 1 + u_r / r
F = (1 + ub[0].x, ub[0].y, ub[1].x, 1 + ub[1].y, 1 + ub[0] / r)
dF = (vb[0].x, vb[0].y, vb[1].x, vb[1].y, vb[0] / r)
J = (F[0] * F[3] - F[1] * F[2]) * F[4]
psi = mu / 2 * (J ** (-2 / 3) * sum(f * f for f in F) - 3)  # Neo-Hookean, isochoric part
vary = lambda W: sum(jno.np.diff(W, f) * df for f, df in zip(F, dF))  # first variation of W along v
p_vol = kappa * (jno.np.cellwise(J) - 1)  # the pressure of the nearly incompressible rubber: a mean over each cell
mech = (vary(psi) + p_vol * jno.np.cellwise(vary(J))) * 2 * np.pi * r  # the ring measure 2 pi r
```

The rubber is **nearly incompressible**, $\kappa/\mu=100$, and the volumetric term is evaluated as a mean over
each cell (`cellwise`), the usual cure for volumetric locking in a displacement element: the pressure
$\kappa(J-1)$ is one number per cell. The wall's volume then changes by $1\,\%$ or so over the run (check
below). A larger $\kappa/\mu$ did not converge at this mesh: with $\kappa/\mu=1000$ the Newton iteration stalled
at an inner stretch of 1.14, and with 200 and 300 near and just past the pressure maximum (at 1.52 and 1.60), while 100
follows the curve to the end.

## The inner wall is moved, the pressure is a reaction

The inner wall is displaced radially by $g$, $u=g\,e_r$ on `inner`, one condition per component (a vector
condition with coordinate-dependent components in one term is a known gap, git-bug e3af287), and $g$ is a runtime
parameter, so one compiled problem is solved for the whole list of values. `jno.solve.continuation` marches
it, each solve starting from the previous one, and keeps every state:

```python
# the inner wall is moved radially by g (a runtime parameter): the pressure is then a reaction, not a load
g = jno.np.parameter((1,), name="g")
rho = jno.np.sqrt(inner[0] ** 2 + inner[1] ** 2)
# u = g e_r on the inner wall, one condition per component (the single vector term with coordinate-dependent components is a known gap)
fem = jno.fem(
    [mech, u(*axis)[0] - 0.0, u(*equator)[1] - 0.0, u(*inner)[0] - g * inner[0] / rho, u(*inner)[1] - g * inner[1] / rho]
)
steps = np.linspace(0.0, 0.7, 281)  # the inner radius A + g runs from 1 to 1.7 A, past the pressure maximum
family = jno.solve.continuation(keep="all", g=steps)  # each solve starts from the previous one
sol = np.asarray(
    fem.solve(continuation=family, nonlinear=jno.solve.newton(line_search=True, direct=True), linear=jno.solve.lu())
)
```

The balloon passes the pressure maximum smoothly because the load here is the displacement. (The other way to cross a
limit point, arc-length continuation with the pressure as the load, needs a step-history state that a load written
as a formula of the pseudo-time does not have: git-bug 5ea5049.) The 281 steps are $0.0025A$ apart.

The pressure is not an input; it is the work conjugate of the inner radius. Moving the inner wall by $\delta a$ changes
the volume of the cavity by $2\pi a^2\delta a$, so $p=\big(\text{reaction at the inner nodes}\cdot e_r\big)/(2\pi a^2)$,
and the reaction is the residual of the weak form, which `fem.eval` returns row by row (stored node by node,
$u_r,u_z$):

```python
# the pressure is the reaction at the inner wall: p dV = (weak-form rows of the inner nodes) . du with dV = 2 pi a^2 da
P = np.asarray(fem.points)
rows = fem.region_dofs("inner", component=0) // 2  # the inner nodes (the solution is stored node by node: u_r, u_z)
e_r = P[rows] / np.hypot(*P[rows].T)[:, None]
a = A + steps  # the inner radius
pressure = np.array([(np.asarray(fem.eval(mech, s)).reshape(-1, 2)[rows] * e_r).sum() for s in sol]) / (
    2 * np.pi * a**2 * mu
)
```

!!! note "Why the deformation gradient is five scalars"
    One would like to stack the five components into a $3\times3$ tensor and write $\psi$ with `jno.np.det` and the
    trace. The hoop entry $1+u_r/r$ is not a derivative of a field, and stacking it into a tensor with the others
    is not accepted today (git-bug e3e1cf2), so the components stay scalars and `vary` forms the variation.

## The check: the exact sphere

The reference is the integral above, evaluated by quadrature, and the peak of the computed curve is read from a
parabola through the five points around its top. The volume of the wall is checked from the radius of the outer
surface and of the inner one: for an incompressible wall $b^3-a^3=B^3-A^3$.

```python
# reference (scipy): the exact incompressible Neo-Hookean sphere. With R^3 = r^3 - a^3 + A^3 and lambda = r / R,
# p / mu = 2 int_a^b (lambda^2 - lambda^-4) dr / r, with b^3 = a^3 + B^3 - A^3
def exact(a):
    b = (a**3 + B**3 - A**3) ** (1 / 3)
    lam = lambda s: s / (s**3 - a**3 + A**3) ** (1 / 3)
    return 2 * quad(lambda s: (lam(s) ** 2 - lam(s) ** -4) / s, a, b)[0]


a_fine = np.linspace(A, a[-1], 2001)
p_fine = np.array([exact(s) for s in a_fine])
k = pressure.argmax()
# the maximum of the computed curve, from a parabola through its top
c = np.polyfit(a[k - 2 : k + 3], pressure[k - 2 : k + 3], 2)
peak_fe, peak_exact = -c[1] / (2 * c[0]), a_fine[p_fine.argmax()]
error = np.abs(pressure - np.array([exact(s) for s in a])).max() / p_fine.max()

# the wall's volume, from the radius of the outer surface and of the inner one
U = sol.reshape(len(sol), -1, 2)
outer = np.where(np.abs(np.hypot(*P.T) - B) < 0.01)[0]
b_fe = np.hypot(*(P[outer] + U[:, outer]).transpose(2, 0, 1)).mean(1)
dV = (b_fe**3 - a**3) / (B**3 - A**3) - 1
```

```
1164 nodes, 539 triangles; 281 steps of the inner radius up to 1.7 A
peak p/mu: computed 0.3197 at a/A = 1.511; exact 0.3227 at 1.514
largest pressure error over the curve 1.05 % of the peak; wall volume change at most 1.26 %
```

The mesh has 1164 nodes (P2), 539 triangles and 2328 degrees of freedom. The computed pressure follows the exact
curve to $1.05\,\%$ of the peak over the whole march, the computed maximum is $0.3197\mu$ at an inner stretch of $1.511$
against $0.3227\mu$ at $1.514$ (0.9 % lower), and the wall volume changes
by at most $1.26\,\%$ (the nearly incompressible rubber). The asserts allow 2 % on the pressure, 0.02 on the position of
the maximum and 1.5 % on the volume, and the pressure curve goes past its maximum, which is the point of the
exercise: the computed curve **falls** after $a/A=1.51$ like the exact one.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/inflating_balloon.py:code"
    ```
