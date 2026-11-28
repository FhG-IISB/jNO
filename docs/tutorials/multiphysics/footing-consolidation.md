# A strip footing settles as the soil drains: Biot consolidation

<span class="tutorial-tag">FEM</span> [:material-download: `footing_consolidation.py`](footing_consolidation.py){ .tutorial-download download="footing_consolidation.py" }

Press a strip footing onto saturated clay. The soil skeleton is squeezed, but the water in its pores cannot
leave at once: for a moment it carries the whole load, and the **pore pressure** jumps under the footing. Then the
water drains to the ground surface, the load passes to the skeleton, and the ground settles further. This is
Biot's consolidation, two fields that feed each other, the **displacement** $\mathbf u$ of the skeleton and the
**pore pressure** $p$ of the water,

$$\nabla\!\cdot\!\big(\boldsymbol\sigma'(\mathbf u)-p\,\mathbf I\big)=\mathbf 0,\qquad
\partial_t(\nabla\!\cdot\mathbf u)-\nabla\!\cdot(\kappa\nabla p)=0,\qquad
\boldsymbol\sigma'=\lambda\,\mathrm{tr}\,\boldsymbol\varepsilon\,\mathbf I+2\mu\,\boldsymbol\varepsilon,$$

in plane strain, with incompressible grains and water (so the soil can only change volume by letting water out) and
$\kappa=k/\gamma_w$ the mobility of Darcy's law. The footing presses with $q=150$ kPa from $t=0$, held. The ground
surface is drained ($p=0$) everywhere, also under the footing; the base is rigid and sealed, and the axis and the far
edge are rollers. Lengths are in metres, pressures in kPa and time in days: a 3 MPa soil ($\nu=0.3$) in a layer 8 m
deep under a footing 4 m wide, with the mobility $\kappa=2.5\times10^{-4}$ m$^2$/(kPa day).

![Pore pressure under a strip footing over 76 days: the computed pore pressure in kPa (green, 0 to 83) on the ground, mirrored about the footing's axis, which is drawn at ten times its true displacement. The pressure bulb under the footing, 55 % of the load at the first step, spreads and drains toward the surface while the footing's line sinks; the curve underneath is the settlement of the footing's axis against time.](footing_consolidation.gif)

*The computed pore pressure on the ground displaced by ten times the computed displacement, mirrored about the
axis (the dashed line is the ground surface before loading, the heavy line the loaded surface). The time axis is
logarithmic: the frames are spaced evenly in $\log t$ from the first step to the end, and the curve is the footing's
settlement on the axis.*

## One mesh, two unknowns

The displacement is P2 and the pressure P1 (Taylor-Hood): with incompressible constituents the undrained soil is
incompressible at the first instant, and an equal-order pair would oscillate there. The same function builds the
footing's ground and the reference column of the check below, from a shape, the width of the model and the half-width
`a` of the loaded part of the top:

```python
def consolidate(shape, width, a):
    """u (P2) and p (P1) of saturated soil under the pressure Q on the part x < a of its top, drained there."""
    d = shape.domain(time=(0.0, T_END, N_STEPS + 1))
    x, y, t = d.variable("interior", split=True)
    ci, base, top = (d.variable(s, split=True) for s in ("initial", "bottom", "top"))
    sides = d.variable("sides", where=lambda x, y: (x < 1e-9) | (x > width - 1e-9), split=True)
    load = d.variable("load", where=lambda x, y: (y > DEPTH - 1e-9) & (x < a + 1e-9), split=True)
    u, p = d.unknown.vector(2, order=2), d.unknown.scalar(name="p")  # Taylor-Hood: P2 displacement, P1 pressure
    v, q = u.test(), p.test()
```

## The coupling is the term list

Three terms and the conditions. The skeleton's equilibrium has the pore pressure in it as $-p\,\nabla\!\cdot\mathbf v$ (the
pressure acts on the skeleton as a stress), the footing is a surface term on the loaded part of the top, and the
water balance has the *rate of volume change* of the skeleton, $\nabla\!\cdot\mathbf u_t$, where a diffusion
equation would have the rate of the unknown itself. The time derivative of $\mathbf u$ is written
once with the bound symbol and the divergence taken of it:

```python
    grad, eps, tr = (lambda w: jno.np.jacobian(w, [x, y])), (lambda w: jno.np.symgrad(w, [x, y])), jno.np.trace
    dot, ddot = jno.np.inner, lambda a, b: jno.np.inner(a, b, n_contract=2)
    sigma = lambda w: 2 * mu * eps(w) + lam * tr(eps(w)) * jno.np.identity(2)  # the soil skeleton's stress
    div_ut = tr(jno.np.jacobian(u.bind(x=x, y=y, t=t).t, [x, y]))  # the rate of volume change
    fem = jno.fem(
        [
            ddot(sigma(u), eps(v)) - p * tr(eps(v)),  # div(sigma - p I) = 0
            Q * v.bind(x=load[0], y=load[1])[1],  # the pressure Q on the footing, pushing down
            div_ut * q + KAPPA * dot(grad(p), grad(q)),  # d/dt div u = div(kappa grad p): Darcy, incompressible grains
            u(*sides)[0] - 0.0,  # the axis and the far edge: rollers
            u(*base) - (0.0, 0.0),  # rigid, impermeable base
            p(*top) - 0.0,  # drained at the ground surface, everywhere else sealed
            u(*ci) - (0.0, 0.0),
            p(*ci) - 0.0,
        ]
    )
    traj = np.asarray(fem.solve(linear=jno.solve.lu()).eval())
    return d, fem, traj, fem.block_index(u), fem.block_index(p)
```

There is no inertia, so the displacement follows the pressure, and backward Euler marches the pair: at the first
step the pressure has almost no time to drain.

## The check: Terzaghi's column

Terzaghi's one-dimensional consolidation is the exact solution of the same equations for a column under a uniform
load, drained on top and sealed at the base. With $c_v=\kappa(\lambda+2\mu)$, $T_v=c_vt/H^2$ and
$M_m=(2m+1)\pi/2$, the settled fraction and the pore pressure at the base are

$$U(T_v)=1-\sum_m\frac{2}{M_m^2}e^{-M_m^2T_v},\qquad
p_\text{base}=q\sum_m\frac{2}{M_m}(-1)^m e^{-M_m^2T_v}.$$

The script runs the same `consolidate` on a column 0.5 m wide (loaded all along its top, rollers on both sides),
$H=8$ m, and compares the settlement, as a fraction of the final $qH/(\lambda+2\mu)$, and the base pressure at five
times; at the first step the whole load must be carried by the water, $p=q$ (the undrained jump).

```python
h = lambda x, y, z: min(0.4, 0.04 + 0.08 * np.hypot(x - FOOT, y - DEPTH))  # fine at the footing's edge
d, fem, traj, iu, ip = consolidate(jno.shape.rect(0, 0, WIDTH, DEPTH).sized(h), WIDTH, FOOT)
_, femc, trajc, icu, icp = consolidate(jno.shape.rect(0, 0, 0.5, DEPTH, size=0.1), 0.5, 0.5)  # the reference column
```

The series, the five times and the assertions:

```python
# Terzaghi (1923): a column under uniform load, drained on top; U is the settled fraction, p_base the pressure at the sealed foot
Tv = cv * ts / DEPTH**2
M = (2 * np.arange(200)[:, None] + 1) * np.pi / 2
U_exact = 1 - (2 / M**2 * np.exp(-(M**2) * Tv)).sum(0)
p_exact = Q * (2 / M * (-1.0) ** np.arange(200)[:, None] * np.exp(-(M**2) * Tv)).sum(0)
settle_col = -cu[:, np.asarray(femc.field_points[icu])[:, 1] > DEPTH - 1e-9, 1].mean(1) / (Q * DEPTH / (lam + 2 * mu))
p_base = cp[:, cpts[:, 1] < 1e-9].mean(1)
k = [int(np.searchsorted(Tv, T)) for T in (0.05, 0.1, 0.2, 0.4, 0.8)]
centre = -uf[:, (xu[:, 0] < 1e-9) & (xu[:, 1] > DEPTH - 1e-9), 1][:, 0]  # the footing's settlement on the axis
err_U, err_p = abs(settle_col[k] - U_exact[k]).max(), abs(p_base[k] - p_exact[k]).max() / Q
print(
    f"{fem.dofs} DOFs under the footing, {femc.dofs} in the column; cv = {cv:.3f} m^2/day, {T_END:.0f} days in {N_STEPS} steps"
)
print(
    f"column against Terzaghi: settled fraction within {err_U:.4f}, base pressure within {err_p:.4f} Q; first step p/Q = {p_base[1] / Q:.4f}"
)
print(
    f"footing: first-step peak p = {pf[1].max() / Q:.3f} Q, settlement {centre[1]:.4f} m at once, {centre[-1]:.4f} m at {T_END:.0f} days"
)
assert err_U < 0.01 and err_p < 0.01 and p_base[1] > 0.99 * Q  # Terzaghi (1923), and the undrained jump p = Q
```

## What it produces

14,796 DOFs under the footing (3,199 triangles, 1,680 vertices, P2 displacement and P1 pressure) and 4,775 in the column, 240 steps of 0.32 day to 76 days, **about 80 s** on a CPU for the pair, 1.8 GB.

| $T_v=c_vt/H^2$ | 0.05 | 0.1 | 0.2 | 0.4 | 0.8 |
|---|---|---|---|---|---|
| settled fraction, computed | 0.2492 | 0.3546 | 0.5023 | 0.6961 | 0.8860 |
| settled fraction, Terzaghi | 0.2523 | 0.3568 | 0.5041 | 0.6979 | 0.8874 |
| base pressure $/q$, computed | 0.9941 | 0.9459 | 0.7734 | 0.4773 | 0.1790 |
| base pressure $/q$, Terzaghi | 0.9969 | 0.9493 | 0.7723 | 0.4745 | 0.1769 |

The column agrees with the series to **0.003** in the settled fraction and **0.003 $q$** in the base pressure; the script
asserts 0.01. The residual is the backward-Euler time step (0.32 day, 0.5 % of the layer's consolidation time
$H^2/c_v=63$ days), and at the first step the base carries the whole load, $p/q=1.0000$.

The footing is the same physics in two dimensions. At the first step, before any water has left, the peak pore
pressure is **0.553 $q$** (83 kPa, on the axis 1.2 m below the surface) and the axis has already settled **0.131 m**,
61 % of the final **0.215 m** at 76 days: the undrained soil shears sideways with no volume change, so the ground
under the footing sinks while the ground beside it heaves (up to 2.3 cm). The rest comes as the water drains. The
pressure bulb melts from the surface down, its peak falls to 45 kPa after 3.8 days (the time $a^2/c_v$ the water
needs to cross the footing's half-width), to 11 kPa after 29 days and to 1.4 kPa at 76 days, and the last of it sits
at the sealed base, the farthest point from the drained surface. Nothing prescribes the pressure
except $p=0$ at the surface: the jump and the decay are the coupling.

## What this model is not

- **Small strain, linear soil.** Linear elasticity and Darcy's law with a constant mobility: a real clay stiffens
  and its permeability falls as it consolidates, and the settlement here, a few percent of the layer, is at the edge of what small strain describes.
- **Incompressible constituents.** There is no storage term $p/M$; with a compressible fluid the first step would
  not be perfectly undrained ($p<q$ in the column) and Biot's coefficient would enter.
- **A flexible, permeable footing.** The footing is a pressure, not a rigid body, so its contact line bends (the
  heavy line is at ten times the displacement); a rigid footing carries a singular edge pressure and, with a
  drained underside, a different pressure under it.
- **Plane strain.** A strip footing, long compared to its width.

**References.** K. Terzaghi, *Erdbaumechanik auf bodenphysikalischer Grundlage* (Deuticke, 1925);
M. A. Biot, "General theory of three-dimensional consolidation", *J. Appl. Phys.* **12** (1941) 155-164.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/footing_consolidation.py:code"
    ```
