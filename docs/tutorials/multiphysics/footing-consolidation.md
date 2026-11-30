# A strip footing settles as the soil drains: Biot consolidation

<span class="tutorial-tag">FEM</span> [:material-download: `footing_consolidation.py`](footing_consolidation.py){ .tutorial-download download="footing_consolidation.py" }

Press a strip footing onto saturated clay. For a moment the water in the pores carries the whole load and the pore
pressure jumps under the footing; then the water drains to the surface, the load passes to the soil skeleton, and the
ground settles further.

![Pore pressure under a strip footing over 76 days: the computed pore pressure in kPa (green, 0 to 83) on the ground, mirrored about the footing's axis, which is drawn at ten times its true displacement. The pressure bulb under the footing, 55 % of the load at the first step, spreads and drains toward the surface while the footing's line sinks; the curve underneath is the settlement of the footing's axis against time.](footing_consolidation.gif)

The pore pressure on the ground (displacement ×10), on a logarithmic time axis; the curve is the footing's
settlement.

## The problem

Biot's consolidation in plane strain, with incompressible grains and water and $\kappa$ the Darcy mobility:

$$\nabla\!\cdot\!\big(\boldsymbol\sigma'(\mathbf u)-p\,\mathbf I\big)=\mathbf 0,\qquad
\partial_t(\nabla\!\cdot\mathbf u)-\nabla\!\cdot(\kappa\nabla p)=0,\qquad
\boldsymbol\sigma'=\lambda\,\mathrm{tr}\,\boldsymbol\varepsilon\,\mathbf I+2\mu\,\boldsymbol\varepsilon .$$

A 4 m footing presses with $q=150$ kPa on a layer 8 m deep; the surface is drained, the base rigid and sealed.
Terzaghi's column (uniform load, drained on top) is the exact solution in 1-D: with $c_v=\kappa(\lambda+2\mu)$,
$T_v=c_vt/H^2$ and $M_m=(2m+1)\pi/2$,

$$U(T_v)=1-\sum_m\frac{2}{M_m^2}e^{-M_m^2T_v},\qquad
p_\text{base}=q\sum_m\frac{2}{M_m}(-1)^m e^{-M_m^2T_v} .$$

## The jNO code

Displacement (P2) and pore pressure (P1) are two unknowns of one `jno.fem`. The pressure acts on the skeleton as a
stress, and the water balance has the rate of volume change $\nabla\cdot\mathbf u_t$, written as the divergence of the
bound time derivative:

```python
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
```

The same function builds the footing's ground and Terzaghi's column:

```python
d, fem, traj, iu, ip = consolidate(jno.shape.rect(0, 0, WIDTH, DEPTH).sized(h), WIDTH, FOOT)
_, femc, trajc, icu, icp = consolidate(jno.shape.rect(0, 0, 0.5, DEPTH, size=0.1), 0.5, 0.5)  # the reference column
```

## Result

**The column** against Terzaghi:

| $T_v$ | 0.05 | 0.1 | 0.2 | 0.4 | 0.8 |
|---|---|---|---|---|---|
| settled fraction, computed | 0.2492 | 0.3546 | 0.5023 | 0.6961 | 0.8860 |
| settled fraction, Terzaghi | 0.2523 | 0.3568 | 0.5041 | 0.6979 | 0.8874 |
| base pressure $/q$, computed | 0.9941 | 0.9459 | 0.7734 | 0.4773 | 0.1790 |
| base pressure $/q$, Terzaghi | 0.9969 | 0.9493 | 0.7723 | 0.4745 | 0.1769 |

At the first step the water carries the whole load, $p/q=1.0000$.

**The footing** (14,796 unknowns, 240 steps to 76 days): at the first step the peak pore pressure is $0.553\,q$ and the
axis has already settled 0.131 m, 61 % of the final 0.215 m, because the undrained soil shears sideways while the
ground beside the footing heaves. The rest comes as the water drains.

**References.** K. Terzaghi, *Erdbaumechanik auf bodenphysikalischer Grundlage* (Deuticke, 1925); M. A. Biot,
*J. Appl. Phys.* **12** (1941) 155–164.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/footing_consolidation.py:code"
    ```
