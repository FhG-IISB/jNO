# An LES subgrid model inside a 3-D solve

<span class="tutorial-tag">FEM</span> [:material-download: `les_subgrid_3d.py`](les_subgrid_3d.py){ .tutorial-download download="les_subgrid_3d.py" }

A large-eddy simulation replaces the eddies too small for the mesh with an **eddy viscosity** $\nu_t$, added to the
molecular one. A good model switches itself off where there is nothing to model: in simple shear, the flow next
to a wall, the right eddy viscosity is zero. This tutorial puts three classic models into a 3-D Navier–Stokes
solve and checks which of them get that right.

![The eddy viscosity of three subgrid models on the plane y = 1/2 of the lid-driven cavity at Re = 100, in plasma from dark blue (zero) to yellow (0.12 of the molecular viscosity) on one common scale. Smagorinsky is largest in a band under the moving lid at the top; Vreman and WALE are smaller and sit in a patch where the flow turns.](les_subgrid_3d.png)

$\nu_t/\nu$ of the three models in the lid-driven cube on the plane $y=1/2$, on one common scale.

## The problem

Steady incompressible Navier–Stokes with the viscosity $\nu+\nu_t(\nabla\mathbf u)$, the filter width $\Delta$
the cell size, $S$ the strain rate and $\mathbf g=\nabla\mathbf u$:

| model | $\nu_t$ |
|---|---|
| Smagorinsky (1963) | $(C_s\Delta)^2\lvert S\rvert$ |
| Vreman, *Phys. Fluids* **16** (2004) 3670, eq. 5 | $c\sqrt{B_\beta/(\mathbf g\!:\!\mathbf g)}$ |
| WALE, Nicoud & Ducros, *Flow Turb. Combust.* **62** (1999) 183, eq. 13 | $(C_w\Delta)^2\,(S_d\!:\!S_d)^{3/2}\big/\big((S\!:\!S)^{5/2}+(S_d\!:\!S_d)^{5/4}\big)$ |

In simple shear, $\mathbf u=(z,0,0)$, the velocity gradient is nilpotent, so $B_\beta$ and $S_d\!:\!S_d$ vanish
identically and Vreman and WALE give $\nu_t=0$. Smagorinsky's $\lvert S\rvert$ does not vanish in any shear.

## The jNO code

The models are arithmetic on `grad(u)`, written through second invariants (traces) so that one spelling serves 2-D
and 3-D. The invariants are differences of nearly equal numbers, so they are clamped at zero before the root:

```python
def eddy_viscosity(name, g, delta, dim=3):
    """The three models, written through second invariants so one spelling serves 2-D and 3-D."""
    ss = jno.np.inner(jno.np.sym(g), jno.np.sym(g), n_contract=2)
    if name == "smagorinsky":
        return (CS * delta) ** 2 * jno.np.sqrt(2.0 * ss)
    if name == "vreman":
        gg = jno.np.inner(g, g, n_contract=2)
        tr_b = delta**2 * gg  # tr(beta),  beta = delta^2 g gT
        tr_b2 = delta**4 * jno.np.einsum("...ik,...jk,...jl,...il->...", g, g, g, g)  # tr(beta^2)
        return CV * jno.np.sqrt(clamp(0.5 * (tr_b**2 - tr_b2)) / (gg + EPS) + EPS)
    ...
```

The filter width is `d.cell_size`, and $\nu_t$ enters the momentum equation like any coefficient. It is lagged
with `jno.lag`, because the slope of a square root at $\mathbf u=0$ is infinite:

```python
nu_t = jno.lag(eddy_viscosity(model, grad(u), d.cell_size))
momentum = dot(adv(u, u), v) + (NU + nu_t) * ddot(grad(u), grad(v)) - p * div(v)
```

## Result

On a solved plane Couette flow, $6^3$ cube, $\mathrm{Re}=100$:

| model | $\max \nu_t/\nu$ |
|---|---|
| Vreman | $7.0\times10^{-15}$ (round-off) |
| WALE | $0$ |
| Smagorinsky | $8.03\times10^{-2}$ |

In the lid-driven cube, which has real 3-D strain, all three are active:

| model | $\max \nu_t/\nu$ | change in the velocity |
|---|---|---|
| Vreman | $1.61\times10^{-1}$ | $8.1\times10^{-3}$ |
| WALE | $2.58\times10^{-1}$ | $8.3\times10^{-3}$ |
| Smagorinsky | $5.19\times10^{-1}$ | $5.6\times10^{-2}$ |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/les_subgrid_3d.py:code"
    ```
