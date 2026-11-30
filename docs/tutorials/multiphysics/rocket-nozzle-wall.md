# A rocket nozzle wall: finite volumes coupled to finite elements

<span class="tutorial-tag">FVM</span> <span class="tutorial-tag">FEM</span> [:material-download: `rocket_nozzle_wall.py`](rocket_nozzle_wall.py){ .tutorial-download download="rocket_nozzle_wall.py" }

The hot gas of a rocket nozzle accelerates through the throat to supersonic speed, and on its way it heats and
presses the shell around it. The gas is a finite-volume problem, the shell a finite-element one, each on its own
mesh; they meet on the liner through two interface conditions.

![Axisymmetric nozzle at t = 4: the gas half (computed Mach number, from 0 in the chamber to about 4 at the exit) below, and the liner around it (computed temperature, 1.1 at the outer edge to 1.4 at the throat) above, each on its own mesh with its own colour map (viridis for the gas, magma for the wall) and bar; the white line is the liner, where the two meshes meet.](rocket_nozzle_wall.png)

Below: the Mach number of the gas. Above: the temperature of the wall. The liner is hottest at the throat, where the
gas is fastest.

## The problem

**The gas**: the axisymmetric Euler equations in $(x,r)$, with the hoop pressure as a source,

$$r\,\mathbf q_t + (r\mathbf F_x)_x + (r\mathbf F_r)_r = (0,0,p,0),\qquad \mathbf q=(\rho,\rho u_x,\rho u_r,E).$$

**The wall**: axisymmetric conduction and thermo-elasticity, with the hoop strain $u_r/r$, cooled on the outside.

**On the liner**: a Robin heat condition with a heat-transfer coefficient that scales with the mass flux and the
adiabatic-wall temperature, and the gas pressure as a traction:

$$k_w\,\partial_nT = h(\rho|\mathbf u|)\,(T_{aw}-T),\qquad T_{aw}=\frac{p}{\rho}+r_f\,\frac{|\mathbf u|^2}{2c_p},\qquad \boldsymbol\sigma\mathbf n + p\,\mathbf n = 0 .$$

## The jNO code

The gas in its meridian plane, with the ring weight $r$ on every term:

```python
gas = jno.fvm(
    [
        r * q.bind(x=x, y=r, t=t).t + (r * Fx).d(x, scheme=fv) + (r * Fr).d(r, scheme=fv) - hoop,
        q(*inflow) - chamber(inflow[0]),
        slip("e0"),
        slip("liner"),
        q(*ci) - chamber(ci[0]),  # the exit, e1, takes no condition: supersonic outflow
    ]
)
```

The wall's strain has four components, the hoop strain among them:

```python
def strains(w, rr):  # (e_xx, e_rr, e_qq, e_xr): the hoop strain u_r / r has no 2-D part
    return w.x[0], w.y[1], w[1] / rr, 0.5 * (w.y[0] + w.x[1])
```

Both conditions differentiate only the wall, so both are loads on it, read from the gas. `measure="axisymmetric"`
weights the interface with $2\pi r$, and each problem marches with its own scheme:

```python
core = jno.core(
    [
        gas,
        wall,
        K_W * Ts.d(ns) - h_gas * (T_aw - Ts),  # the heat the gas puts into the wall
        traction + pl * ns,  # the pressure it puts on it
    ]
)
spec = jno.solve.coupling(measure="axisymmetric", time={gas: jno.solve.erk("ssprk3", cfl=0.5), wall: None})
traj_gas, traj_wall = core.solve(coupling=spec)
```

## Result

In eight coupling windows the nozzle starts and chokes:

| quantity | value |
|---|---|
| exit Mach number | 2.6 |
| liner temperature | 1.0 → 1.37 |
| largest radial displacement of the wall | $5.5\times10^{-2}$ |

See [Coupling problems on their own meshes](../../methods/coupling.md).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/rocket_nozzle_wall.py:code"
    ```
