# Hot gas in a thick-walled vessel

<span class="tutorial-tag">FVM</span> <span class="tutorial-tag">FEM</span> [:material-download: `hot_gas_vessel.py`](hot_gas_vessel.py){ .tutorial-download download="hot_gas_vessel.py" }

A hot gas at rest in a long cylinder cools into the thick steel wall around it. The gas is a finite-volume problem,
the wall a finite-element one, each on its own mesh. They meet on the bore through three interface conditions,
each written as for one problem: the temperatures agree, the heat that leaves the gas enters the wall, and the gas
pressure loads the wall.

![A quarter of the vessel's cross-section: the computed gas temperature (inner disc, flat cells of the finite-volume mesh) cooling from its hot core while the surrounding wall (finite elements, smooth shading) warms from the bore outward; the gas on magma from 1 to 3, the wall on viridis from 1 to 1.2, each with its own bar. Frames run over the whole time interval, 60 coupling windows.](hot_gas_vessel.gif)

The temperature of the gas (magma) and of the wall (viridis, a narrower scale), one frame per coupling window. The
white arc is the bore.

## The problem

**The gas**: the Euler equations with heat conduction, $\mathbf q=(\rho,\rho u,\rho v,E)$,

$$\mathbf q_t + \nabla\cdot\mathbf F(\mathbf q) - \nabla\cdot(0,0,0,k_g\nabla T) = 0,\qquad T=p/\rho .$$

**The wall**: transient conduction and plane-strain thermo-elasticity,

$$\rho c\,T_t = k_w\Delta T,\qquad \nabla\cdot\boldsymbol\sigma=0,\qquad \boldsymbol\sigma = 2\mu\boldsymbol\varepsilon+\lambda\,\mathrm{tr}\,\boldsymbol\varepsilon\,I-(3\lambda+2\mu)\,\alpha\,(T-T_0)\,I .$$

**On the bore**:

$$T_\text{gas}=T_\text{wall},\qquad k_g\,\partial_nT_\text{gas}+k_w\,\partial_nT_\text{wall}=0,\qquad \boldsymbol\sigma\mathbf n + p\,\mathbf n = 0 .$$

## The jNO code

The gas carries its temperature as a fifth, algebraic unknown, so that a condition can name it; the conduction is a
stacked face flux, so the gas conserves its energy exactly:

```python
q, T = (
    dg.unknown.vector(4),
    dg.unknown.scalar(name="T"),
)  # (rho, m_x, m_y, E), and the temperature as a fifth, algebraic unknown
...
gas = jno.fvm(
    [
        qi.t + Fx.d(x, scheme=fv) + Fy.d(y, scheme=fv) + Qx.d(x, scheme=fd) + Qy.d(y, scheme=fd),
        Ti - p / rho,  # T = p/rho: no time derivative, solved in every cell with the march
        slip("left"),
        slip("bottom"),
        slip("arc"),
        q(*ci) - rest,
        T(*ci) - T0,
    ]
)
```

The two problems and the three conditions are one `jno.core`; each condition binds each side to its own boundary:

```python
core = jno.core(
    [
        gas,
        wall,
        Tg - Ts,  # the temperatures agree
        K_G * Tg.d(ng) + K_W * Ts.d(ns),  # what leaves the gas enters the wall
        traction + pg * ns,  # the gas pressure loads the wall
    ]
)
traj_gas, traj_wall = core.solve(coupling=jno.solve.coupling(time={gas: None, wall: None}))
```

The coupling decides who takes what: the gas takes the temperature, and the wall takes the heat flux and the pressure.
The temperature and flux conditions are a Dirichlet–Neumann pair, iterated within each window.

## Result

Sixty coupling windows, mesh size 0.02 for both problems:

| quantity | value |
|---|---|
| heat into the wall | 0.0907 |
| energy drift of gas plus wall | 0.00 % of it |
| gas pressure | 3.000 → 2.815 |
| wall temperature at the bore | up to 1.172 |
| radial displacement of the bore | $2.76\times10^{-2}$ |

See [Coupling problems on their own meshes](../../methods/coupling.md).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/hot_gas_vessel.py:code"
    ```
