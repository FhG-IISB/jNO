# A rocket nozzle wall: finite volumes coupled to finite elements

<span class="tutorial-tag">FVM</span> <span class="tutorial-tag">FEM</span> [:material-download: `rocket_nozzle_wall.py`](rocket_nozzle_wall.py){ .tutorial-download download="rocket_nozzle_wall.py" }

The gas of a converging-diverging nozzle (`jno.fvm`, the axisymmetric Euler equations) heats and presses the
shell around it (`jno.fem`, transient conduction and thermo-elasticity with the hoop strain). Each problem has its
own mesh; they meet on the liner through two interface conditions written as for one problem.

![Axisymmetric nozzle at t = 4: the gas half (computed Mach number, from 0 in the chamber to about 4 at the exit) below, and the liner around it (computed temperature, 1.1 at the outer edge to 1.4 at the throat) above, each on its own mesh with its own colour map (viridis for the gas, magma for the wall) and bar; the white line is the liner, where the two meshes meet.](rocket_nozzle_wall.png)

*Computed fields at the end of the run: Mach number in the gas (finite-volume cells) and temperature in the wall (finite elements), the wall drawn with the displacement of its mesh left out. The liner is hottest at the throat, where the gas is fastest and the heat-transfer coefficient largest.*

## Result

In eight coupling windows the nozzle starts (exit Mach 2.6) and the liner warms from 1.0 to 1.37 (nondimensional);
the wall's radial displacement reaches $5.5\times10^{-2}$. Both conditions are loads on the wall, so every window
takes a single sweep. It runs in about 4 minutes on a CPU (the first window compiles).

## The script

```python
--8<-- "tutorials/multiphysics/rocket_nozzle_wall.py:code"
```

## What to notice

- `jno.core([gas, wall, ...conditions])` with `coupling=jno.solve.coupling(...)`: the conditions mix the two
  problems' unknowns, each bound to its own boundary (`q` on the gas's liner, `T` and `U` on the wall's bore).
- The heat condition `K_W * Ts.d(ns) - h_gas * (T_aw - Ts)` differentiates only the wall, so it is a load on the
  wall, a Robin condition whose coefficient and recovery temperature are read from the gas. The same holds for the
  traction `traction + pl * ns`.
- `measure="axisymmetric"`: the interface weights and the loads the coupling writes on the wall carry $2\pi r$, as
  the wall's own forms do.
- The gas marches each window with its own explicit steps (`erk` with `cfl=`), and the wall with backward Euler.
- `domain.tag(name, f(x, n, name))` names the liner from the polygon's edges (the `edges(...)` helper).
- The wall's fields are `fem_symbols()`, not `d.unknown`: coupling conditions do not read `d.unknown` fields of a problem yet (filed as a gap).

See [Coupling problems on their own meshes](../../methods/coupling.md).
