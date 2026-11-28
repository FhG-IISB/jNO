# Hot gas in a thick-walled vessel

<span class="tutorial-tag">FVM</span> <span class="tutorial-tag">FEM</span> [:material-download: `hot_gas_vessel.py`](hot_gas_vessel.py){ .tutorial-download download="hot_gas_vessel.py" }

A hot gas at rest in a long cylinder (`jno.fvm`: the Euler equations with heat conduction) cools into the thick
wall around it (`jno.fem`: transient conduction and plane-strain thermo-elasticity). The two meet on the bore
through the three kinds of interface condition, each written as for one problem: the temperatures agree, the heat
that leaves the gas enters the wall, and the gas pressure loads the wall.

![A quarter of the vessel's cross-section: the computed gas temperature (inner disc, flat cells of the finite-volume mesh) cooling from its hot core while the surrounding wall (finite elements, smooth shading) warms from the bore outward; the gas on magma from 1 to 3, the wall on viridis from 1 to 1.2, each with its own bar. Frames run over the whole time interval, 60 coupling windows.](hot_gas_vessel.gif)

*Computed temperature of the gas (magma) and of the wall (viridis), one frame per coupling window. The wall gets its own, narrower scale: it warms by less than a fifth of what the gas loses, which on one shared scale would not show. The white arc is the bore, where the two problems meet.*

## Result

Over sixty coupling windows, on a mesh of size 0.02 for both problems, the gas gives 0.0907 of heat to the wall;
its pressure falls from 3.000 to 2.815, the wall warms to 1.172 at the bore (nondimensional) and the bore moves out
by $2.76\times10^{-2}$. The heat the wall
takes in is the heat the gas gave out, to the printed precision (drift 0.00 %). The temperature and flux conditions
are a Dirichlet-Neumann pair, iterated six to seven times per window; the pressure is a load. It runs in under five
minutes on a CPU. With ten windows the same run gives 0.0938, 2.809, 1.178 and $2.77\times10^{-2}$: the figures need
the smaller windows to look smooth, the numbers do not.

## The script

```python
--8<-- "tutorials/multiphysics/hot_gas_vessel.py:code"
```

## What to notice

- **A gas that takes a wall temperature.** An inviscid gas has no heat conduction, so a temperature on its wall
  would over-determine it. With conduction in its energy equation it is a diffusion problem for the temperature,
  and the temperature can be prescribed. `jno.fvm` takes one condition per unknown and face, and a condition must
  name one unknown: the temperature is therefore a fifth unknown `T` with the algebraic row `T - p/rho`, beside
  the vector `q` that takes the slip condition.
- **The conduction in divergence form.** In a vector equation the conduction goes into the energy row as the
  divergence of a stacked flux, `stack([0, 0, 0, -k T.x]).d(x, scheme="finite_difference") + ...`. It is then a
  face flux and the gas conserves its energy exactly.
- **Who takes what.** The coupling probes both sides: the gas, the softer one, takes the temperature, and the wall
  takes the heat flux and the pressure (a load, since it differentiates only the wall).
- **One step per window.** Both problems take one backward Euler step per window (`time={gas: None, wall: None}`),
  about five times the gas's acoustic step limit at ten windows. The heat flux the wall receives is the gas's
  value over the window, so the heat the wall takes in is the heat the gas gave out. The explicit-implicit stepper
  for the gas (`time={gas: jno.solve.imex("ars222", cfl=0.5), ...}`, twenty substeps per window) is the other
  spelling; it currently fails in the coupling driver, which is filed as a bug, so this script does not use it.
- **The wall's fields are `fem_symbols()`,** not `d.unknown`: coupling conditions do not read `d.unknown` fields of
  a problem yet (filed as a gap).

See [Coupling problems on their own meshes](../../methods/coupling.md).
