# A heated shaft on a bolted flange: heat, then thermal stress, in a CAD part

<span class="tutorial-tag">FEM</span> [:material-download: `shaft_flange_thermal_stress.py`](shaft_flange_thermal_stress.py){ .tutorial-download download="shaft_flange_thermal_stress.py" } [:material-download: `nist_ctc_05_asme1_rd.stp`](nist_ctc_05_asme1_rd.stp){ .tutorial-download download="nist_ctc_05_asme1_rd.stp" }

A bearing heats the journal of a steel shaft that stands on a bolted flange. The heat spreads through the shaft, hub
and flange; every warm region wants to expand, the cold rest and the bolts hold it back, and that is stress. The
geometry is a STEP file from the National Institute of Standards and Technology, read by gmsh and solved in 3-D.

![The CAD part twice at the instant of the largest stress, 88 minutes into the warm-up: the temperature rise (left, inferno colours, 0 to 140 K) and the von Mises stress (right, 0 to 20 MPa). The shaft is hot, the flange is still cold; the stress sits where the hot shaft meets the hub and around the bolt holes.](shaft_flange_thermal_stress.png)

![The warm-up over three hours: the heat climbs the shaft and enters the hub, and the stress follows it. Both colour scales are fixed for every frame.](shaft_flange_thermal_stress.gif)

The temperature rise (left) and the von Mises stress (right) during the three-hour warm-up.

> CAD: NIST MBE PMI test case CTC-05, <https://www.nist.gov/ctl/smart-connected-systems-division/smart-connected-manufacturing-systems-group/mbe-pmi-0>.
> NIST's [copyrights page](https://www.nist.gov/copyrights-disclaimers) asks for this credit.

## The problem

$$\rho c\,\partial_t T-\nabla\!\cdot(k\nabla T)=0,\qquad
\nabla\!\cdot\boldsymbol\sigma=\mathbf 0,\qquad
\boldsymbol\sigma=\mathbb C:\big(\boldsymbol\varepsilon(\mathbf u)-\alpha\,T\,\mathbf I\big),$$

with $T$ the rise over ambient, a flux into the journal, convection $k\,\partial_nT=-h\,T$ on every face, and the bolt
seats fixed. A free solid cylinder with $T=\Delta T\,r^2/R^2$ has the axial stress (Timoshenko & Goodier)

$$\sigma_{zz}=\frac{E\alpha\Delta T}{1-\nu}\Big(\frac12-\frac{r^2}{R^2}\Big).$$

## The jNO code

gmsh imports the STEP file in metres, cuts the journal out as faces of its own, and names the faces that carry
conditions as physical groups, which become jNO regions:

```python
gmsh.option.setString("Geometry.OCCTargetUnit", "M")  # the file is in inches
occ = gmsh.model.occ
occ.importShapes(str(STEP))
occ.synchronize()
occ.fragment([(3, 1)], [(2, occ.addDisk(0, 0, z, 0.2, 0.2)) for z in BAND])  # planes through the shaft: the journal
...
gmsh.model.addPhysicalGroup(2, seat, name="seat")  # the floors of the ten counterbores, under the bolt heads
gmsh.model.addPhysicalGroup(2, [s for s in journal if box(s)[3] < 0.034], name="journal")  # the shaft, not the hub
```

The heat terms are one function, used for a manufactured-solution check and for the run. The stress holds the thermal
strain, and the bolts are a Dirichlet term:

```python
sigma = (lam * tr(eps(u)) - (3 * lam + 2 * mu) * ALPHA * T.bind(x=x, y=y, z=z, t=t)) * I3 + 2 * mu * eps(u)
dev = sigma - tr(sigma) / 3 * I3
mises = jno.np.sqrt(1.5 * ddot(dev, dev) + 1e-30)
fem = jno.fem(
    heat_terms(d, T, nothing, nothing, Q, init=nothing)
    + [
        ddot(sigma, eps(v)),  # equilibrium
        u(*seat) - (0.0, 0.0, 0.0),  # bolted: no displacement on the bolt seats
    ]
)
traj = np.asarray(fem.solve(linear=jno.solve.lu(backend="pardiso")).eval())
```

The rows of $f\,S$ over those of $S$ are the lumped projection of $f$ onto the nodes, which gives the stress:

```python
rows_of = lambda f, k: np.asarray(fem.eval(f * S, traj[k]))[fem.blocks[iT]]  # the rows of the T test functions
nodal = lambda f, k: rows_of(f, k) / rows_of(1.0, 0)
```

## Result

34,756 nodes, 151,597 tetrahedra, P1 for both fields, 180 steps:

| check | result |
|---|---|
| manufactured temperature on three meshes | error order 2.3 and 2.5 in $h$ |
| heat in = stored + convected, every step | $2\times10^{-14}$ |
| final peak rise against a steady solve | 134.2 K / 134.4 K |
| uniform heating, free expansion: von Mises / $E\alpha T_0$ | $7\times10^{-15}$ |
| hot shaft against Timoshenko–Goodier, rms gap | 9.2 % of the peak (a finite shaft held by the hub) |

The stress peaks at 23.2 MPa von Mises at 88 minutes, at the root of the shaft where it meets the hub.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/shaft_flange_thermal_stress.py:code"
    ```
