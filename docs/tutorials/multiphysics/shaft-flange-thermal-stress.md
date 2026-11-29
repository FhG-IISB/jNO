# A heated shaft on a bolted flange: heat, then thermal stress, in a CAD part

<span class="tutorial-tag">FEM</span> [:material-download: `shaft_flange_thermal_stress.py`](shaft_flange_thermal_stress.py){ .tutorial-download download="shaft_flange_thermal_stress.py" } [:material-download: `nist_ctc_05_asme1_rd.stp`](nist_ctc_05_asme1_rd.stp){ .tutorial-download download="nist_ctc_05_asme1_rd.stp" }

A bearing heats the journal of a steel shaft that stands on a bolted flange. The heat spreads through the
shaft, hub and flange and leaves by convection; every warm region wants to expand, the cold rest and the bolts
hold it back, and that disagreement is stress. The geometry is not drawn in the script: it is a STEP file from
the National Institute of Standards and Technology, read by gmsh, meshed, and solved by the same two
unknowns as in the [bimetallic strip](bimetallic-strip.md), now in three dimensions,

$$\rho c\,\partial_t T-\nabla\!\cdot(k\nabla T)=0,\qquad
\nabla\!\cdot\boldsymbol\sigma=\mathbf 0,\qquad
\boldsymbol\sigma=\mathbb C:\big(\boldsymbol\varepsilon(\mathbf u)-\alpha\,T\,\mathbf I\big),$$

with $T$ the temperature rise over the 20 C ambient. The part starts at ambient, a flux $q$ enters through the
journal, convection $k\,\partial_nT=-h\,T$ takes heat away from every face, and the displacement is zero on the
floors of the ten bolt counterbores and free elsewhere. The mechanics is quasi-static.

![The CAD part twice at the instant of the largest stress, 88 minutes into the warm-up: the temperature rise (left, inferno colours, 0 to 140 K) and the von Mises stress (right, 0 to 20 MPa). The shaft is hot, the flange is still cold; the stress sits where the hot shaft meets the hub and around the bolt holes.](shaft_flange_thermal_stress.png)

![The warm-up over three hours: the heat climbs the shaft and enters the hub, and the stress follows it. Both colour scales are fixed for every frame.](shaft_flange_thermal_stress.gif)

## The geometry: a NIST test part

The part is test case CTC-05 of the NIST MBE PMI validation and conformance test cases: a flange with ten
counterbored bolt holes, a round hub, a rectangular block and a shaft. It is committed next to the script as
[`nist_ctc_05_asme1_rd.stp`](nist_ctc_05_asme1_rd.stp), the geometry-only STEP file of the set (327 kB).

> CAD: NIST MBE PMI test case CTC-05, <https://www.nist.gov/ctl/smart-connected-systems-division/smart-connected-manufacturing-systems-group/mbe-pmi-0>

NIST states on its [copyrights page](https://www.nist.gov/copyrights-disclaimers) that, "with the exception of
material marked as copyrighted, information presented on NIST sites are considered public information and may be
distributed or copied. Use of appropriate byline/photo/image credits is requested." That is a general statement
for the site, not a licence written for these CAD files; the attribution above is the credit it asks for.

The file is in **inches**, and the part measures 527 x 559 x 483 mm (20.7 x 22.0 x 19.0 in), with a shaft of
63.5 mm diameter. `Geometry.OCCTargetUnit = "M"` makes gmsh convert it to metres on import, and the script works
in SI units.

## From STEP to a named mesh

gmsh reads the STEP file with OpenCASCADE. Two planes are fragmented into the volume at the ends of the bearing
band, so that the journal becomes faces of its own, and the faces we load or fix are collected into physical groups
that `jno.domain` turns into region names: `seat` (the counterbore floors) and `journal`. The element size is
halved around the shaft, where the stress is read.

```python
def cad_mesh(h, path):
    """The STEP file as a tetrahedral gmsh mesh (in metres) with the faces we load named: the journal and the bolt seats."""
    gmsh.initialize()
    gmsh.option.setString("Geometry.OCCTargetUnit", "M")  # the file is in inches
    occ = gmsh.model.occ
    occ.importShapes(str(STEP))
    occ.synchronize()
    occ.fragment([(3, 1)], [(2, occ.addDisk(0, 0, z, 0.2, 0.2)) for z in BAND])  # planes through the shaft: the journal
    ...
    gmsh.model.addPhysicalGroup(2, seat, name="seat")  # the floors of the ten counterbores, under the bolt heads
    gmsh.model.addPhysicalGroup(2, [s for s in journal if box(s)[3] < 0.034], name="journal")  # the shaft, not the hub
```

The mesh has 34,756 nodes and 151,597 tetrahedra. The displacement is **P1** (linear), like the temperature:
three displacement unknowns per node already make 139,024 unknowns with the temperature, and the direct solver
of P2 on the same mesh does not fit in the memory a tutorial should ask for. The price is a stiffer, less
accurate strain; the stress below is correct in the pattern and its size to within the closed-form check further
down, not to the last digit.

## One heat term for the check and for the run

The heat equation is written once, as a function of the source, the convection data and the heater flux, so the
manufactured-solution check and the real run use identical terms:

```python
def heat_terms(d, T, source, robin, flux, init=None):
    """rho c T_t - div(k grad T) = source;  k dT/dn + h T = robin on every face, and a flux q into the journal."""
    x, y, z, t = d.variable("interior", split=True)
    xb, yb, zb, tb, nx, ny, nz = d.variable("boundary", normals=True, split=True)
    j = d.variable("journal", split=True)
    S, Tb, Tw = T.test(), T.bind(x=x, y=y, z=z, t=t), T.bind(x=xb, y=yb, z=zb, t=tb)
    grad, dot = lambda w: jno.np.jacobian(w, [x, y, z]), jno.np.inner
    volume = KTH * dot(grad(Tb), grad(S)) - source(x, y, z, t) * S + (RHOC * Tb.t * S if init else 0)
    terms = [
        volume,
        (H * Tw - robin(xb, yb, zb, tb, (nx, ny, nz))) * S.bind(x=xb, y=yb, z=zb, t=tb),
        -flux * S.bind(x=j[0], y=j[1], z=j[2]),
    ]
    if init:  # a march: the initial state
        terms.append(T(*(ci := d.variable("initial", split=True))) - init(*ci))
    return terms
```

## The coupled model

The stress is written once, with the thermal strain inside it, and the elasticity term is
$\sigma(u,T):\varepsilon(v)$. The bolts are a Dirichlet term on the `seat` region.

```python
sigma = (lam * tr(eps(u)) - (3 * lam + 2 * mu) * ALPHA * T.bind(x=x, y=y, z=z, t=t)) * I3 + 2 * mu * eps(u)
dev = sigma - tr(sigma) / 3 * I3
mises = jno.np.sqrt(1.5 * ddot(dev, dev) + 1e-30)
szz = jno.np.inner(jno.np.inner(sigma, ez, n_contract=1), ez)
nothing = lambda *c: 0.0
fem = jno.fem(
    heat_terms(d, T, nothing, nothing, Q, init=nothing)
    + [
        ddot(sigma, eps(v)),  # equilibrium
        u(*seat) - (0.0, 0.0, 0.0),  # bolted: no displacement on the bolt seats
    ]
)
traj = np.asarray(fem.solve(linear=jno.solve.lu(backend="pardiso")).eval())
```

The temperature does not depend on the displacement, so the solver factorises one linear system and reuses it at
every step of the backward Euler march.

## Reading the stress at the nodes

The solution holds $T$ and $\mathbf u$ at the nodes. The stress is a derivative of $\mathbf u$ and is constant in each
P1 element, so a nodal value needs a projection. jNO has no public evaluation of a derived field of a
vector solution at the nodes (git-bug `9418cad`), so the script gets it from what is public: `fem.eval` returns the
rows of a weak form, and the rows of $f\,S$ over those of $S$ are the mass-lumped $L^2$ projection of $f$.

```python
rows_of = lambda f, k: np.asarray(fem.eval(f * S, traj[k]))[fem.blocks[iT]]  # the rows of the T test functions
nodal = lambda f, k: rows_of(f, k) / rows_of(1.0, 0)
```

`nodal(mises, k)` is the von Mises stress at the nodes of step `k`, written in jNO from the displacement gradient.
Nothing is computed by hand in numpy.

## Four checks

The script asserts all four.

**1. A manufactured temperature on this geometry.** The temperature $a(x,y,z)+t\,b(x,y,z)$ (smooth, with a ramp in
time, so the backward Euler march has no time error) fixes the volume source and the convection data on the CAD
surface, and the same `heat_terms` solve it on three meshes. The $L^2$ error falls
from 4.6 mK (8,696 nodes) to 2.8 mK (16,420) and 1.5 mK (34,756), orders 2.3 and 2.5 in the mesh size
($h\propto n^{-1/3}$): second order, as P1 should give.

**2. The energy balance of every step.** The heater puts 239 W into the journal. With the rows of each weak term
summed, heat in = stored + convected out holds at every one of the 180 steps to a relative 2e-14: the march
conserves heat to round-off. At the end, 98.6 % of the heater power leaves by convection, and the peak rise of
134.2 K is 0.2 % below the 134.4 K of a direct solve of the steady problem on the same mesh (also asserted).

**3. No gradient, no stress.** Heat the whole part uniformly by 50 K and let it expand freely, $\mathbf u=\alpha T_0\mathbf x$:
the equilibrium residual is 1e-14 of the thermal load and the mean von Mises stress is 7e-15 of $E\alpha T_0$.
The eigenstrain, the stress and the weak form agree to round-off.

**4. A hot cylinder against its closed form.** A free solid cylinder with $T=\Delta T\,r^2/R^2$ has the axial stress
$\sigma_{zz}=\frac{E\alpha}{1-\nu}\big(\tfrac{2}{R^2}\!\int_0^R T r\,dr-T\big)$ (Timoshenko and Goodier), here
$\tfrac{E\alpha\Delta T}{1-\nu}(\tfrac12-r^2/R^2)$ with $\pm85.7$ MPa at $\Delta T=50$ K. The shaft is long enough
for this to hold near its middle, so the script prescribes that temperature in the shaft on the same mesh and bolts, and
projects $\sigma_{zz}$ in the same problem. The result spans -103.9 to 88.9 MPa; the rms gap to the formula is 9.2 % of the
peak. It is not round-off because the shaft is not infinite, the hub holds its root, and the P1 projection overshoots at
the surface; the assert allows 12 %, which still separates the right profile from a wrong sign or factor.

The run peaks at **23.2 MPa von Mises at 88 minutes**, and ends at 23.1 MPa, at the root of the shaft where it meets the hub.
The stress is modest because the shaft is free to grow along its axis; what is held back is the heat that reaches
the hub.

## What this model is not

- **Material and loads are representative, not the part's.** Steel values, a uniform flux and one convection
  coefficient; NIST's file defines the shape only, and no real bearing is modelled.
- **No contact, no bolt preload.** The bolt seats are a fixed displacement; the bolts do not stretch and the flange
  cannot lift or slip.
- **Linear elasticity.** The stress stays far below yield; no plasticity, no temperature dependence of $E$, $k$ or $\alpha$.
- **A coarse mesh.** Elements are 12 mm, 6 mm around the shaft; the small holes on the block are only roughly
  resolved, and the stress at the bolt holes is a pattern, not a design value.
- **P1 stress.** Piecewise constant per element and projected to the nodes; it is smooth but not converged at
  singular corners.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/shaft_flange_thermal_stress.py:code"
    ```
