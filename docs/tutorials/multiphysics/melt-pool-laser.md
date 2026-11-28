# A laser melt pool: melting, thermal stress and distortion

<span class="tutorial-tag">FEM</span> [:material-download: `melt_pool_laser.py`](melt_pool_laser.py){ .tutorial-download download="melt_pool_laser.py" }

![A laser crossing a steel plate, in two panels of the top 0.4 mm of the plate. Above, the computed temperature from 300 K (dark) to 2800 K (light yellow) with a white contour at the 1690 K solidus that outlines the melt pool, and a marker for the laser position. Below, the von Mises stress of the solid in GPa on its own colour scale: a ring of high stress hugs the pool, the liquid inside carries none, and the stress fades as the pool freezes after the beam leaves at 6 ms.](melt_pool_laser.gif)

*Computed temperature (inferno, above) and the von Mises stress of the solid (viridis, below, GPa) over the 20 ms of the run, one frame per twenty steps of the march (the plate is 1.2 mm long and 0.4 mm deep; lengths in µm). The white line is the contour of the computed temperature at the solidus. The stress is evaluated from the computed displacement and temperature, cell by cell, and averaged onto the nodes; the stress colour range is the same in every frame.*

A laser crosses a steel plate at 0.15 m/s. Metal melts behind it, the pool travels with the beam, and
once the beam leaves the pool freezes and the plate cools. The heated solid around the pool wants to expand
and is held by the cold metal, so it carries a very large stress; the liquid carries none. This tutorial is
that whole chain as **one term list, marched once**:

> laser → conduction with latent heat → a melt pool → thermo-elastic stress and distortion → freezing

$$\rho\,c_{\text{eff}}(T)\,\dot T = \nabla\!\cdot(k\nabla T), \qquad \nabla\!\cdot\boldsymbol\sigma = 0$$

$$\boldsymbol\sigma = 2G\,\boldsymbol\varepsilon(\mathbf w) + \lambda\,\mathrm{tr}\,\boldsymbol\varepsilon(\mathbf w)\,\mathbf I - (3\lambda + 2G)\,\alpha\,(T - T_0)\,\mathbf I$$

and the figure reports the **von Mises stress** $\sigma_{vM}=\sqrt{\tfrac12\big[(\sigma_{xx}-\sigma_{yy})^2+(\sigma_{yy}-\sigma_{zz})^2+(\sigma_{zz}-\sigma_{xx})^2\big]+3\sigma_{xy}^2}$ of the solid. The plate is thin in $z$ only in the sense of plane strain (it is held at $\varepsilon_{zz}=0$), so the stress out of the plane, $\sigma_{zz}=\lambda\,\mathrm{tr}\,\boldsymbol\varepsilon-(3\lambda+2G)\alpha(T-T_0)$, is part of it.

Nothing is passed to `fem.solve()` but solver slots. The phase change, the moving heat source and the
coupling are all *terms*.

## Three ideas carry the model

**Latent heat is an apparent heat capacity.** Melting absorbs 270 kJ/kg that never shows up as a
temperature rise. Rather than tracking an interface, put it in the specific heat as
$c_{\text{eff}} = c_p + L_f\,\mathrm{d}f_\ell/\mathrm{d}T$, where the liquid fraction $f_\ell$ is a
smooth ramp through the mushy range. That is a formula, so it goes straight in:

```python
fl = 0.5 * (1.0 + tanh((Ti - T_MID) / T_HALF))
c_eff = CP + L_FUS * 0.5 * (1.0 - tanh((Ti - T_MID) / T_HALF) ** 2) / T_HALF
```

!!! warning "The time step has to resolve the spike"
    $c_{\text{eff}}$ is a narrow peak — 40 K wide here. If $T$ jumps past the mushy range inside one
    step, the latent heat is simply *missed* and the pool runs hot. Measured on a coarse march (15
    steps over 4 ms): **4868 K**, against 2750 K once the step is small enough. It is not a stability
    failure, so nothing warns you; the answer is just wrong.

**A liquid carries no shear.** The moduli are scaled by the solid fraction squared, so the melt goes
soft and cannot support the thermal strain it is under. The liquid is therefore *in* the stress
equation but carries almost none of it; the stress shown below is zero in the pool and
concentrated in the solid around it:

```python
solid = (1.0 - fl) ** 2 + E_MIN
thermal = lambda f: (3 * LAM + 2 * G_EL) * ALPHA * (Ti - T0) * f  # the stress that blocked thermal expansion would carry
sigma = jno.lag(solid) * (2 * G_EL * eps(w) + LAM * tr(eps(w)) * I2 - thermal(I2))
```

(The factor is lagged in the solve, so that its tangent does not make the Newton step stiff; the stress
that is *reported* uses it unlagged.)

**Radiation is written as a heat-transfer coefficient.** $\varepsilon\sigma(T^4 - T_0^4)$ factors
exactly into $h_{\text{rad}}(T)\,(T - T_0)$ with $h_{\text{rad}} = \varepsilon\sigma(T^2+T_0^2)(T+T_0)$.
Lagging *that* is stable where the raw quartic is not — measured, one overshooting Newton iterate on
$T^4$ sent the solve to $2.8\times10^{8}$ K.

## The stress is read from the solution

Nothing is solved for the stress: it is the weak form's own expression, evaluated on the computed
displacement and temperature. `fem.eval` of an expression times the test function gives, in each row, the
integral of that expression against a hat function, so dividing by the rows of the test function alone gives a
nodal average (the same device the Joule-fuse page uses for its heating). Written out for plane strain, with
the out-of-plane stress `s_zz` that the plate cannot relax:

```python
e = eps(w)
e_xx, e_yy, e_xy = e[..., 0, 0], e[..., 1, 1], e[..., 0, 1]
iso = LAM * (e_xx + e_yy) - thermal(1.0)  # the isotropic part of the stress, the blocked thermal expansion included
s_xx, s_yy = solid * (2 * G_EL * e_xx + iso), solid * (2 * G_EL * e_yy + iso)
s_zz, s_xy = solid * iso, solid * 2 * G_EL * e_xy
mises = jno.np.sqrt(0.5 * ((s_xx - s_yy) ** 2 + (s_yy - s_zz) ** 2 + (s_zz - s_xx) ** 2) + 3 * s_xy**2) / 1e9
lump = np.asarray(fem.eval(1.0 * S, traj[0]))[fem.blocks[fem.block_index(T)]]  # nodal weights: rows of a term are integrals
vm = lambda state: np.asarray(fem.eval(mises * S, state))[fem.blocks[fem.block_index(T)]] / lump  # nodal average per step
frames = np.arange(0, NSTEPS + 1, 20)  # the steps the animation shows
VM = np.array([vm(traj[k]) for k in frames])
```

The stress is written from the strain components, not by indexing the stress tensor: `sigma[..., 0, 0]` works
for a tensor built from the strain alone, but not once a bound field such as the temperature multiplies it
(git-bug `1699862`). The pool carries no stress because `solid` is $10^{-6}$ there; the solid around it,
which wants to expand and is held by cold metal, carries the most.

**The check: a plate heated evenly.** A plate heated by $\Delta T$ everywhere and free to expand has no
in-plane stress at all; in plane strain it carries only $\sigma_{zz}=-E\alpha\Delta T$, so its von Mises
stress is $E\alpha\Delta T$. The script builds that state (the temperature raised by 300 K, the displacement
the free expansion $(1+\nu)\alpha\Delta T\,\mathbf x$) and evaluates the same `vm`:

```python
heated, dT = traj[0].copy(), 300.0
heated[fem.blocks[fem.block_index(T)]] = T0 + dT
heated[fem.blocks[fem.block_index(w)]] = ((1 + NU) * ALPHA * dT * pts).ravel()  # free in-plane expansion, dT < T_SOL
free = vm(heated)
assert np.allclose(free, E_MOD * ALPHA * dT / 1e9, rtol=1e-6)  # stress-free in plane, E alpha dT out of plane
assert VM[i_hot, core] < 0.01 * VM.max()  # the liquid at the heart of the pool carries (almost) none
```

It gives 1.0200 GPa everywhere, which is $E\alpha\Delta T$ to six digits. This tests the stress expression,
its units and the plane-strain $\sigma_{zz}$; the second assert tests the liquid: at the hottest node of the
pool, in the liquid, the stress is below 0.0001 GPa.

## The mesh has to be graded, and `size=` takes a callable

The pool is **~50 µm deep in a 400 µm domain**. A uniform mesh fine enough to resolve it spends almost
every element on cold metal that only conducts. `size=` accepts a function of position, which becomes
a gmsh mesh-size callback (three arguments, not two: gmsh calls a size function as `f(x, y, z)` whatever the dimension):

```python
h_of = lambda x, y, z: (
    H_FINE + (H_COARSE - H_FINE) * min(1.0, max(0.0, (LY - y) / BAND))
)  # three arguments, as gmsh calls it
d = jno.shape.rect(0, 0, LX, LY, size=h_of).domain(time=(0.0, T_END, NSTEPS + 1))
```

| mesh | nodes | through the pool depth |
|---|---|---|
| uniform 16 µm | 2,296 | **3 cells** — a recirculation cannot live in that |
| uniform 4 µm | 35,226 | 12 cells |
| **graded 4 → 30 µm** | **4,280** | **13 cells** |

Same near-surface resolution as the uniform 4 µm mesh for **8× fewer nodes**. (The two uniform rows are
from an earlier gmsh; the graded row is this script's run.)

!!! danger "`f(x, y)` is the natural thing to write, and it is wrong"
    The callback passes three coordinates in 2-D as well as 3-D. A two-argument function raises inside
    gmsh's C callback, where it used to surface as `Wrong mesh element size lc = 0 (lcmin = 0,
    lcmax = 1e+22)` — naming neither the callable, nor its signature, nor the shape. Worse, whether it
    surfaced at all depended on gmsh's global state: the same wrong function raised in a fresh process
    and meshed *silently* in one that had already built other meshes. jNO now probes the callable
    before registering it and refuses by name. Note also that meshing is **lazy** — `.domain()` alone
    never reaches the callback.

## What it produces

4,280 nodes / **12,840 DOFs**, 2000 steps of 10 µs over 20 ms — about **11 minutes** on a CPU.

| | |
|---|---|
| peak temperature | **2756 K** at 4.74 ms (solidus 1690 K; steel boils near 3100 K, so this stays in conduction mode) |
| melt pool | 350 µm long × **53 µm deep — 13 cells through the depth**, 637 molten nodes |
| beam leaves the domain | 6.0 ms |
| pool state at 20 ms | **frozen** — 450 K, zero molten nodes |
| peak distortion | **13.143 µm** at 5.99 ms (surface +6.20 µm) |
| **peak von Mises stress** | **5.25 GPa** at 3.60 ms, in the solid around the pool; below 0.0001 GPa at the pool's hottest node |
| distortion and stress at 20 ms | 1.241 µm (surface −0.225 to +1.039 µm) and 0.50 GPa, the plate still 150 K above ambient at its hottest |

The stress is the linear-elastic number: steel yields near 0.3 GPa, so a real plate would flow plastically
long before 5 GPa and the stress would stay near its yield stress. The model has no plasticity and no
memory, so its displacement and stress at any instant follow from the temperature at that instant: the
uniform-temperature check above is a plate that returns to rest, and so would this one once the track has
cooled to 300 K. The 1.241 µm and the 0.50 GPa at 20 ms are the response to the 150 K that the track still
carries (0.50 GPa is $E\alpha\Delta T$ for $\Delta T=150$ K, 0.51 GPa, held by the cold metal around it), not
strain locked in by the melting.

!!! success "Three checks it has to pass"
    **Physics.** Free thermal expansion over the heated depth is $\alpha\,\Delta T\,L$, with $L$ the
    thermal diffusion length $\sqrt{\alpha t} = 185$ µm at the peak instant. That bounds the surface
    rise at **≤ 6.43 µm**; the computed rise is **6.20 µm**.

    **Stress.** A plate heated by 300 K everywhere and free to expand has a von Mises stress of
    $E\alpha\Delta T=1.0200$ GPa (all of it out of plane); the script's stress expression gives that to six
    digits at every node, and a stress below 0.0001 GPa at the pool's hottest node (liquid).

    **Mesh independence.** The same model on a *uniform* 16 µm mesh (3 cells through the pool) gave a
    residual within 1% and a peak within 0.1% of the graded mesh's when it was measured on an earlier
    mesh (1.246 µm and 13.076 µm against 1.239 µm and 13.074 µm). The grading buys pool resolution, not a
    different answer.

## Scope — what this model is not

**Conduction mode only.** The top surface stays flat, so there is no depression, no humping, no
keyhole. No evaporation and no recoil pressure.

**Elastic only.** No plasticity, creep or temperature-dependent moduli: the stress is the elastic response to
the temperature of the moment, which overshoots a real plate's yield stress by an order of magnitude, and it
keeps no residual stress once the temperature is uniform again. Residual stress from a weld needs a plastic
(or at least a history-dependent) law on top of this term list.

??? note "Melt convection: what was measured, and why it is not switched on"
    A real pool convects. Surface tension falls with temperature for a clean metal
    ($\mathrm{d}\gamma/\mathrm{d}T < 0$), so the free surface is dragged from the hot centre outward —
    the Marangoni roll that makes a conduction-mode pool wide and shallow. Measured from the converged
    temperature field here, the traction is **6370 Pa** ($\partial T/\partial x = 1.59\times10^{7}$ K/m).
    It is the dominant driver at this scale; Boussinesq buoyancy is negligible and was measured to be.

    Adding it needs a velocity and a pressure, a Carman–Kozeny drag $A(T)\mathbf u$ to freeze the
    solid, and PSPG/SUPG stabilisation. Three things were established:

    * **A steady, resolved pool converges at molecular viscosity.** Refining a steady probe with the
      same drag and traction: 16 µm **fails**, 8 µm gives 10.78 m/s, 6 µm 9.33 m/s, 4 µm 8.97 m/s. An
      earlier conclusion here — that the pool is turbulent at $Re\approx9000$ so a laminar model has
      nothing to converge to — was **wrong**; the failure was under-resolution, and the effective
      viscosity used to work around it was unnecessary.
    * **The Carman–Kozeny constant sets the conditioning.** $C = 10^{7}$ puts $10^{10}$ in the solid
      against a viscous scale of ~$4\times10^{2}$, and the transient march will not step through the
      melt onset. At $C = 10^{5}$–$10^{6}$ it marches in about a minute.
    * **The coupled transient is still not trustworthy.** With the Marangoni traction on, the march
      either fails to finish or converges to a thermally wrong state — 907 K where conduction alone
      gives 2490 K at the same instant, with velocities of order $10^{-5}$ m/s that cannot explain the
      difference. That is an unexplained defect, not a modelling choice, so convection is left out
      rather than shipped looking plausible.

    The failure is at least *legible*: a transient march now reports the step it failed at
    (`step 37 of 120, t = 0.00038` — the instant the first cell melts), instead of returning a finite,
    plausible trajectory.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/melt_pool_laser.py:code"
    ```
