# Pulsatile blood flow through an artery with a saccular aneurysm

<span class="tutorial-tag">FEM</span> [:material-download: `pulsatile_aneurysm_3d.py`](pulsatile_aneurysm_3d.py){ .tutorial-download download="pulsatile_aneurysm_3d.py" }

A straight artery of 4 mm diameter carries blood pulsing at 75 beats per minute past a **saccular aneurysm**, a
spherical pouch on its side joined by a short neck. The flow is 3-D incompressible Navier–Stokes for a Newtonian
fluid, driven by a **Womersley profile** at the inlet, with zero traction at the outlet and no slip on the rigid
wall. Three cardiac cycles are marched on a tetrahedral mesh; the last one is the result, and three checks
(the exact Womersley profile in the straight inlet, mass conservation, periodicity) come with it. The quantity of
clinical interest is the **wall shear stress** (WSS) on the dome, and the picture is the vortex the pulse drives into the sac.

$$\partial_t\mathbf u + (\mathbf u\!\cdot\!\nabla)\mathbf u - \nu\Delta\mathbf u + \nabla p = 0,\qquad \nabla\!\cdot\mathbf u = 0,\qquad \tau_w = \mu\,\partial_n\mathbf u_t$$

![Speed on the mid-plane of an artery with a saccular aneurysm over one cardiac cycle, in blue-green on a logarithmic scale, with in-plane streamlines: the pulse enters the neck, a large vortex forms in the sac and spirals slowly until the next beat. A small curve at the upper right marks the phase of the inflow.](pulsatile_aneurysm_3d.gif)

The animation is the last cycle (51 of its 100 steps), rendered in Blender: the artery wall translucent, the
speed $|\mathbf u|$ of the P1 solution on the mid-plane $y=0$ cut through the tetrahedra, and in-plane streamlines
traced through that field. The speed is on a **logarithmic scale** from 1 mm/s to 1500 mm/s, because the sac moves
about a hundred times slower than the artery and would be invisible on a linear one.

![Two views of the artery with the aneurysm: above, speed on the mid-plane at peak systole on the logarithmic scale; below, the wall shear stress averaged over the cycle on the neck and dome, in yellow to red, with the parent artery pale. The wall shear is lowest in the upper half of the sac and highest at the neck.](pulsatile_aneurysm_3d.png)

The lower view is the **time-averaged wall shear** of the last cycle on the neck and dome. Its colour range ends at the
98th percentile of the dome values, so the neck rim, where the stress is largest, saturates.

## The artery, in jNO's shape language

The artery is a union of three solids built with the OpenCASCADE kernel behind `jno.shape` and meshed with
tetrahedra of size 0.45 mm in the straight parts and 0.30 mm around the neck and sac. That is 7,578 nodes and 35,718
tetrahedra, or 30,312 unknowns for P1 velocity and pressure. All lengths are in mm.

```python
artery = (
    jno.shape.cylinder(0, 0, 0, 0, 0, L_IN + L_OUT, R, size=H_ARTERY)
    | jno.shape.cylinder(0, 0, L_IN, X_SAC, 0, 0, R_NECK, size=H_SAC)
    | jno.shape.sphere(X_SAC, 0, L_IN, R_SAC, size=H_SAC)
)

```

| | value |
|---|---|
| artery radius, straight inlet and outlet | 2 mm, 12 mm and 10 mm |
| neck radius, sac radius, sac centre from the axis | 1.5 mm, 2.6 mm, 4.4 mm |
| density, dynamic viscosity | 1060 kg/m³, 3.5 mPa s (Newtonian) |
| heart rate, mean velocity over section and cycle | 75/min (1.25 Hz), 250 mm/s |

The tags `bottom` (inlet), `top` (outlet), `side` (artery and neck wall) and `surface` (the sac wall) are the ones
`jno.shape` gives the fused solids. The kinematic viscosity is $\nu=\mu/\rho=3.30$ mm²/s, so the mean Reynolds
number is $UD/\nu=303$ and the peak one 664. The Womersley number is $\alpha=R\sqrt{\omega/\nu}=3.08$: the profile is
flatter than a parabola and lags the pressure gradient, which is what the check below tests. The numbers are
representative of a medium cerebral artery, not a patient.

## The scheme

The formulation is that of the [DFG vortex-shedding tutorial](vortex-shedding-dfg-2d2.md) written in three
dimensions: equal-order **P1/P1 with SUPG and PSPG** stabilisation (the stable P2/P1 pair would cost about five
times the unknowns in 3-D, see the [3-D cavity](cavity-3d-equal-order.md)), marched with **BDF2** in 100 steps per
cycle, a Newton iteration on the assembled tangent and a sparse direct factorisation (PARDISO).

```python
G = d.cell_metric
tau = jno.lag(((2 / dt) ** 2 + dot(u, dot(G, u)) + C_I * NU**2 * ddot(G, G)) ** -0.5)
r_m = adv(u, u) - NU * jno.np.laplacian(u, [x, y, z]) + grad(p)
momentum = dot(ddt(u), v) + dot(adv(u, u), v) + NU * ddot(grad(u), grad(v)) - p * div(v) + tau * dot(adv(v, u), r_m)
continuity = -q * div(u) - tau * dot(grad(q), r_m)
```

The marches are one per cardiac cycle, each started from the state the previous one ended in (`x0`), so the loop
can print its progress; the first starts from rest. The outlet carries no term, which is jNO's zero-traction
condition.

## The Womersley inflow

For a flow rate $Q(t)=Q_\text{mean}\,(1+\operatorname{Re}\sum_{k=1}^{3}A_k e^{ik\omega t})$ the axial velocity in a tube of radius $R$ is
the steady Poiseuille part plus, for each harmonic,

$$f_k(s)=\frac{1-J_0(\zeta_k\sqrt s)/J_0(\zeta_k)}{1-2J_1(\zeta_k)/(\zeta_k J_0(\zeta_k))},\qquad \zeta_k=i^{3/2}\alpha\sqrt k,\quad s=(r/R)^2 .$$

The three coefficients $A_k$ are chosen so that $Q(0)=0$ (the first cycle starts from rest) and the flow peaks
early in the cycle at 2.4 times its mean, with a weak reversal in late diastole. An expression in a weak form cannot
call a Bessel function of a complex argument, so the inflow is the **power series** of $J_0$, a polynomial in $s$,
evaluated by Horner's rule in the boundary variables and multiplied by $\cos k\omega t$ and $\sin k\omega t$. The
time-dependent Dirichlet value is an ordinary term; nothing is passed to the solver:

```python
s = (xi**2 + yi**2) / R**2
horner = lambda c: reduce(lambda acc, ck: acc * s + ck, c[::-1])
beat = sum(
    horner(series(h).real) * jno.np.cos(h * OMEGA * ti) - horner(series(h).imag) * jno.np.sin(h * OMEGA * ti)
    for h in HARMONICS
)
fem = jno.fem(
    [
        momentum,
        continuity,
        u(xi, yi, zi, ti)[0] - 0.0,
        u(xi, yi, zi, ti)[1] - 0.0,
        u(xi, yi, zi, ti)[2] - UMEAN * (2 * (1 - s) + beat),
        *[u(*w) - 0.0 for w in walls],  # no slip; the outlet gets no term (zero traction)
        u(*ci) - 0.0,  # the first cycle starts from rest, where Q(0) = 0
```

The checks below do not use the series: the reference is `scipy.special.jv` of the same $\zeta_k$, so the series
and the exact Bessel solution are compared too.

## Checks

The post-processing is a second, steady `jno.fem` on the same mesh whose only job is to carry the same unknowns.
`fem.eval` refuses a transient form, but on this twin it integrates any weak or test-free term at any saved state:
the flow rate through an end face, the wall traction as a weak term, the vorticity.

```python
# (1) the straight inlet section against the exact Womersley solution, at eight phases of the last cycle
inlet = (pts[:, 2] > 1.0) & (pts[:, 2] < 7.0) & (np.hypot(pts[:, 0], pts[:, 1]) <= R + 1e-9)
s_n = (pts[inlet, 0] ** 2 + pts[inlet, 1] ** 2) / R**2
phases = (CYCLES - 1) * PER_CYCLE + np.arange(8) * PER_CYCLE // 8
peak = exact(0.0, ts[(CYCLES - 1) * PER_CYCLE :]).max()  # peak centre-line velocity of the cycle
err_axial = max(np.abs(nodal(states[i])[inlet, 2] - exact(s_n, ts[i])).max() for i in phases) / peak
err_cross = max(np.abs(nodal(states[i])[inlet, :2]).max() for i in phases) / peak
print(f"Womersley section: alpha = {ALPHA:.2f}, peak centre-line velocity {peak:.0f} mm/s, Re_peak = {peak * R / NU:.0f}")
print(f"  axial velocity: max error {100 * err_axial:.1f}% of the peak at eight phases; cross-flow {100 * err_cross:.2f}%")

# (2) mass: what flows in flows out, and the inflow is the prescribed waveform
leak = np.abs(Q_in - Q_out).max() / np.abs(Q_in).max()
dev = np.abs(Q_in - Q_beat).max() / Q_beat.max()
print(
    f"mass: max |Q_in - Q_out| = {leak:.1e} of the peak flow rate {Q_in.max() / 1e3:.2f} mL/s; inflow vs prescribed {100 * dev:.2f}%"
)
```

| check | result | tolerance asserted |
|---|---|---|
| Womersley profile, nodes with $1<z<7$ mm, eight phases of the last cycle | axial error **5.1 %** of the peak centre-line velocity (1096 mm/s); cross-flow 0.64 % | 8 %, 2 % |
| mass: $\max\lvert Q_\text{in}-Q_\text{out}\rvert$ over all 301 states | **2.5e-16** of the peak flow rate (7.21 mL/s) | 1e-8 |
| inflow rate against the prescribed waveform | 2.76 % (the P1 interpolant of the profile on the inlet mesh) | 4 % |
| last cycle against the one before, worst over the cycle | artery **0.000 %**, sac 0.000 % (cycle 2 against 1: 1.8 % and 20.9 %) | 0.1 % |

The mass balance holds to rounding because the pressure test functions sum to one: the discrete $\int\nabla\!\cdot\mathbf u$
vanishes with the constrained walls and the inlet, whatever the stabilisation adds. The 5 % in the profile is the
first-order accuracy of P1 across about four elements per radius. The sac, which has the longest memory, needs two cycles; the third repeats the second.

## Wall shear stress on the dome

The wall shear is $\mu\,\partial_n\mathbf u$ without its normal part. It is assembled as a weak term on the wall tags and divided
by the lumped facet areas, which is the $L^2$ projection of the traction onto the P1 nodes:

```python
def wall_shear(tag):
    """Wall shear stress in Pa on a wall: the traction mu (grad u) n of the no-slip wall without its normal part."""
    ub, vb, X, n = boundary(tag)
    tw = MU * dot(jno.np.jacobian(ub, X), n)  # (mm/s) / mm = 1/s
    return tw - dot(tw, n) * n, vb
```

The velocity gradient of a P1 field is constant in the cell next to the wall, so the wall shear is first-order
accurate. In the straight part of the artery, the computed value is **0.94 times** the exact Womersley wall shear
(median over the cycle, 0.51 to 1.03 from phase to phase). On the dome, over the last cycle:

- the area-averaged shear stress stays between **0.01 and 0.07 Pa**, with its maximum at $t/T=0.27$;
- the time-averaged shear is 0.02 Pa on average over the dome (77 mm²), between 0.01 and 0.33 Pa among nodes, the
  highest values at the rim of the neck where the jet enters;
- the oscillatory shear index, averaged over the dome, is 0.037: the shear keeps its direction through the cycle.

Low and slowly varying shear on the dome is the picture of a sac in which blood stays: the mean Poiseuille shear of the parent
artery, $4\mu U/R$, is 1.75 Pa, the dome sees about a hundredth of that. These are values of this idealised geometry and mesh, not a risk estimate.

## The vortex in the sac

The pulse sends a jet across the neck and rolls it up into a single vortex that fills the sac (the animation). Over
the last cycle, on the nodes inside the sphere:

- the mean speed goes from 0.8 to **7.3 mm/s**, 3 % of the mean velocity in the artery, with the peak at $t/T=0.27$,
  just after the peak inflow;
- the root-mean-square vorticity (the lumped projection of $\nabla\times\mathbf u$) goes from 5 to **55 s⁻¹**, peak at
  $t/T=0.22$, and falls to a tenth of that in late diastole, when the vortex has slowed to a creep, is pushed aside by the slight flow reversal and a second small eddy appears at the neck;
- the $y$ component of the vorticity, the rotation in the mid-plane, has a sac mean from −1.2 to +8.5 s⁻¹: a
  single dominant sense of rotation, set up at systole and kept through the cycle.

## Scope

- **Rigid wall, Newtonian blood.** No fluid–structure coupling and no shear-thinning; both change the wall shear.
- **One idealised geometry** and a representative waveform, not a patient; a gently curved parent artery would move the impact point of the jet.
- **P1 wall shear**, one value per cell, first-order accurate (0.94 of the exact value in the straight part).
  Refining the mesh near the wall is the cheap way to improve it.
- **Zero-traction outflow** is fine here because the reversal is weak. A strongly reversing flow needs a stabilised
  outflow, which is not part of this tutorial.
- The stabilisation parameter $\tau$ carries the step, so it assumes the fixed time grid of `domain(time=...)`.
- The velocity at the inlet is imposed on the P1 mesh, so the delivered flow differs from the waveform by 2.8 %.

## Full script

??? example "The whole script"

    ```python
    --8<-- "tutorials/fluids/pulsatile_aneurysm_3d.py:code"
    ```
