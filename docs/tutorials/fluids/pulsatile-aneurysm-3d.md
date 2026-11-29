# Pulsatile blood flow through an artery with a saccular aneurysm

<span class="tutorial-tag">FEM</span> [:material-download: `pulsatile_aneurysm_3d.py`](pulsatile_aneurysm_3d.py){ .tutorial-download download="pulsatile_aneurysm_3d.py" }

Blood pulses through a 4 mm artery, 75 beats a minute, past a **saccular aneurysm**: a spherical pouch on the side
of the vessel, joined to it by a short neck. Each beat throws a jet across the neck and spins up a slow vortex in
the sac. Clinicians care about the **wall shear stress** on the dome, because blood that barely moves there is
where trouble starts.

![Speed on the mid-plane of an artery with a saccular aneurysm over one cardiac cycle, in blue-green on a logarithmic scale, with in-plane streamlines: the pulse enters the neck, a large vortex forms in the sac and spirals slowly until the next beat. A small curve at the upper right marks the phase of the inflow.](pulsatile_aneurysm_3d.gif)

The animation is one cardiac cycle: the speed on the mid-plane on a logarithmic scale (the sac moves about a
hundred times slower than the artery), with streamlines. Below, the speed at peak systole and the wall shear
averaged over the cycle on the neck and dome:

![Two views of the artery with the aneurysm: above, speed on the mid-plane at peak systole on the logarithmic scale; below, the wall shear stress averaged over the cycle on the neck and dome, in yellow to red, with the parent artery pale. The wall shear is lowest in the upper half of the sac and highest at the neck.](pulsatile_aneurysm_3d.png)

## The problem

Incompressible Navier–Stokes for a Newtonian fluid, no slip on the rigid wall, zero traction at the outlet:

$$\partial_t\mathbf u + (\mathbf u\!\cdot\!\nabla)\mathbf u - \nu\Delta\mathbf u + \nabla p = 0,\qquad \nabla\!\cdot\mathbf u = 0 .$$

At the inlet the flow rate pulses as $Q(t)=Q_\text{mean}\,(1+\operatorname{Re}\sum_{k=1}^{3}A_k e^{ik\omega t})$ and
the velocity is the **Womersley profile**: the Poiseuille parabola plus, for each harmonic,

$$f_k(s)=\frac{1-J_0(\zeta_k\sqrt s)/J_0(\zeta_k)}{1-2J_1(\zeta_k)/(\zeta_k J_0(\zeta_k))},\qquad \zeta_k=i^{3/2}\alpha\sqrt k,\quad s=(r/R)^2,$$

with the Womersley number $\alpha=R\sqrt{\omega/\nu}=3.08$: a profile flatter than a parabola that lags the pressure.
The quantity of interest is the wall shear $\tau_w=\mu\,\partial_n\mathbf u$ without its normal part.

## The jNO code

**The geometry** is three solids fused with `|`: the artery, the neck and the sac.

```python
artery = (
    jno.shape.cylinder(0, 0, 0, 0, 0, L_IN + L_OUT, R, size=H_ARTERY)
    | jno.shape.cylinder(0, 0, L_IN, X_SAC, 0, 0, R_NECK, size=H_SAC)
    | jno.shape.sphere(X_SAC, 0, L_IN, R_SAC, size=H_SAC)
)
```

**The scheme** is equal-order P1/P1 with SUPG/PSPG stabilisation, marched with BDF2. The stabilisation is the
residual of the momentum equation, weighted by a $\tau$ built from the cell metric, all written in the weak form:

```python
G = d.cell_metric
tau = jno.lag(((2 / dt) ** 2 + dot(u, dot(G, u)) + C_I * NU**2 * ddot(G, G)) ** -0.5)
r_m = adv(u, u) - NU * jno.np.laplacian(u, [x, y, z]) + grad(p)
momentum = dot(ddt(u), v) + dot(adv(u, u), v) + NU * ddot(grad(u), grad(v)) - p * div(v) + tau * dot(adv(v, u), r_m)
continuity = -q * div(u) - tau * dot(grad(q), r_m)
```

**The pulsing inflow** is an ordinary Dirichlet term that depends on position and time. $J_0$ enters as its power
series in $s$, evaluated by Horner's rule on the inlet variables:

```python
s = (xi**2 + yi**2) / R**2
horner = lambda c: reduce(lambda acc, ck: acc * s + ck, c[::-1])
beat = sum(
    horner(series(h).real) * jno.np.cos(h * OMEGA * ti) - horner(series(h).imag) * jno.np.sin(h * OMEGA * ti)
    for h in HARMONICS
)
...
u(xi, yi, zi, ti)[2] - UMEAN * (2 * (1 - s) + beat),
```

**The wall shear** is a weak term on the wall, the traction $\mu(\nabla\mathbf u)\,\mathbf n$ with its normal part removed:

```python
ub, vb, X, n = boundary(tag)
tw = MU * dot(jno.np.jacobian(ub, X), n)
return tw - dot(tw, n) * n, vb
```

## Result

Three cardiac cycles from rest; the last one is the result. The script asserts:

| check | result |
|---|---|
| axial velocity in the straight inlet against the exact Womersley solution (`scipy.special.jv`), eight phases | 5.1 % of the peak |
| mass, $\max\lvert Q_\text{in}-Q_\text{out}\rvert$ over all states | 2.5e-16 of the peak flow |
| last cycle against the one before | 0.000 % |

The dome sees a wall shear of about 0.02 Pa averaged over the cycle, a hundredth of the parent artery's 1.75 Pa:
the blood in the sac turns slowly in one vortex and stays.

## Full script

??? example "The whole script"

    ```python
    --8<-- "tutorials/fluids/pulsatile_aneurysm_3d.py:code"
    ```
