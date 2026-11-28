# Electro-osmosis: charged walls drive a flow that turns back over oppositely charged patches

<span class="tutorial-tag">FEM</span> [:material-download: `electro_osmotic_flow.py`](electro_osmotic_flow.py){ .tutorial-download download="electro_osmotic_flow.py" }

Fill a channel with salt water and its glass walls pick up a charge; the water answers with a thin cloud of
opposite ions, the **electric double layer**, a few nanometres thick. Apply an electric field along the channel and
the field pulls on the cloud, the cloud drags the water with it, and the whole channel flows with no pump: this is
**electro-osmosis**. Four fields feed each other: the **ions** $c_\pm$ of a symmetric 1:1 salt (Nernst-Planck), the
**potential** $\varphi$ (Poisson, with the ions' space charge), and the **fluid** $(\mathbf u,p)$ (Stokes, pushed by
the force on the space charge). Nondimensional, with lengths in channel widths, potentials in $kT/e$,
concentrations in the bulk value and velocity in $\varepsilon\varphi_T^2/(\mu H)$,

$$\varepsilon^2\nabla^2\varphi=-\tfrac12(c_+-c_-),\qquad
\partial_t c_\pm+\mathrm{Pe}\,\mathbf u\!\cdot\!\nabla c_\pm=\nabla\!\cdot\!\big(\nabla c_\pm\pm c_\pm\nabla\varphi\big),\qquad
-\nabla^2\mathbf u+\nabla p=-\frac{c_+-c_-}{2\varepsilon^2}\,\nabla\varphi,\quad\nabla\!\cdot\mathbf u=0.$$

The **Debye length is 5 % of the channel width** ($\varepsilon=0.05$: 3 nm in a channel 60 nm wide, a 10 mM salt),
$\mathrm{Pe}=0.25$ as for water, and the walls' charge corresponds to a zeta potential of $-2\,kT/e$ ($-51$ mV).
That alone would give a plug flow. To make the flow interesting the **bottom wall's charge changes sign from patch
to patch**: a stretch 3.2 long in which the zeta potential alternates every 0.8 ($-2,+2,-2,+2,-2$), between two straight ends where both
walls are negative. Over the two positive patches the wall pushes the water backwards while the negative top wall pushes
it forwards, so the flow has to turn over, in recirculation cells.

![Electro-osmotic flow in a channel 4.4 widths long whose bottom wall has two positively charged patches, in two panels over 0.35 time units. Above, the computed space charge of the ions from -4 (purple) to 4 (green): thin layers of positive charge on the negative wall, negative charge over the two positive patches. Below, the computed speed from 0 to 2.5 (viridis) with white streamlines: as the applied field is switched on, a fast stream along the top wall and two counter-rotating recirculation cells above the positive patches spin up.](electro_osmotic_flow.gif)

*The computed space charge $\rho_e=(c_+-c_-)/2$ (green-purple) and the speed $|\mathbf u|$ with streamlines (viridis),
each on its own fixed scale. The field is switched on around $t=0.15$ and the cells spin up as it comes on. The
streamlines are traced through the computed velocity, interpolated linearly onto a grid, from the same seeds in every frame.*

## The walls carry charge, not a potential

The potential is not prescribed on the walls: they carry the surface charge that, for a single wall, gives the
zeta potential through Gouy-Chapman. It is a boundary term of Poisson's equation, with $\sigma=2\varepsilon\sinh(\zeta/2)$
per wall, and on the bottom wall it flips sign smoothly from patch to patch. The two end faces are reservoirs: there
the ions and the potential are the equilibrium layers plus the applied potential drop, switched on in time
(`on`), so that the double layers form first and the field comes afterwards:

```python
charge = lambda sign: 2 * EPS * jno.np.sinh(ZETA * sign / 2)
inside = lambda xs: jno.np.minimum(jno.np.maximum(xs, END), END + PATCHES * PITCH) - END
flip = lambda xs: jno.np.tanh(SHARP * jno.np.cos(np.pi * inside(xs) / PITCH))
sigma_bottom = charge(flip(bottom[0]) if patterned else 1.0)
on = lambda ts: 0.5 * (1 + jno.np.tanh((ts - T_ON) / T_RAMP))  # the applied potential drop, switched on
```

## The coupling is the term list

Four equations and their conditions in one `jno.fem`, so that every step solves ions, potential, velocity and
pressure together by Newton on a direct tangent: the ions enter the force, the velocity advects the ions, the
potential steers both. The velocity is P2 and the pressure P1 (Taylor-Hood), the rest P1.

One rewrite keeps the Stokes equation usable. The Coulomb force is a thousand times larger than the flow it
drives ($1/2\varepsilon^2=200$ times a potential gradient of order 50 in the layer), and almost all of it is balanced
by the osmotic pressure. The identity
$(c_+-c_-)\nabla\varphi=-\nabla(c_++c_-)+\big[(\nabla c_++c_+\nabla\varphi)+(\nabla c_--c_-\nabla\varphi)\big]$
splits the force exactly into that gradient, which goes into the pressure ($p$ is the pressure with the osmotic part
removed), and the ions' net flux, which vanishes in equilibrium and is all that drives the flow. It is an identity, not an
approximation, and it is what `force` is:

```python
flux = lambda c, sign: grad(c) + sign * c * grad(phi)  # diffusion and migration in the potential
force = flux(cp, +1) + flux(cm, -1)  # = (cp - cm) grad(phi) + grad(cp + cm): the Coulomb force and the osmotic pressure
nernst_planck = lambda c, sign, w: c.bind(x=x, y=y, t=t).t * w + PE * dot(u, grad(c)) * w + dot(flux(c, sign), grad(w))
fem = jno.fem(
    [
        EPS**2 * dot(grad(phi), grad(psi)) - 0.5 * (cp - cm) * psi,  # eps^2 lap(phi) = -(cp - cm) / 2
        -sigma_bottom * psi.bind(x=bottom[0], y=bottom[1], t=bottom[2]),  # the walls' surface charge
        -charge(1.0) * psi.bind(x=top[0], y=top[1], t=top[2]),
        nernst_planck(cp, +1, q),  # cp_t + Pe u.grad(cp) = div(grad(cp) + cp grad(phi))
        nernst_planck(cm, -1, r),  # cm_t + Pe u.grad(cm) = div(grad(cm) - cm grad(phi))
        ddot(grad(u), grad(v)) - p * div(v) + dot(force, v) / (2 * EPS**2),  # Stokes
        -s * div(u),
        u(*bottom) - (0.0, 0.0),  # no slip
        u(*top) - (0.0, 0.0),
        # ... reservoirs at both ends in equilibrium with the potential drop, and the uniform electrolyte at rest at t = 0
    ]
)
```

The mesh is graded to 0.014 at the walls (3.6 cells per Debye length) and 0.06 in the bulk.

## The checks

The same function also solves a **straight channel** (both walls uniformly charged, 2 widths long), and its
mid-section is compared with the two classical results:

```python
at = lambda nodes, f, px, py: LinearNDInterpolator(nodes, f)(px, py)
ys = np.linspace(0.0, 0.5, 101)
err_gc = abs(at(xy_r, pot_r[-1], 1.0, ys) - bulk(ys, np)).max() / abs(ZETA)  # mid-length, from the wall to the centre
e_bulk = at(xy_r, pot_r[-1], 0.5, 0.5) - at(xy_r, pot_r[-1], 1.5, 0.5)  # the bulk field
u_c, u_hs = at(xu_r, vel_r[-1, :, 0], 1.0, 0.5), -ZETA * e_bulk  # u = -eps zeta E / mu is -zeta E in these units
assert err_gc < 0.02 and abs(u_c / u_hs - 1) < 0.03  # the layer within 2 % of zeta, the plug flow within 3 %
```

**Gouy-Chapman.** The potential across the layer, $\tanh(\varphi/4)=\tanh(\zeta/4)e^{-y/\varepsilon}$, is matched by the
computed potential to **0.5 %** of $\zeta$ along the half width, and the wall potential comes out as $-1.990$
instead of $-2$. **Helmholtz-Smoluchowski.** Far from the wall the water moves as a plug at
$u=-\varepsilon\zeta E/\mu$, which in these units is $-\zeta E$: with the bulk field $E=1.0063$ the prediction is
$2.0126$ and the computed centre velocity is $1.9895$ (a ratio of 0.989). The remaining percent is what the finite
layer and $\mathrm{Pe}=0.25$ do, and is not removed by a finer mesh. On the patterned channel the same solve
conserves mass: the flow rate through 25 cross-sections is 1.131 with a spread of below 0.05 %, and the flow reverses
(down to $u=-0.58$).

```python
assert np.ptp(rate) < 0.03 * rate.mean() and vel[-1, :, 0].min() < -0.1  # mass conserved; flow turns back
```

## What it produces

The patterned channel has 257,130 DOFs on 21,540 nodes, 64 steps of 0.00625 (the Debye time is $\varepsilon^2=0.0025$);
the straight reference has 74,170 DOFs. Both together take about **14 minutes** on two CPU cores (a sparse direct solve of the
coupled system, four to five seconds per step on the small mesh, about ten on the large one). The flow is a stream of
speed up to 2.03 along the negative top wall; over each positive patch the water at the bottom wall runs backwards
(down to $u=-0.58$) and closes into a recirculation cell. The space charge reaches 2.03Q at the wall, against
$\sinh 2=3.63$ for the Gouy-Chapman layer. In the first few steps, while the layers form from a uniform salt, the
velocity is large and wild; the animation starts after that.

## What this model is not

- **Fixed charge, ideal electrolyte.** The wall charge is prescribed (no charge regulation), the ions are point
  charges (no finite size, no steric or Stern layer) and the permittivity and viscosity are constants, so the
  layers are the dilute Gouy-Chapman ones; at $\zeta=-2\,kT/e$ that is a good picture, at 10 times that it is not.
- **Two dimensions, one wall pattern.** The channel is two-dimensional; the patches are stripes across it.
- **The ends are reservoirs in equilibrium.** The ions and the potential are prescribed there, and a faint spurious
  flow (about a tenth of the main speed) hugs the two end corners where the prescribed layer meets the wall.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/electro_osmotic_flow.py:code"
    ```
