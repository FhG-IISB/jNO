# Electro-osmosis: charged walls drive a flow that turns back over oppositely charged patches

<span class="tutorial-tag">FEM</span> [:material-download: `electro_osmotic_flow.py`](electro_osmotic_flow.py){ .tutorial-download download="electro_osmotic_flow.py" }

Fill a channel with salt water and its walls pick up a charge; the water answers with a thin cloud of opposite ions,
the electric double layer. Apply an electric field along the channel and the field pulls the cloud, the cloud drags
the water, and the channel flows with no pump. When the bottom wall's charge changes sign from patch to patch, the
flow has to turn back over the patches, in recirculation cells.

![Electro-osmotic flow in a channel 4.4 widths long whose bottom wall has two positively charged patches, in two panels over 0.35 time units. Above, the computed space charge of the ions from -4 (purple) to 4 (green): thin layers of positive charge on the negative wall, negative charge over the two positive patches. Below, the computed speed from 0 to 2.5 (viridis) with white streamlines: as the applied field is switched on, a fast stream along the top wall and two counter-rotating recirculation cells above the positive patches spin up.](electro_osmotic_flow.gif)

Top: the space charge $(c_+-c_-)/2$. Bottom: the speed with streamlines. The field is switched on around $t=0.15$.

## The problem

Ions of a 1:1 salt (Nernst–Planck), the potential (Poisson) and the fluid (Stokes), nondimensional, with the Debye
length 5 % of the channel width and $\mathrm{Pe}=0.25$:

$$\varepsilon^2\nabla^2\varphi=-\tfrac12(c_+-c_-),\qquad
\partial_t c_\pm+\mathrm{Pe}\,\mathbf u\!\cdot\!\nabla c_\pm=\nabla\!\cdot\!\big(\nabla c_\pm\pm c_\pm\nabla\varphi\big),\qquad
-\nabla^2\mathbf u+\nabla p=-\frac{c_+-c_-}{2\varepsilon^2}\,\nabla\varphi,\quad\nabla\!\cdot\mathbf u=0 .$$

The walls carry a surface charge $\sigma=2\varepsilon\sinh(\zeta/2)$ for a zeta potential $\zeta=-2\,kT/e$; on the bottom
wall it alternates sign every 0.8. Two classical results check a straight channel: the Gouy–Chapman layer
$\tanh(\varphi/4)=\tanh(\zeta/4)e^{-y/\varepsilon}$, and the Helmholtz–Smoluchowski plug flow $u=-\zeta E$ in these units.

## The jNO code

The Coulomb force is a thousand times the flow it drives, and almost all of it balances the osmotic pressure. The
identity $(c_+-c_-)\nabla\varphi=-\nabla(c_++c_-)+\big[(\nabla c_++c_+\nabla\varphi)+(\nabla c_--c_-\nabla\varphi)\big]$
moves the gradient into the pressure, and the ions' net flux, which vanishes in equilibrium, drives the flow. Four
equations and their conditions are one `jno.fem`:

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

The wall charge is a boundary term of Poisson's equation that flips sign smoothly from patch to patch:

```python
charge = lambda sign: 2 * EPS * jno.np.sinh(ZETA * sign / 2)
inside = lambda xs: jno.np.minimum(jno.np.maximum(xs, END), END + PATCHES * PITCH) - END
flip = lambda xs: jno.np.tanh(SHARP * jno.np.cos(np.pi * inside(xs) / PITCH))
sigma_bottom = charge(flip(bottom[0]) if patterned else 1.0)
```

## Result

| check | computed | reference |
|---|---|---|
| straight channel: potential across the layer | within 0.5 % of $\zeta$ | Gouy–Chapman |
| straight channel: centre velocity | 1.9895 | $-\zeta E=2.0126$ (ratio 0.989) |
| patterned channel: flow rate through 25 sections | 1.131, spread below 0.05 % | constant |
| patterned channel: smallest $u$ | −0.58 | the flow reverses |

The patterned channel has 257,130 unknowns. A stream of speed up to 2.03 runs along the negative top wall; over each
positive patch the water runs backwards and closes into a cell.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/electro_osmotic_flow.py:code"
    ```
