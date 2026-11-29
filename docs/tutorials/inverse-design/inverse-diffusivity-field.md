# Recover a diffusivity field through a finite-element solve

<span class="tutorial-tag">FEM</span> [:material-download: `inverse_diffusivity_field.py`](inverse_diffusivity_field.py){ .tutorial-download download="inverse_diffusivity_field.py" }

Somewhere inside a plate a more conductive material is hidden; here it spells "jNO". Only the temperature can be
measured. The whole conductivity field, one value per mesh node, is recovered by differentiating the
finite-element solve end to end: the problem behind thermal and electrical impedance tomography.

![An animation over 1500 Adam steps. Top: the hidden diffusivity, the letters jNO at 2.5 on a plate at 1 (cividis). Bottom: the recovered nodal field on the same colour scale, starting uniform at 1; the letters appear within the first two hundred steps and sharpen until their strokes and the hole of the O are clear.](inverse_diffusivity_field.gif)

Top: the hidden field. Bottom: the estimate, starting uniform at 1.

## The problem

The plate obeys $-\nabla\!\cdot(k\nabla u)=f$. Where the temperature gradient vanishes, $k$ has no effect on $u$,
so the plate is measured three times: with an internal heat source, and with a temperature difference imposed left
to right and bottom to top. The estimate minimises the misfit of all three plus a total-variation prior, which keeps
sharp edges:

$$\min_k\ \sum_{e=1}^{3}\frac{\lVert u_e(k)-u_e^\text{obs}\rVert^2}{\operatorname{std}(u_e^\text{obs})^2} + \alpha\int_\Omega\lvert\nabla k\rvert\,dA .$$

## The jNO code

The forward problem is written once, as a function of the coefficient and the experiment:

```python
def forward(k, f, g):
    return jno.fem([k * dot(grad(u), grad(v)) - f * v, u(*b) - g], quad_degree=3).solve(linear=jno.solve.lu())
```

`jno.np.parameter(v)` is a trainable P1 field, one value per node. `fem.solve()` is a node of the graph, so the
gradient of the misfit reaches every node of $k$ through all three solves:

```python
k = jno.np.parameter(v, name="k").initialize(jax.nn.initializers.constant(1.0)).optimizer(optax.adam(2e-2))
misfit = sum(((forward(k, f, g) - u_obs) / jnp.std(u_obs)).mse for f, g, u_obs in data)
crux = jno.core([misfit, 2e-4 * k.regularize("tv", eps=1e-3).mean])
for _ in range(150):  # 1500 Adam steps, with a snapshot every 10 for the animation
    crux.solve(10, log=False)
```

## Result

On a mesh of size $0.0125$ (15,001 nodes) the field is recovered to rel. $L^2$ error $4.7\times10^{-2}$, with values
from 0.90 to 2.50 against the true 1 to 2.5. The letters are legible after about 200 steps.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/inverse-design/inverse_diffusivity_field.py:code"
    ```
