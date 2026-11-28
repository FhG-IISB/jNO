# Recover a diffusivity field through a finite-element solve

<span class="tutorial-tag">FEM</span> [:material-download: `inverse_diffusivity_field.py`](inverse_diffusivity_field.py){ .tutorial-download download="inverse_diffusivity_field.py" }

A plate conducts heat with diffusivity $k(x)$ in $-\nabla\!\cdot(k\nabla u)=f$, and somewhere inside it a
more conductive material is hidden: here it spells "jNO". Only the temperature $u$ can be measured. The
whole field $k(x)$, one value per mesh node, is recovered from those measurements by **differentiating
the finite-element solve end to end**: the FEM flavour of parameter-field identification, the problem
behind thermal and electrical impedance tomography.

![An animation over 1500 Adam steps. Top: the hidden diffusivity, the letters jNO at 2.5 on a plate at 1 (cividis). Bottom: the recovered nodal field on the same colour scale, starting uniform at 1; the letters appear within the first two hundred steps and sharpen until their strokes and the hole of the O are clear.](inverse_diffusivity_field.gif)

## Three experiments, one unknown field

One measurement does not see the whole plate: where the temperature gradient vanishes, $k$ has no
effect on $u$ and cannot be recovered. So the plate is measured three times, with a heat source inside it
and with a temperature difference imposed left to right and bottom to top. The forward problem is
written once, as a function of the coefficient and of the experiment:

```python
def forward(k, f, g):
    return jno.fem([k * dot(grad(u), grad(v)) - f * v, u(*b) - g], quad_degree=3).solve(linear=jno.solve.lu())
```

The data are the same three solves at the hidden field, frozen. The hidden field is written with signed
distances to the strokes of the letters, smoothed over a width of $0.01$:

```python
experiments = [(10.0, 0.0), (0.0, xb / 2), (0.0, yb)]  # (source f, boundary value g)
k_true = jno.np.parameter(v).initialize(letters).freeze()
data = [(f, g, jnp.asarray(forward(k_true, f, g))) for f, g in experiments]  # the measurements
```

## A field parameter and a total-variation prior

`jno.np.parameter(v)` is a trainable P1 field, one value per node. The loss is the misfit of all three
experiments, each scaled by its own spread, plus a total-variation prior: it penalises $\int|\nabla k|$, so
it keeps sharp edges where an $H^1$ prior would blur them. Running 10 steps at a time between reads of the
field gives the animation; `crux.solve` continues from the optimiser state of the previous call:

```python
k = jno.np.parameter(v, name="k").initialize(jax.nn.initializers.constant(1.0)).optimizer(optax.adam(2e-2))
misfit = sum(((forward(k, f, g) - u_obs) / jnp.std(u_obs)).mse for f, g, u_obs in data)
crux = jno.core([misfit, 2e-4 * k.regularize("tv", eps=1e-3).mean])
path = [np.ravel(crux.eval([k]))]
for _ in range(150):  # 1500 Adam steps, with a snapshot every 10 for the animation
    crux.solve(10, log=False)
    path.append(np.ravel(crux.eval([k])))
```

## What to notice

- `fem.solve()` is a node of the graph, so the gradient of the misfit reaches every node of $k$ through
  all three solves; nothing is derived by hand.
- Three experiments, one parameter: each `forward(k, ...)` builds its own solve on the same unknown field.
- `k.regularize(...)` takes `h1seminorm`, `tv`, `nonneg` or `bounded`. An $H^1$ prior penalises gradients
  quadratically and so smooths jumps away; total variation penalises them linearly and lets a sharp edge
  stand, which is what letters need.

## Result

On a mesh of size $0.0125$ (15,001 nodes) the hidden field is recovered to relative $L^2$ error
$4.7\times10^{-2}$, with values from 0.90 to 2.50 against the true 1 to 2.5; the run takes about 45 minutes on the
GPU. The letters are legible after about 200 steps; the rest of the run sharpens the strokes and
opens the hole of the O. The faint lines in the background are the prior and the data balancing where
the measurements say least, near the corners.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/inverse-design/inverse_diffusivity_field.py:code"
    ```
