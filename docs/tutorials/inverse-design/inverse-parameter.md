# Recover unknown coefficients with a PINN

<span class="tutorial-tag">PINN</span> [:material-download: `inverse_parameter.py`](inverse_parameter.py){ .tutorial-download download="inverse_parameter.py" }

This example is an inverse problem rather than a field solve: it learns three unknown scalar coefficients
$a, b, c$ of $a\sin\pi x + b\cos\pi x + c\,x(1-x)$ from a synthetic field generated at $a=3.14$, $b=-2.71$,
$c=42$. The coefficients are trainable objects of the graph, and the misfit between the model and the data
is the only loss.

![An animation over 30 000 iterations. Left: the three coefficients, each divided by its true value, against the iteration on a log axis: b and a rise towards 1, a overshoots to about three times its value and returns, c creeps up and then jumps to 1 near ten thousand iterations. Right: the fitted field settling onto the dashed data curve.](inverse_parameter.gif)

## Step 1: treat parameters as learnable objects

Instead of only training a neural field, the script creates scalar parameter models that take part in the
optimisation, each with its own optimiser. The data is the same expression evaluated at the true
coefficients, so `field(a, b, c) - field(*truth)` is the residual:

```python
field = lambda a, b, c: a * jno.np.sin(π * x) + b * jno.np.cos(π * x) + c * x * (1 - x)

k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
a = jno.np.parameter((1,), key=k1, name="a").optimizer(optax.adam(1e-2))
b = jno.np.parameter((1,), key=k2, name="b").optimizer(optax.adam(1e-2))
c = jno.np.parameter((1,), key=k3, name="c").optimizer(optax.adam(1e-2))
```

## Step 2: solve in chunks and keep the path

The optimisation target is an algebraic constraint rather than a spatial PDE. `crux.solve(n)` continues
from where the previous call stopped, with the optimiser state kept, so the 30 000 iterations can be run
as about 90 chunks of growing length and the coefficients read after each one, which gives the animation:

```python
crux = jno.core([(field(a, b, c) - field(*truth)).mse])
steps = np.diff(np.unique(np.geomspace(1, 30_000, 100).astype(int)), prepend=0)  # 30 000 iterations in chunks
path = [np.ravel(crux.eval([a, b, c]))]
for n in steps:
    crux.solve(int(n), log=False)
    path.append(np.ravel(crux.eval([a, b, c])))
```

## Result

The optimiser recovers all three coefficients to a relative error of at most $4\times10^{-5}$ —
$a=3.140$, $b=-2.710$, $c=42.000$ — and the fitted field lies on top of the data. Run as one call of
30 000 iterations the result is the same to the digits printed ($a$ to $4.138\times10^{-5}$ against
$4.141\times10^{-5}$ chunked; the last digits differ by the order in which floats are summed). The run
takes about two seconds on a CPU.

The path in the animation is the interesting part. The three basis functions $\sin\pi x$, $\cos\pi x$ and
$x(1-x)$ are close to linearly dependent on $[0,1]$, so the misfit has a long, shallow valley: $a$ and $b$
run up together, $a$ overshoots to about three times its true value while $c$ stays low, and only after
roughly $10^4$ iterations does the valley lead $c$ to its value and $a$ back to its own.

## What to notice

- jNO can optimize more than neural fields.
- Inverse problems often reuse the same core workflow with different residual definitions.
- This example is a good template for coefficient discovery and calibration.

## Going further

For field identification (recovering a spatially-varying `k(x,y)` rather than a scalar), see the **[Inverse Problems](../../methods/inverse-problems.md)** guide, which covers:

- `field.regularize(...)` — smooth, TV, positivity and bounded penalties on identified fields
- `Model.constrain(transform)` — hard parameter constraints via paramax reparameterization
- `jno.domain.from_array` — attaching sparse sensor observations without file I/O

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/inverse-design/inverse_parameter.py:code"
    ```
