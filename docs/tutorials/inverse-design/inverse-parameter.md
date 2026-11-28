# Recover unknown coefficients with a PINN

<span class="tutorial-tag">PINN</span> [:material-download: `inverse_parameter.py`](inverse_parameter.py){ .tutorial-download download="inverse_parameter.py" }

This example is an inverse problem rather than a field solve: it learns unknown scalar coefficients from residual constraints.

![Left: bar chart of recovered vs true coefficients a=3.14, b=-2.71, c=42.00; right: the fitted field a sin + b cos + c x(1-x) overlaid exactly on the target data across x in [0,1].](inverse_parameter.png)

## Problem setup

The script introduces trainable scalar parameters and fits them so synthetic constraints are satisfied.

## Step 1: treat parameters as learnable objects

Instead of only training a neural field, the script creates scalar parameter models that participate in optimization.

```python
A_true, B_true, C_true = 3.14, -2.71, 42.0

domain = jno.Path(0.0, 0.0).line_to(1.0, 0.0).curve(size=0.01).domain()
x, _ = domain.variable("interior")

target = A_true * jno.np.sin(π * x) + B_true * jno.np.cos(π * x) + C_true * x * (1 - x)

k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
a = jno.np.parameter((1,), key=k1, name="a")
b = jno.np.parameter((1,), key=k2, name="b")
c = jno.np.parameter((1,), key=k3, name="c")
```

## Step 2: build residuals from data relationships

The optimization target is a set of algebraic or residual constraints rather than a spatial PDE field.

```python
residual = (a * jno.np.sin(π * x) + b * jno.np.cos(π * x) + c * x * (1 - x)) - target

for net in [a, b, c]:
    net.optimizer(optax.adam(1e-2))
```

## Step 3: solve and inspect the learned coefficients

After optimization, the identified parameters are printed from the trained model set.

```python
crux    = jno.core([residual.mse])
history = crux.solve(30000)

_a, _b, _c = crux.eval([a, b, c])
print(f"Recovered parameters: a={_a[0]:.3f}, b={_b[0]:.3f}, c={_c[0]:.3f}")
```

## Result

The optimiser recovers all three coefficients to essentially machine precision — $a=3.140$, $b=-2.710$, $c=42.000$ (rel-$L^2$ of $\sim10^{-6}$ each) — and the resulting field lies on top of the target data (right).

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
