# Inverse corrosion: how much copper is gone?

<span class="tutorial-tag">PEEC</span> [:material-download: `inverse_corrosion.py`](inverse_corrosion.py){ .tutorial-download download="inverse_corrosion.py" }

A copper busbar has corroded over a known stretch, and the only thing you can measure is its resistance between
the two ends. How much metal is gone? The forward model, `jno.peec`, is differentiable end to end, so the
gradient of the measured resistance with respect to the unknown comes out of the same solve.

![An animation over 250 Adam iterations. The copper left along a 24 mm busbar, cell by cell: the recovered profile (orange, filled) starts with 20 % lost in the corroded stretch from 9 to 15 mm and sinks onto the dashed true profile, 35 % left there.](inverse_corrosion.gif)

The copper left in each lattice cell along the bar: the estimate (filled) sinks onto the true profile (dashed).

## The problem

The bar's conductivity is $\sigma_\text{Cu}(1-\ell\,\chi(x))$, with $\chi$ the indicator of the corroded stretch
and $\ell$ the unknown fraction lost. Given the measured DC resistance $R_\text{meas}$, find $\ell$ from

$$\min_\ell\ \left(\frac{R(\ell)-R_\text{meas}}{R_\text{meas}}\right)^2 .$$

The measurement is synthetic: the same model at $\ell=0.65$, so the answer can be checked.

## The jNO code

The unknown sits where a conductivity always sits, in the material of the problem. The solve's `R` then depends
on a trainable parameter, so it is a node of the graph and the objective is written like any other jNO objective:

```python
loss = jno.np.parameter((1,), name="loss").initialize(jax.nn.initializers.constant(0.2)).optimizer(optax.adam(0.03))
residual = ((busbar(CU * (1.0 - loss * corroded)).solve().R - R_measured) / R_measured) ** 2
```

`jno.core` runs the optimiser; two iterations per call, read after each, give the animation:

```python
crux = jno.core([residual])
for _ in range(125):
    crux.solve(2, log=False)
```

The same code with a parameter per cell becomes a design problem: a density $\rho=\tfrac12(1+\tanh\theta)$, bounded
in $(0,1)$, minimising the resistance:

```python
theta = jno.np.parameter((int(corroded.size),), name="theta").initialize(jax.nn.initializers.constant(0.0))
theta.optimizer(optax.adam(0.2))
rho = 0.5 * (1.0 + jno.np.tanh(theta))  # in (0, 1): minimising R cannot beat solid copper
design = (busbar(CU * rho**3).solve().R * 1e6).name("R")
crux = jno.core([design])
```

## Result

| | |
|---|---|
| healthy $R$ | 125.000 µΩ |
| measured $R$ | 189.039 µΩ |
| objective | 8.594e-02 → 7.1e-14 |
| recovered $\ell$ | 0.6500 against 0.65 (error 1.8e-07) |

The design run brings $R$ from 1000 µΩ to 129.1 µΩ in 40 iterations, approaching the 125 µΩ of solid copper.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/inverse-design/inverse_corrosion.py:code"
    ```
