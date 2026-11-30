# Bayesian PINN in 2-D: where the data say little, the posterior says so

<span class="tutorial-tag">Bayesian</span> [:material-download: `bayesian_poisson_source_2d.py`](bayesian_poisson_source_2d.py){ .tutorial-download download="bayesian_poisson_source_2d.py" }

An unknown heat source warms a square plate, and a field is measured at only 14 noisy sensors, all in the left
half. What is the source, and how sure can we be? The posterior standard deviation is a map: small where the
sensors are, large where they are not.

![Two rows of three panels on the unit square. Top, the field u: the true field in cividis with the 14 sensors as white dots in the left half, the posterior mean, and the posterior standard deviation in magma, near zero around the sensors and large (about 0.2) along the right edge. Bottom, the source f: the truth with the sensors, the posterior mean, which recovers the strong red source at the lower left and the blue one at the upper left but is nearly zero on the right, and the posterior standard deviation, small around the sensors and large on the right.](bayesian_poisson_source_2d.png)

Top: the field $u$; bottom: the source $f$. In each row the truth with the sensors, the posterior mean and the
posterior standard deviation.

## The problem

Poisson's equation on the unit square with an unknown source made of 16 Gaussian bumps on a $4\times4$ grid:

$$-\Delta u = f = \sum_{k=1}^{16} c_k\,\varphi_k,\qquad u=0\ \text{on}\ \partial\Omega,\qquad c\sim\mathcal N(0, I),$$

$$p(c\mid u^\text{obs}) \propto \exp\!\Big(-\tfrac{1}{2\sigma^2}\sum_{m=1}^{14}\big(u(\mathbf x_m;c)-u^\text{obs}_m\big)^2\Big)\,\mathcal N(c;0,I) .$$

The truth is one draw from the prior, solved by finite elements on its own mesh, with noise $\sigma=0.01$.

## The jNO code

**Learn the physics once.** One network $\mathbb R^2\to\mathbb R^{16}$ is trained on the PDE residual alone so that
output $k$ solves $-\Delta u_k=\varphi_k$. The problem is linear, so $u=\sum_k c_k u_k$ for any $c$:

```python
--8<-- "tutorials/learning/bayesian_poisson_source_2d.py:surrogate"
```

**Freeze it and sample the coefficients.** NUTS samples $c$ against the sensors, with `likelihood_scale` turning the
mean squared residual into the Gaussian log-likelihood and `priors.gaussian(sigma=1)` the prior:

```python
--8<-- "tutorials/learning/bayesian_poisson_source_2d.py:sample"
```

**The posterior everywhere.** `crux.eval` sees that the expression depends on the sampled parameter and maps it over
the chain, so $u$ and $f$ come back for every sample at every node:

```python
--8<-- "tutorials/learning/bayesian_poisson_source_2d.py:check"
```

## Result

| check | result |
|---|---|
| mean posterior std of $u$, left half / right half | 0.024 / 0.102 (prior: 0.31) |
| 95 % band contains the true $u$ / $f$ | 93.4 % / 100 % of the nodes |
| NUTS against the exact Gaussian posterior: means / std | differ by at most 0.026 / agree to three digits |

On the right, where there are no sensors, the posterior mean of $f$ stays close to the prior mean, zero, and its
spread is large: the data do not say what the source is there, and the posterior says so.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/bayesian_poisson_source_2d.py:code"
    ```
