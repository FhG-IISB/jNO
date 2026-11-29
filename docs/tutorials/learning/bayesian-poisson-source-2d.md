# Bayesian PINN in 2-D: where the data say little, the posterior says so

<span class="tutorial-tag">Bayesian</span> [:material-download: `bayesian_poisson_source_2d.py`](bayesian_poisson_source_2d.py){ .tutorial-download download="bayesian_poisson_source_2d.py" }

**Inverse uncertainty quantification in two dimensions.** On the unit square, $-\Delta u = f$ with $u = 0$ on the boundary and an **unknown source** $f = \sum_{k=1}^{16} c_k\,\varphi_k$, a sum of 16 Gaussian bumps $\varphi_k$ on a $4\times4$ grid. We observe $u$ at only **14 noisy sensors, all in the left half** of the square, and want the posterior of the 16 coefficients $c_k$, and through them of $u$ and $f$ everywhere: a value **and** how sure we are.

![Two rows of three panels on the unit square. Top, the field u: the true field in cividis with the 14 sensors as white dots in the left half, the posterior mean, and the posterior standard deviation in magma, near zero around the sensors and large (about 0.2) along the right edge. Bottom, the source f: the truth with the sensors, the posterior mean, which recovers the strong red source at the lower left and the blue one at the upper left but is nearly zero on the right, and the posterior standard deviation, small around the sensors and large on the right.](bayesian_poisson_source_2d.png)

Left of each row, the truth with the sensor positions; middle, the posterior mean (on the truth's colour scale); right, the posterior standard deviation. The posterior is the 2000 NUTS samples (4 chains of 500) pushed through the model, so mean and standard deviation of $u$ and $f$ at every node are sample statistics.

## The recipe

1. **Learn the physics once.** One network $\mathbb R^2\to\mathbb R^{16}$ is trained on the PDE residual alone so that output $k$ solves $-\Delta u_k = \varphi_k$ (no solution data). Because the problem is linear, $u = \sum_k c_k u_k$ for any $c$.
2. **Freeze it and sample the coefficients.** `net.freeze()` makes a fixed forward map; NUTS samples $c$ against the 14 sensor readings with a standard-normal prior. A fixed target is what makes the sampler well-defined and the posterior calibrated.

## The truth and the data

The truth is one draw $c^*$ from the prior, solved by finite elements on its own mesh (so the data do not come from the network: no inverse crime). The sensors read that solution, interpolated, plus noise of $0.01$:

```python
--8<-- "tutorials/learning/bayesian_poisson_source_2d.py:truth"
```

## Step 1: the physics-informed basis

The domain is a point cloud with two tags, the collocation points and the sensors. Each of the 16 loss terms is the residual of one output:

```python
--8<-- "tutorials/learning/bayesian_poisson_source_2d.py:surrogate"
```

## Step 2: NUTS on the coefficients

`likelihood_scale = M / 2` turns the mean of the squared, noise-scaled residuals over the $M$ sensors into the sum of a Gaussian log-likelihood; `priors.gaussian(sigma=1)` is the prior. Four chains from over-dispersed starts make R-hat meaningful:

```python
--8<-- "tutorials/learning/bayesian_poisson_source_2d.py:sample"
```

The sensor readings enter as `d.variable("u_obs", ...)` with a leading axis of 1, which jNO broadcasts over the batch axis like the network's output `(1, M, 1)`; an array of shape `(M, 1)` would silently broadcast against it into an `M x M` residual.

## Step 3: the posterior everywhere

`crux.eval` sees that the expression depends on the sampled parameter and maps it over the chain, so $u$ and $f$ come back for every sample at every node:

```python
--8<-- "tutorials/learning/bayesian_poisson_source_2d.py:check"
```

## The calibration check

```python
--8<-- "tutorials/learning/bayesian_poisson_source_2d.py:reference"
```

The checks are plain numpy and stay separate from the method: how often the truth falls inside the 95 % band, and the closed-form Gaussian posterior of this linear-Gaussian problem as a test of the sampler.

## Result

- **The spread says where the data are.** The mean posterior standard deviation of $u$ is $0.024$ in the left half, where the sensors are, and $0.102$ in the right half, 4.3 times larger; the prior standard deviation is $0.31$. The source is the same story: small spread near the sensors, large on the right, where the posterior mean is close to zero, the prior mean, and the truth is not recovered (bottom row).
- **The 95 % band is honest.** It holds the true $u$ at $93.4\,\%$ of the nodes and the true $f$ at $100\,\%$ (the nodes are strongly correlated, so these are not independent trials; the assertion asks for $85\,\%$ to $100\,\%$). The $f$ band is conservative because most of $f$ is prior-dominated.
- **The sampler is right.** Compared with the exact Gaussian posterior computed from the same network, the NUTS means differ by at most $0.026$ and the standard deviations agree to three digits; no divergent transitions, mean acceptance $0.93$.
Total run time about 10 minutes on a CPU, most of it the 16-output physics-informed network; the sampling takes seconds.

## What to notice

- A posterior standard deviation is a map: the same sampler that returns a number for a scalar returns a field here, and its shape follows the sensors and the physics (the field $u$ is smoother than $f$, so its uncertainty is smoother and lower).
- The two stages are what keep this calibrated: a moving surrogate would make the target change under the sampler (see [the overview](bayesian-pinns.md)).
- The truth was drawn from the prior, so the model is correct and the band should cover about 95 %; a truth outside the model class (a source the 16 bumps cannot express) would show up as under-coverage near the sensors, which is the diagnostic to look for in real data.

## Reference

Yang, L., Meng, X., & Karniadakis, G. E. (2021). *B-PINNs: Bayesian physics-informed neural networks for forward and inverse PDE problems with noisy data.* Journal of Computational Physics, 425, 109913.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/bayesian_poisson_source_2d.py:code"
    ```
