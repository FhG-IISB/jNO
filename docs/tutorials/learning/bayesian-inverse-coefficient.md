# Bayesian inverse PINN: a coefficient with its uncertainty

<span class="tutorial-tag">Bayesian</span> [:material-download: `bayesian_inverse_coefficient.py`](bayesian_inverse_coefficient.py){ .tutorial-download download="bayesian_inverse_coefficient.py" }

**Inverse uncertainty quantification.**  A steady reaction–diffusion system
`-λ u''(x) + k u(x) = f(x)` on the unit line with a **known** forcing `f` and an
**unknown** reaction coefficient `k`.  We observe the field `u` at noisy sensors
and want the *posterior* over `k` — a value **and** an honest credible interval,
not just a point estimate.

![Left: noisy sensor observations of the field, the true sin(πx) and the neural surrogate fitted to them. Middle: the four NUTS chains of the reaction coefficient k, the shaded 90% credible band and the true k = 2 dashed. Right: the posterior of k as a histogram of all chain samples, on the same vertical axis.](bayesian_inverse_coefficient.png)

The figure shows the posterior itself: the four chains (middle) wander in one band around the posterior mean, the histogram (right) is the density they sample, and the truth sits inside the shaded 90 % interval. The numbers below summarise those same samples.

## The two-stage recipe

Sampling the full ~1 000-weight network posterior on a stiff PINN loss is hard to
calibrate.  The robust pattern samples only the *tractable* unknown instead:

1. **Fit a neural surrogate** `u_net` to the noisy sensor data with optax
   (deterministic).  Hard `u·x·(1-x)` factors impose the `u(0)=u(1)=0` BCs.
2. **`u_net.freeze()`** turns the surrogate into a *fixed* forward map, so NUTS
   samples a well-defined, **fixed-target** posterior over the single scalar `k`
   through the physics residual `-λ u'' + k u - f`.  A fixed target is what makes
   window adaptation well-defined and the posterior cheap and cleanly calibrated.

```python
u_net.freeze()
k = jno.np.parameter((1,), name="k").initialize(jax.nn.initializers.constant(1.0))
k.bayesian(blackjax.nuts, step_size=1e-2, warmup=300, keep=600, num_chains=4, init_jitter=0.5)

u = (u_net(x) * x * (1 - x)).scalar.bind(x=x)
jno.core([((-LAMBDA * u.xx + k * u - f) / SIGMA_PHYS).mse]).solve(900)  # -λ u'' + k u - f = 0
```

`num_chains=4` makes R-hat meaningful, and `init_jitter` spreads the starting points so it is not optimistic. The posterior samples are then `k.posterior_samples`, shape `(num_chains, keep, 1)`.

## What to notice

- **The credible interval covers the truth.**  `k = 1.948 ± 0.048`, 90% CI
  `[1.867, 2.026]`, which contains the true `k = 2` — with `R-hat = 1.002` and
  `ESS ≈ 440` across four chains confirming the chains mixed (the surrogate itself fits `sin(πx)` to rel-L2 `1.6e-2`).
- **`SIGMA_PHYS` budgets for *model* error, not just observation noise.**  A
  differentiated neural surrogate carries a small `u''` bias; setting the physics
  likelihood scale to cover it is what keeps the posterior honest (truth inside
  the interval) rather than over-confident.
- **Read the chain, not a point estimate.**  A narrow interval away from the truth
  would signal an over-tight `SIGMA_PHYS` or a poor surrogate; a very wide interval
  means the data and physics simply don't pin `k` down.

## Reference

Yang, L., Meng, X., & Karniadakis, G. E. (2021).  *B-PINNs: Bayesian
physics-informed neural networks for forward and inverse PDE problems with noisy
data.*  Journal of Computational Physics, 425, 109913.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/bayesian_inverse_coefficient.py:code"
    ```
