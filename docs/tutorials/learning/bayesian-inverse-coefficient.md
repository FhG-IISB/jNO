# Bayesian inverse PINN: a coefficient with its uncertainty

<span class="tutorial-tag">Bayesian</span> [:material-download: `bayesian_inverse_coefficient.py`](bayesian_inverse_coefficient.py){ .tutorial-download download="bayesian_inverse_coefficient.py" }

A field is measured at a few noisy sensors, and the reaction coefficient of the equation behind it is unknown. The
answer is not one number but a posterior: a value and an honest credible interval.

![Left: noisy sensor observations of the field, the true sin(πx) and the neural surrogate fitted to them. Middle: the four NUTS chains of the reaction coefficient k, the shaded 90% credible band and the true k = 2 dashed. Right: the posterior of k as a histogram of all chain samples, on the same vertical axis.](bayesian_inverse_coefficient.png)

Left: the sensors and the fitted surrogate. Middle: four NUTS chains of $k$ with the 90 % band and the truth.
Right: the posterior.

## The problem

A steady reaction–diffusion equation on the unit line with a known forcing and an unknown coefficient $k$:

$$-\lambda u''(x) + k\,u(x) = f(x),\qquad u(0)=u(1)=0,$$

with sensor data $u^\text{obs}=\sin\pi x+\text{noise}$ and the true $k=2$. The posterior is
$p(k\mid u^\text{obs})\propto\exp\!\big(-\lVert(-\lambda u''+ku-f)/\sigma\rVert^2/2\big)$, following the B-PINN of
Yang, Meng & Karniadakis (2021).

## The jNO code

The recipe has two stages. First a neural surrogate is fitted to the sensors. Then `u_net.freeze()` turns it into a
fixed forward map, and NUTS samples the single scalar $k$ through the physics residual. A fixed target is what makes
the sampler's adaptation well-defined:

```python
u_net.freeze()
k = jno.np.parameter((1,), name="k").initialize(jax.nn.initializers.constant(1.0))
k.bayesian(blackjax.nuts, step_size=1e-2, warmup=300, keep=600, num_chains=4, init_jitter=0.5)

u = (u_net(x) * x * (1 - x)).scalar.bind(x=x)
jno.core([((-LAMBDA * u.xx + k * u - f) / SIGMA_PHYS).mse]).solve(900)  # -λ u'' + k u - f = 0
```

`.bayesian(...)` attaches a blackjax sampler to the parameter, and `crux.solve` runs it. The samples are
`k.posterior_samples`, shape `(num_chains, keep, 1)`; four chains make R-hat meaningful.

## Result

| | |
|---|---|
| posterior of $k$ | $1.948\pm0.048$ |
| 90 % credible interval | $[1.867,\ 2.026]$, contains the true 2 |
| R-hat, ESS | 1.002, 440 |
| surrogate against $\sin\pi x$ | rel. $L^2$ $1.6\times10^{-2}$ |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/bayesian_inverse_coefficient.py:code"
    ```
