# Flow matching of turbulence: sampling vorticity fields

<span class="tutorial-tag">generative</span> [:material-download: `flow_matching_turbulence.py`](flow_matching_turbulence.py){ .tutorial-download download="flow_matching_turbulence.py" }

A generative model trained on snapshots of 2-D decaying turbulence draws new ones. The training fields come from
`jno.spectral`, one solver run per field; the model is a U-Net velocity field trained by conditional flow matching,
as in the [galaxy tutorial](flow-matching-galaxy.md). Are the new fields real turbulence, or copies?

![Two samples side by side, each starting at t = 0 as Gaussian noise (a fine speckle in light purple and green) and ending at t = 1 as a smooth vorticity field of rounded vortices and thin filaments, purple for negative and green for positive vorticity.](flow_matching_turbulence.gif)

Two draws of the Gaussian prior carried along the learned velocity, from noise to vorticity, on one colour scale.

## The problem

The data are vorticity fields $\omega(x,y)$ on a periodic $64\times64$ grid at the late time $t=8$, each from its own
random initial field:

$$\partial_t \omega + \mathbf u\cdot\nabla\omega = \nu\Delta\omega, \qquad \Delta\psi = -\omega, \qquad \nu = 10^{-3} .$$

The model learns a velocity $v_\theta(x,t)$ that carries $\mathcal N(0,I)$ to the distribution of these fields, by
regressing onto the straight-path velocity $x_1-x_0$ at $x_t=(1-t)x_0+tx_1$.

## The jNO code

**The data** are one `jno.spectral` solve per field, saved only at $t=0$ and $t=T$:

```python
def vorticity_at_T(w0):  # vorticity at t = T, shape (N, N)
    (wf, _) = jno.spectral(
        [
            w.t + psi.y * w.x - psi.x * w.y - NU * (w.xx + w.yy),
            psi.xx + psi.yy + w,
            psi.mean,
            W(x0, y0) - jnp.asarray(w0.reshape(-1, 1)),
            *[U(*lo) - U(*hi) for U in (W, Psi) for lo, hi in (((xl, yl), (xr, yr)), ((xb, yb), (xt, yt)))],
        ]
    ).solve(time=jno.solve.etdrk4(), save_ts=np.array([0.0, T]))
    return np.asarray(wf)[-1].reshape(N, N)
```

Each training field is stored with its seven mirrored and rotated copies: the equations are invariant under the
symmetries of the square (a mirror image has the opposite vorticity).

**The probability path** is written as formulas, with one field per domain row:

```python
rows = len(data) * jno.shape.rect(0.0, 0.0, 1.0, 1.0).structured(n=3).domain()
rows.variable("interior")
rows.variable("w", data)
x1 = rows.variable("w")
x0_, t_ = jno.noise.gaussian(std=1.0, like=x1), jno.noise.uniform(0.0, 1.0, ndim=1)
x_t = (1 - t_) * x0_ + t_ * x1
```

**The velocity** is a U-Net with circular padding, which sees the flow time as one more constant channel:

```python
v = jno.nn(Velocity(foundax.unet2d(in_channels=2, out_channels=1, depth=4, wf=5, padding_mode="circular", key=KEY)))
v.optimizer(optax.chain(optax.clip_by_global_norm(1.0), optax.adam(optax.cosine_decay_schedule(1e-3, EPOCHS, 0.01))))
stats = jno.core([(v(x_t, t_) - (x1 - x0_)).mse]).solve(epochs=EPOCHS, batchsize=BATCH)
```

Sampling marches Gaussian noise along it with `v.flow(z, time=(0.0, 1.0, 101))`.

## Result

![Top row: five held-out solver vorticity fields. Bottom row: five generated fields. Both are purple and green blobs and filaments on one symmetric colour scale; the generated ones have more short streaks.](flow_matching_turbulence.png)

Top: held-out solver fields. Bottom: generated fields. Against 128 held-out solver fields:

| check | result |
|---|---|
| energy spectrum $E(k)$, $k=1\ldots21$: largest factor | 0.164 decades (two solver sets: 0.019) |
| vorticity histogram: total-variation distance | 0.018 |
| box-mean vorticity of any sample | 0.039 $\omega_\mathrm{rms}$ |
| cosine similarity to the nearest training field (all shifts and symmetries) | median 0.34 (held-out solver fields: 0.37) |

![Left: isotropic energy spectrum E(k) on log-log axes for the training solver fields, the held-out solver fields (the two coincide) and the generated fields; the generated one sits slightly above them for k from 5 to 20. Right: histogram of the vorticity in units of its rms on a log axis, generated against held out; the generated tails are a little heavier.](flow_matching_turbulence_statistics.png)

The spectrum is right at the large scales and a little too energetic at $k\gtrsim5$, where the generated fields have
streaks; the histogram tails are slightly too heavy. A generated field is no closer to a training field than a fresh
solver field is, so the model does not copy its training set.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/flow_matching_turbulence.py:code"
    ```
