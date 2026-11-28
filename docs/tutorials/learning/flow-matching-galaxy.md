# Flow matching: a spiral galaxy from noise

<span class="tutorial-tag">generative</span> [:material-download: `flow_matching_galaxy.py`](flow_matching_galaxy.py){ .tutorial-download download="flow_matching_galaxy.py" }

Train a generative model by **conditional flow matching**, then sample from it by marching the trained network as an ODE. The whole training objective is one `.mse` term, and sampling is one call to `Model.flow`.

The target is a two-arm spiral galaxy: a bright Gaussian core and two logarithmic arms, $r=R_0e^{B\varphi}$, whose
density falls off outward and whose scatter grows with the radius. It fails *loudly* in two independent ways: a collapsed
velocity loses the arms (the angle no longer winds with the radius) and a mode-dropping one empties an arm.

Method: Lipman et al., ["Flow Matching for Generative Modeling"](https://arxiv.org/abs/2210.02747), ICLR 2023 — §3, the conditional objective.

![6000 samples, drawn from a Gaussian at t = 0, flowing along the trained velocity field into a two-arm spiral galaxy at t = 1; the faint grey dots are the training data.](flow_matching_galaxy.gif)

Every dot is one sample at that instant of the march, a frame per second Heun step (60 of the 120): the animation is the `save=True` output of `v.flow` drawn as it is, nothing is interpolated between steps.

## The idea

Flow matching learns a **velocity field** $v_\theta(x, t)$ whose flow carries a simple prior $p_0$ to the data $p_1$. Training never integrates anything: for a straight path between a prior draw $x_0$ and a data point $x_1$,

$$x_t = (1-t)\,x_0 + t\,x_1, \qquad \frac{dx_t}{dt} = x_1 - x_0,$$

the target velocity is *constant along the path*, so the loss is a plain regression of the network onto $x_1 - x_0$. Sampling is where the ODE appears.

## Step 1: The target, the data and the probability path

The galaxy is 16 384 points: a position $\varphi\in[0,9.5]$ along an arm (a Beta(1, 1.3) draw, so the density falls
off outward), the arm's radius $r=R_0e^{B\varphi}$ with $R_0=0.12$, $B=0.35$, the angle $\varphi$ plus $\pi$ for the second arm, a scatter
$0.04+0.06\,r$ that thickens the arms outward, and 20 % of the points replaced by a Gaussian core of width 0.28:

```python
# Two logarithmic arms r = R0 exp(B phi), phi in [0, PHI] (the angle along the arm, density falling outward),
# a thicker scatter outward, and a bright Gaussian core.
rng = np.random.default_rng(0)
R0, B, PHI = 0.12, 0.35, 9.5
phi = PHI * rng.beta(1.0, 1.3, N)  # the position along the arm
r = R0 * np.exp(B * phi)
theta = phi + np.pi * rng.integers(0, 2, N)  # arm 0 or arm 1
arms = np.stack([np.cos(theta), np.sin(theta)], -1) * r[:, None] + (0.04 + 0.06 * r)[:, None] * rng.normal(size=(N, D))
core = 0.28 * rng.normal(size=(N, D))
data = np.where((rng.random(N) < 0.2)[:, None], core, arms).astype(np.float32)
```

The data enter `jno` as a point cloud, and the probability path is written as the formula it is:

```python
domain = jno.domain.from_array({"data": data})
d0, d1, _ = domain.variable("data")
x1 = jno.np.concatenate([d0, d1])  # the data sample

# The probability path as the formula it is. `like=` takes the draw's shape from the expression, so the prior
# tracks solve(points=...); a shape written down by hand would go stale and fail by broadcasting.
x0 = jno.noise.gaussian(std=1.0, like=x1)  # prior draw
t = jno.noise.uniform(low=0.0, high=1.0, like=d0)  # path time, one per point
x_t = (1 - t) * x0 + t * x1  # the linear (optimal-transport) path
target = x1 - x0  # its velocity, constant along the path
```

`like=` takes the draw's shape from the referenced expression rather than a number written down. That matters here: the next step sub-samples the point axis, and a literal shape would go stale and fail by *broadcasting* rather than by raising — silently turning the residual into an outer product. `like=x1` tracks it automatically.

Note `x0` and `t` are two **independent** draws. That independence is the whole objective: if they were correlated, the loss would fall toward zero and the samples would diverge.

## Step 2: The velocity network

```python
v = jno.nn(foundax.mlp(D + 1, output_dim=D, hidden_dims=256, num_layers=4, activation=jax.nn.swish, key=KEY))
v.optimizer(optax.adam(3e-3))
```

The network is called **state first, time second** — `v(x, t)` — which is the convention `Model.flow` marches with.

## Step 3: Train

```python
crux = jno.core([(v(x_t, t) - target).mse])  # the whole objective
stats = crux.solve(epochs=EPOCHS, points=POINTS)
```

That is the entire training objective. Note there is **no domain argument** — the loss collocates nothing, it is a fit over a dataset.

`POINTS = 2048` (with `EPOCHS = 12000`) mini-batches the **collocation-point axis**. A `from_array` dataset has exactly one sample, so `batchsize` has nothing to draw from here; `points=` is the axis that exists. See [`batchsize` and `points`](../../ml/running.md#mini-batching-batchsize-and-points-are-different-axes).

## Step 4: Sample by marching the ODE

```python
z = jax.random.normal(jax.random.PRNGKey(1), (6000, D))
path = np.asarray(v.flow(z, time=(0.0, 1.0, 121), save=True))  # (121, 6000, D)
samples = path[-1]
```

`v.flow` integrates $dx/dt = v(x,t)$ with Heun's method. A **concrete** `x0` marches eagerly and returns the array, as here. A **symbolic** one returns a node that composes back into a `jno.core([...])` term list — which is what makes a PDE residual *on generated samples* expressible, and what lets a gradient reach an optimisable latent through the whole march.

`save=True` returns the trajectory rather than the endpoint; `time=` takes the grid points, so a decreasing grid marches backwards and maps data to its latent.

## Result

Measured on this run (12 000 epochs of 2048 points: 172 s with the sampling, on four CPU cores):

| | |
|---|---|
| final CFM loss | **0.957** |
| samples within 0.4 rad of an arm | **0.71** (data: 0.76; a uniform angle would give 0.25) |
| largest gap between the radial densities of samples and data (8 bins to $r=4$) | **0.058** |

The check is two statistics of the generated points against the same statistics of the data. A galaxy that lost its arms would
have a uniform angle at every radius (25 % within 0.4 rad of an arm); one that empties an arm would lose half of the fraction on the arms.
The angle of a sample is compared with the arm law $\theta=\ln(r/R_0)/B$ modulo $\pi$, and the radial density with that of
the data:

```python
# Check: the angle of a sample against the arm law theta = ln(r / R0) / B (mod pi), and the radial density.
def off_arm(p):
    r, theta = np.linalg.norm(p, axis=-1), np.arctan2(p[:, 1], p[:, 0])
    sel = (r > 0.5) & (r < 3.0)  # outside the core, inside the outer cut-off
    off = (theta - np.log(r / R0) / B)[sel] % np.pi
    return np.minimum(off, np.pi - off)  # distance to the nearest arm in angle, rad


on_arm = np.mean(off_arm(samples) < 0.4)  # a uniform angle would give 0.4 * 2 / pi = 25 %
on_arm_data = np.mean(off_arm(data) < 0.4)
hist = lambda p: np.histogram(np.linalg.norm(p, axis=-1), bins=8, range=(0, 4), density=True)[0]
radial_gap = np.abs(hist(samples) - hist(data)).max()
print(f"samples within 0.4 rad of an arm: {on_arm:.2f}   (data: {on_arm_data:.2f}, uniform angle: 0.25)")
print(f"max radial-density gap, samples against data: {radial_gap:.3f}")
assert on_arm > 0.85 * on_arm_data and radial_gap < 0.1
```

**The loss is supposed to plateau around O(1).** Conditional flow matching has an *irreducible* loss: given $x_t$ and $t$ you cannot recover which $(x_0, x_1)$ pair produced them, so the regression target is genuinely stochastic. A loss near zero here is a **bug signal**, not convergence — it means the prior draw and the path time have stopped being independent, which looks like excellent training and produces samples that diverge to infinity.

## What to notice

- **The objective is one term.** No sampler loop, no noise schedule object, no separate training script — the probability path is written as the formula it is, and `jno.core` compiles it.
- **`points=` is the right axis for a dataset.** Asking for `batchsize` larger than the sample count now raises and names `solve(points=N)`; it used to sample with replacement and evaluate duplicate copies of the same full point set at N times the cost, returning the full-batch loss with nothing said.
- **Training and sampling share one code path.** The eager march and the symbolic node both route through the same `march_velocity`, so `freeze` / `lora` / `dtype` apply identically and the two agree exactly, not approximately.
- **Accuracy is the step count.** Heun is fixed-step and second order — two network evaluations per step, error falling 4× per halving. There is no adaptive control and no error estimate.

## Limitations

Heun's method, fixed step, explicit. **No log-density** — that needs the divergence of $v$ with respect to the *state*, which `jno.np.divergence` (defined over coordinate `Variable`s) does not provide, so likelihood-based training and exact density evaluation are out of reach for now. Dropout must be off, since the march passes no PRNG key. Reverse mode stores every step, so a march *inside* a training loss costs its step count in both compute and activation memory — `core.solve(checkpoint_gradients=True)` trades roughly 30 % compute back for the memory.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/flow_matching_galaxy.py:code"
    ```
