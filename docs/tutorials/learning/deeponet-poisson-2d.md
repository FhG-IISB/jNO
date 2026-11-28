# DeepONet on a parametric Poisson family

<span class="tutorial-tag">operator</span> [:material-download: `deeponet_poisson_2d.py`](deeponet_poisson_2d.py){ .tutorial-download download="deeponet_poisson_2d.py" }

Train a DeepONet to solve a 1-parameter family of Poisson problems via PDE-residual learning. The network sees no ground-truth solutions — only the physics — and learns the operator `k → u(·)` for the entire range `k ∈ [0.5, 1.5]`.

![Top row: the DeepONet's own output for three held-out coefficients k = 0.7, 1.234 and 1.4 while it trains, epoch 0 to 2000. Bottom row: the finite-element reference for the same k. One colour scale for all six panels.](deeponet_poisson_2d.gif)

The network is evaluated on a mesh five times finer than the one it was trained on, so the fields are smooth, and the reference is a finite-element solve on that same fine mesh (`k Δu + 1 = 0` is `-Δw = 1` with `u = w / k`, so one solve gives every `k`). The animation is the same training run in chunks of 20 epochs.

## Problem setup

```text
k Δu + 1 = 0   on [0, 2] × [0, 1],   u = 0 on ∂Ω,   k ~ U(0.5, 1.5)
```

50 random `k` values are sampled at the start of training; the solver replicates the spatial mesh across all 50 samples and computes the residual for every `(k, x, y)` triple in one forward pass.

## Step 1: a parametric domain

Multiplying a domain by an integer `B` replicates it across `B` independent samples. This is the operator-learning pattern:

```python
d = N_SAMPLES * jno.shape.rect(0, 0, 2, 1, size=0.05).domain()  # one mesh, replicated per sample
x, y, _ = d.variable("interior")
k = d.variable("k", jax.random.uniform(KEY, (N_SAMPLES, 1, 1), minval=0.5, maxval=1.5))  # one k per sample
```

`k_values` has one scalar `k` per sample; attaching it as a tensor variable on the domain makes it accessible inside the symbolic expression.

## Step 2: the DeepONet

The branch input is the scalar `k` (a "function evaluated at one sensor"); the trunk input is the query coordinate `(x, y)`. The output is the dot product of the two encoded vectors:

```python
net = jno.nn(
    foundax.deeponet(n_sensors=1, coord_dim=2, basis_functions=32, hidden_dim=128, activation=jax.numpy.tanh, key=KEY)
)
net.optimizer(optax.adam(optax.cosine_decay_schedule(1e-3, EPOCHS, alpha=1e-2)))
```

## Step 3: hard boundary conditions and the PDE residual

```python
u = (net(k, jno.np.concat([x, y], axis=-1)) * x * (2 - x) * y * (1 - y)).scalar.bind(x=x, y=y)  # u = 0 on the boundary
crux = jno.core([(k * (u.xx + u.yy) + 1.0).mse])
```

The multiplicative ansatz `x(2-x)y(1-y)` vanishes on all four edges and enforces the homogeneous Dirichlet BC for **every** sample, so the boundary doesn't need a loss term. The residual `k Δu + 1` is the constraint handed to `jno.core`.

## Step 4: solve

```python
crux.solve(epochs=EPOCHS, batchsize=32)
```

`batchsize=32` means each gradient step uses 32 of the 50 parametric samples — a stochastic minibatch in `k`-space.

## Step 5: held-out coefficients

The check is on `k = 0.7, 1.234, 1.4`, none of them drawn during training. A second, finer domain carries the three values; the trained network is evaluated there with the same ansatz, and a finite-element solve of `-Δw = 1` gives the reference (`u = w / k`):

```python
K_TEST = (0.7, 1.234, 1.4)
td = len(K_TEST) * jno.shape.rect(0, 0, 2, 1, size=0.01).domain()
xt, yt, _ = td.variable("interior")
kt = td.variable("k", np.array(K_TEST, dtype=np.float32).reshape(-1, 1, 1))
u_net = net(kt, jno.np.concat([xt, yt], axis=-1)) * xt * (2 - xt) * yt * (1 - yt)
pred = np.asarray(crux.eval([u_net], domain=td)).reshape(len(K_TEST), -1)

r = jno.shape.rect(0, 0, 2, 1, size=0.01).domain()
xr, yr, _ = r.variable("interior", split=True)
xb, yb, _ = r.variable("boundary", split=True)
w = r.unknown()
v = w.test()
grad = lambda q: jno.np.jacobian(q, [xr, yr])
fem = jno.fem([jno.np.inner(grad(w), grad(v)) - v, w(xb, yb) - 0.0], quad_degree=3)
ref = np.asarray(fem.solve(linear=jno.solve.lu())).ravel() / np.array(K_TEST)[:, None]
```

The direct solver is chosen because the default Jacobi-preconditioned BiCGStab does not reach its tolerance on this fine float32 system.

## Result

![The three held-out coefficients after training: the DeepONet's output (top) and the finite-element reference (bottom), same colour scale.](deeponet_poisson_2d.png)

The trained operator's own output reproduces the finite-element reference to rel-$L^2 = 0.0144$, $0.0079$ and $0.0073$ at $k = 0.7$, $1.234$ and $1.4$ (the error is largest at the small-$k$ end, where the solution is largest). The DeepONet has learned the entire `k → u(·)` map from the PDE residual alone — no ground-truth solution was ever supplied. Training takes about a minute on a GPU; the figure run also repeats it in chunks of 20 epochs for the animation and ends at the same errors.

## What to notice

- **One network, one training run, 50 PDE solutions.** After convergence, `crux.eval` on a domain carrying any `k` returns the solution field without any retraining.
- **Branch/trunk factorisation** is the operator-learning interpretation of "separation of variables in parameter space". It's cheap to scale (the trunk is the same for all samples), which makes DeepONet much faster than training one PINN per `k`.
- **Pure PDE-residual training.** No solution data is supplied — the network learns from physics alone. Compare with the [FNO](fno-poisson-2d.md) tutorials, which use a precomputed `(f, u)` dataset.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/deeponet_poisson_2d.py:code"
    ```
