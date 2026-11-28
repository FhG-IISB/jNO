# A Fourier neural operator trained on solution data

<span class="tutorial-tag">operator</span> [:material-download: `fno_poisson_2d.py`](fno_poisson_2d.py){ .tutorial-download download="fno_poisson_2d.py" }

Train a Fourier Neural Operator to learn the Poisson solution operator from a precomputed dataset of `(f, u)` pairs. **Data-driven** — no PDE residual is computed at training time; the network is supervised on solution targets.

![Top row: the FNO's own output for three held-out forcings on the unit square. Bottom row: the exact solutions of the same problems. One signed colour scale for all six panels.](fno_poisson_2d.png)

The forcings are held out: drawn from another seed than the training set. The fields are the grid cells the operator works on (64 by 64), bilinearly interpolated for display; the bottom row is the closed-form solution on the same cells.

## Problem setup

Solve `−∇²u = f` on `[0,1]²` with `u = 0` on the boundary. The forcing `f` is sampled from a truncated sinusoidal basis (`generate_poisson_data` in `poisson_data.py`, shipped alongside the tutorial script); the analytic solution `u` is computed in closed form on the same basis.

## Step 1: generate the dataset

```python
forcing, solution = generate_poisson_data(SAMPLES, GRID, n_modes=5, alpha=1.5, seed=42)
d = build_domain_from_arrays(forcing, solution, GRID)
f, u_data = d.variable("_f"), d.variable("_u")
```

`forcing` and `solution` are `(256, 64, 64, 1)` arrays (`SAMPLES = 256`, `GRID = 64`). The domain attaches them as named tensors so the symbolic expression can reference them directly.

## Step 2: the FNO architecture

```python
net = jno.nn(
    foundax.fno2d(
        in_features=1,
        hidden_channels=16,
        n_modes=6,
        d_vars=1,
        n_layers=2,
        n_steps=1,
        d_model=(GRID, GRID),
        norm="layer",
        linear_conv=True,
        key=KEY,
    )
)
net.optimizer(
    optax.chain(
        optax.clip_by_global_norm(1e-3),
        optax.adamw(optax.cosine_decay_schedule(5e-4, EPOCHS, alpha=1e-7 / 5e-4), weight_decay=1e-6),
    )
)
```

Each FNO layer lifts the input to a hidden channel, transforms to Fourier space, mixes the lowest-`n_modes` coefficients via a learnable linear map, transforms back, combines with a residual conv, and normalises. The spectral mixing is what makes FNO efficient on smooth solutions of elliptic PDEs.

## Step 3: supervised loss and solve

```python
crux = jno.core([(u_data - net(f)).mse])
crux.solve(epochs=EPOCHS, batchsize=32)
```

The loss is a pure supervised MSE between the network's prediction `net(f)` and the ground-truth solution `u_data` (`EPOCHS = 600`). No `.d(x)`, no `.integrate()`, no `.mse` on a residual — it's a regression problem.

## Result

On eight held-out forcings drawn from an unseen RNG seed, the trained FNO reproduces the ground-truth Poisson solutions to a mean rel-$L^2 = 0.0995$ (per sample `0.043 0.093 0.193 0.097 0.061 0.091 0.180 0.039`). The six panels above are three of them: the operator's own output on data it never trained on, and the exact solution beside it. Training on 256 samples on the $64 \times 64$ grid takes under three minutes on the CPU.

## What to notice

- **Data-driven, not physics-driven.** FNO's strength is that it generalises to new forcing functions *without retraining* — once the operator is learnt, evaluating `u(f_new)` for any in-distribution `f_new` is a single forward pass.
- **Spectral mixing is a strong prior** for elliptic / parabolic PDEs whose solutions are smooth in Fourier space. For problems with sharp gradients or discontinuities, the spectral cutoff (`n_modes=6` here) becomes the dominant approximation error.
- **Resolution independence** in principle — the same FNO trained at `GRID=64` can be evaluated at higher resolutions without architecture changes, because Fourier modes are mesh-agnostic. In practice the modes per axis (`n_modes`) needs to be matched to the target resolution.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/fno_poisson_2d.py:code"
    ```
