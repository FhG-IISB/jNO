# A Fourier neural operator trained on solution data

<span class="tutorial-tag">operator</span> [:material-download: `fno_poisson_2d.py`](fno_poisson_2d.py){ .tutorial-download download="fno_poisson_2d.py" }

A Fourier neural operator learns the map from a forcing to the solution of Poisson's equation, from a dataset of
examples. Once trained, a new forcing gives its solution in one forward pass.

![Top row: the FNO's own output for three held-out forcings on the unit square. Bottom row: the exact solutions of the same problems. One signed colour scale for all six panels.](fno_poisson_2d.png)

Top: the operator's output for three forcings it never saw. Bottom: the exact solutions.

## The problem

$$-\Delta u = f\quad\text{on}\ [0,1]^2,\qquad u=0\ \text{on}\ \partial\Omega,$$

with $f$ drawn from a truncated sine basis, so $u$ is known in closed form. The operator $\mathcal G_\theta: f\mapsto u$
is fitted to 256 pairs on a $64\times64$ grid:

$$\min_\theta\ \frac{1}{N}\sum_{i=1}^{N}\lVert\mathcal G_\theta(f_i)-u_i\rVert^2 .$$

## The jNO code

The arrays are attached to a domain as named tensors, so the loss references them directly:

```python
forcing, solution = generate_poisson_data(SAMPLES, GRID, n_modes=5, alpha=1.5, seed=42)
d = build_domain_from_arrays(forcing, solution, GRID)
f, u_data = d.variable("_f"), d.variable("_u")
```

Each FNO layer transforms to Fourier space, mixes the lowest `n_modes` coefficients with a learned linear map and
transforms back:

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
```

The loss is a supervised regression, no PDE residual:

```python
crux = jno.core([(u_data - net(f)).mse])
crux.solve(epochs=EPOCHS, batchsize=32)
```

## Result

On eight held-out forcings from an unseen seed, the mean rel. $L^2$ error is 0.0995 (per sample 0.043 to 0.193).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/fno_poisson_2d.py:code"
    ```
