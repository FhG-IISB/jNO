# Variable-coefficient Poisson with a PINN

<span class="tutorial-tag">PINN</span> [:material-download: `variable_coefficient_poisson_2d.py`](variable_coefficient_poisson_2d.py){ .tutorial-download download="variable_coefficient_poisson_2d.py" }

Same square geometry as the constant-coefficient example, but with a spatially varying conductivity field.

![The network's u(x, y) on the unit square during training, as a viridis colour field: a faint bump at the first epochs that grows into the single round peak of sin(pi x) sin(pi y), with the epoch counter running from 0 to 5000.](variable_coefficient_poisson_2d.gif)

The network $u(x, y)$ during training, evaluated on a fine mesh (size $0.0125$, 6500 nodes; the network is a continuous function) and drawn on the colour range of the exact solution. Epochs are spaced logarithmically from 0 to 5000, so the early learning is visible.

## Problem setup

```text
-div(kappa(x,y) grad u(x,y)) = f(x,y),   (x,y) in [0,1]^2,
u = 0 on the boundary
```

with `kappa(x,y) = 1 + x + y` and exact solution `sin(pi x) sin(pi y)`.

## Step 1: domain and coefficient field

`kappa` is built directly from the sampled coordinates, so the PDE coefficients vary pointwise across the domain. The forcing `f` is `-div(kappa grad u)` of the exact solution, worked out by hand.

```python
--8<-- "tutorials/learning/variable_coefficient_poisson_2d.py:setup"
```

## Step 2: the flux and its divergence

Rather than writing $\Delta u$, the residual forms the flux `kappa grad u` as a vector and takes its divergence, so the product rule is the solver's job and the line reads like the equation. The `x(1 - x) y(1 - y)` factor on `net(x, y)` enforces the homogeneous Dirichlet condition exactly.

```python
--8<-- "tutorials/learning/variable_coefficient_poisson_2d.py:residual"
```

## Step 3: train and check

The residual, core and solve workflow is the same as in the constant-coefficient case; only the forcing and the spatially varying `kappa` differ.

```python
--8<-- "tutorials/learning/variable_coefficient_poisson_2d.py:solve"
```

## Result

Evaluated on the mesh nodes, the trained network reproduces the manufactured solution to rel-$L^2 = 1.10\times10^{-3}$. The animation retrains the same network from the same seed in chunks and evaluates it on a fine mesh at 83 epochs spaced logarithmically (the untrained network, then up to epoch 5000); the GIF shows 60 of them.

## What to notice

- `jno.np.vector(kappa * u.x, kappa * u.y).div(x, y)` is a vector field with a divergence: the code reads exactly like the math $\nabla\cdot(\kappa\nabla u)$.
- Hard BC enforcement via the multiplicative ansatz keeps the loss focused on the PDE residual alone: no boundary-loss weighting to tune.
- Variable coefficients are a common bridge from toy PDEs to physically meaningful media.

## The script

```python
--8<-- "tutorials/learning/variable_coefficient_poisson_2d.py:code"
```
