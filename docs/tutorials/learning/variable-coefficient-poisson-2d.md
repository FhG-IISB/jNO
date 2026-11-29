# Variable-coefficient Poisson with a PINN

<span class="tutorial-tag">PINN</span> [:material-download: `variable_coefficient_poisson_2d.py`](variable_coefficient_poisson_2d.py){ .tutorial-download download="variable_coefficient_poisson_2d.py" }

Poisson on the unit square with a conductivity that **jumps by a factor of 5 along a diagonal** ($\kappa = 1$ below $x + y = 1$, $5$ above, the step about $0.03$ wide), and a solution with two scales and a ridge along the jump.

![The network's u(x, y) on the unit square during training, next to the exact solution, both in viridis with a dashed white diagonal where kappa jumps: a nearly uniform green blob at the first epochs that sharpens into the exact field, with a bright peak left of the centre and lower humps along the edges, by epoch 10000.](variable_coefficient_poisson_2d.gif)

The network $u(x, y)$ during training (left) next to the exact solution (right), evaluated on a fine mesh (size $0.0125$; the network is a continuous function). Epochs are spaced logarithmically from 0 to 10 000, so the early learning is visible.

## Problem setup

```text
-div(kappa(x,y) grad u(x,y)) = f(x,y),   (x,y) in [0,1]^2,
u = 0 on the boundary
```

with the exact solution $u^* = \sin\pi x\sin\pi y + 0.2\sin4\pi x\sin3\pi y + 0.3\,\sqrt{(x+y-1)^2+10^{-4}}\;x(1-x)\,y(1-y)$: a large scale, a smaller one, and a rounded ridge $|x+y-1|$ exactly where $\kappa$ jumps. The forcing $-\operatorname{div}(\kappa\nabla u^*)$ then has a thin layer along the diagonal.

## Step 1: domain, coefficient and manufactured solution

$\kappa$ and $u^*$ are built from the sampled coordinates, and the forcing is derived from them by jNO (`jno.np.vector(...).div(x, y)` of the exact expression), not by hand:

```python
--8<-- "tutorials/learning/variable_coefficient_poisson_2d.py:setup"
```

## Step 2: the flux and its divergence

The residual forms the flux `kappa grad u` as a vector and takes its divergence, so the product rule is the solver's job and the line reads like the equation. The `x(1 - x) y(1 - y)` factor on `net(x, y)` enforces the homogeneous Dirichlet condition exactly.

```python
--8<-- "tutorials/learning/variable_coefficient_poisson_2d.py:residual"
```

## Step 3: train in chunks and check

Training runs in 100 chunks of epochs with a snapshot of the network on the fine mesh after each, which is what the animation shows, and the final snapshot is checked against the exact solution, also near the jump:

```python
--8<-- "tutorials/learning/variable_coefficient_poisson_2d.py:solve"
```

## Result

After 10 000 epochs (about 11 minutes on a CPU) the network reproduces the manufactured solution to rel-$L^2 = 4.7\times10^{-3}$ everywhere and $4.1\times10^{-3}$ within $0.1$ of the diagonal where $\kappa$ jumps. This is a case where the harder setup did **not** break the method: with a smooth conductivity and a single scale (the earlier version of this page) the error was $10^{-3}$; here, with a 5x jump, a second scale and a ridge, it is less than five times larger and uniform across the jump. The strong form with a steep but smooth coefficient is within reach of a 4 x 64 network; a true discontinuity was not tried here.

## What to notice

- `jno.np.vector(kappa * u.x, kappa * u.y).div(x, y)` is a vector field with a divergence: the code reads exactly like the math $\nabla\cdot(\kappa\nabla u)$, for the network and for the exact expression alike.
- Hard BC enforcement via the multiplicative ansatz keeps the loss focused on the PDE residual alone: no boundary-loss weighting to tune.
- The failure to look for is in the early epochs of the animation: the network first learns the large scale and fills in the smaller one and the ridge later.

## The script

```python
--8<-- "tutorials/learning/variable_coefficient_poisson_2d.py:code"
```
