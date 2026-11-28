# Laplace 1-D with a PINN

<span class="tutorial-tag">PINN</span> [:material-download: `laplace_1d.py`](laplace_1d.py){ .tutorial-download download="laplace_1d.py" }

The smallest complete jNO example. Solves the 1-D Laplace equation with **non-homogeneous** Dirichlet boundary conditions and a hard-enforced linear-interpolant ansatz.

![Two stacked panels over x from 0 to 1. Top: the network output u(x) as an orange line on top of the exact line u = x, indistinguishable at every epoch. Bottom: the correction u - x in units of 1e-3 shrinking from a few thousandths to zero as the epoch counter runs from 0 to 5000.](laplace_1d.gif)

The network always lies on the exact line to the eye (top); the bottom panel shows what is left, $u-x$, which is all the network has to learn since the ansatz carries the boundary values. It starts at a few $10^{-3}$ and the training removes it; epochs are spaced logarithmically from 0 to 5000.

## Problem setup

```text
u''(x) = 0,   x in [0, 1],   u(0) = 0,  u(1) = 1
```

Exact solution: `u(x) = x` (the straight line between the two boundary values).

## Step 1: create the domain

```python
run = jno.setup(__file__)
d = jno.Path(0.0, 0.0).line_to(1.0, 0.0).curve(size=0.1).domain()
x, _ = d.variable("interior")
```

`jno.setup` initialises logging and names the run folder. The `Path` DSL builds the 1-D interval as a curve; its
endpoints are reachable as `d.variable("left" / "right" / "boundary")`.

## Step 2: a network with a non-homogeneous hard ansatz

The boundary values are non-zero (`u(0)=0`, `u(1)=1`), so the multiplicative `x(1-x)` trick alone won't enforce them. Instead, use a **linear interpolant + correction** ansatz, bound to its coordinate so that `u.x` and `u.xx` are ∂u/∂x and ∂²u/∂x², written as on paper:

```python
net = jno.nn(foundax.mlp(in_features=1, hidden_dims=32, num_layers=3, key=jax.random.PRNGKey(0)))
net.optimizer(optax.adam(optax.exponential_decay(1e-3, 10, 0.5, end_value=1e-5)))

u = (x + x * (1 - x) * net(x)).scalar.bind(x=x)  # hard boundary values: line + bubble * net
```

Why this works:

- `x` alone satisfies `u(0)=0` and `u(1)=1` exactly — it's the linear interpolant of the BCs.
- `x*(1-x)` vanishes at both endpoints, so `net(x)` can never break the BCs no matter what it learns.
- The network only has to learn the **deviation** from the linear interpolant. For pure Laplace `u''=0` that deviation is exactly zero, so this is a clean test of whether the optimiser can drive `net` to the constant-zero function.

## Step 3: the residual and the solve

```python
crux = jno.core([u.xx.mse])  # u'' = 0
crux.solve(5000)
```

## Result

The hard-BC ansatz reproduces the exact line to rel-$L^2 \approx 2.4\times10^{-6}$ after 5000 epochs, in about a second on a CPU. Because the exact solution lives in the trial space, the residual error here is training-limited rather than discretization-limited. The animation retrains the same network from the same seed and evaluates it on a fine grid (mesh size $0.005$) at 83 epochs spaced logarithmically (the untrained network, then up to epoch 5000).

## What to notice

- The non-homogeneous BCs require an ansatz that **adds** to a satisfying solution rather than just multiplying. The general recipe is `u = boundary_lift(x) + zero_at_boundary(x) * net(x)`.
- This is a *trivial* PDE in the sense that the exact solution is in the trial-space class; jNO is being asked to confirm convergence, not discover anything new.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/first-steps/laplace_1d.py:code"
    ```
