# A Fredholm integral equation of the second kind

<span class="tutorial-tag">PINN</span> [:material-download: `fredholm_integral_equation.py`](fredholm_integral_equation.py){ .tutorial-download download="fredholm_integral_equation.py" }

This example solves a **Fredholm integral equation of the second kind** — an equation where the unknown function appears both outside and inside an integral.  The exact solution is known, so the trained network's accuracy can be measured directly.

![The network's u(x) as an orange line during training, against the dashed exact sin(pi x) on [0, 1]: a nearly flat curve at the first epochs that bends into the sine within a few hundred epochs, with the epoch counter running from 0 to 50000.](fredholm_integral_equation.gif)

The network's $u(x)$ during training, on a fine grid (mesh size $0.002$; the network is a continuous function), at epochs spaced logarithmically from 0 to 50 000.

## Equation

$$u(x) = f(x) + \int_0^1 x \cdot t \; u(t) \, dt, \qquad x \in [0,1]$$

with forcing term chosen so that the exact solution is

$$u^*(x) = \sin(\pi x)$$

### Derivation of f

Substituting $u^* = \sin(\pi x)$ into the equation:

$$\sin(\pi x) = f(x) + \int_0^1 x \cdot t \cdot \sin(\pi t) \, dt$$

The integral evaluates to (integration by parts):

$$\int_0^1 t \cdot \sin(\pi t) \, dt = \frac{1}{\pi}$$

so $x \cdot \int_0^1 t \cdot \sin(\pi t) \, dt = x / \pi$, giving:

$$f(x) = \sin(\pi x) - \frac{x}{\pi}$$

## Why this is interesting

Integral equations cannot be solved by the standard PINN approach of differentiating pointwise residuals — there is no ODE or PDE to differentiate.  The `.integrate()` operator fills this gap.  The key insight here is that the degenerate (separable) kernel $K(x,t) = x \cdot t$ lets the double-argument integral collapse into a simple product:

$$\int_0^1 x \cdot t \cdot u(t) \, dt = x \cdot \underbrace{\int_0^1 t \cdot u(t) \, dt}_{C}$$

$C$ is a **scalar** independent of $x$.  jno computes it with one `.integrate()` call over the full mesh.

## Step 1: Set up the domain

```python
--8<-- "tutorials/learning/fredholm_integral_equation.py:setup"
```

The 1D mesh on $[0,1]$ doubles as the integration mesh.  No separate quadrature rule is needed.

## Step 2: Build the model

```python
--8<-- "tutorials/learning/fredholm_integral_equation.py:model"
```

## Step 3: Formulate the residual

```python
--8<-- "tutorials/learning/fredholm_integral_equation.py:residual"
```

`(x * u).integrate()` evaluates the integrand `t · u(t)` at **all mesh nodes** (here `x` is the dummy variable $t$), then reduces to a scalar using nodal volume weights.  The residual at a node $x_i$ is $u(x_i) - f(x_i) - x_i C$: multiplying by the outer `x` broadcasts that scalar back to the collocation grid.

Both uses of the network — as the integrand inside `C` and as the outer `u` — go through the **same** shared parameters.  Gradients flow through both paths simultaneously.

## Step 4: Solve and check

```python
--8<-- "tutorials/learning/fredholm_integral_equation.py:solve"
```

## Result

The trained network reproduces the analytic solution $u^*(x)=\sin(\pi x)$ to rel-$L^2 = 9.3\times10^{-5}$ after 50 000 Adam steps (about 20 s on a CPU). The accuracy is optimisation-limited (a PINN), not discretisation-limited, so a mesh-refinement sweep would not be meaningful. The animation retrains the same network from the same seed in chunks and evaluates it on the fine grid at 89 epochs spaced logarithmically (the untrained network, then up to epoch 50 000). The error against $\sin(\pi x)$ falls to 1 % by epoch 300 and then keeps shrinking, which the animation cannot show: the curves are drawn on top of each other.

## What to notice

- **No boundary conditions are needed.** The integral equation is posed on the interior only; boundary values emerge naturally from the trained solution.
- **`.integrate()` is differentiable.** `jax.grad` and `eqx.filter_grad` propagate through it, so the scalar $C$ receives gradient updates alongside the pointwise residual terms.
- **JIT-friendly.** Mesh weights are precomputed at domain creation and embedded as JAX constants.  The integral adds no overhead beyond a single dot-product per step.
- **Relative L2 error < 5 %** is achievable with a modest 4-layer MLP and 50 000 Adam steps.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/fredholm_integral_equation.py:code"
    ```
