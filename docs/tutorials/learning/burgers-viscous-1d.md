# Viscous Burgers with adaptive resampling

<span class="tutorial-tag">PINN</span> [:material-download: `burgers_viscous_1d.py`](burgers_viscous_1d.py){ .tutorial-download download="burgers_viscous_1d.py" }

The viscous Burgers equation $u_t + u\,u_x = \nu\,u_{xx} + f$ on $x \in [0, 1]$, $t \in [0, 1]$, solved by a
network trained on the residual, with a manufactured solution $u^* = e^{-t}\sin(\pi x)$ to check against.
The collocation points are not fixed: **RAD adaptive resampling** moves them toward where the residual
is large, every 200 epochs once the network has a rough solution.

![An animation of the trained network's u(x, t) from t = 0 to t = 1: an orange curve with a light fill decaying from the half sine of height 1 toward a lower, slightly skewed hump, lying on the dashed exact solution at every time; below it, blue ticks mark the collocation points RAD left, denser where the residual was largest.](burgers_viscous_1d.gif)

## The space-time domain and the sampler

A 1-D `Path` with a time axis is the space-time domain. The interior variable carries the resampling
strategy, so RAD decides which points the residual is evaluated at; the forcing `f` is what makes
$u^*$ a solution:

```python
--8<-- "tutorials/learning/burgers_viscous_1d.py:setup"
```

## The network

A DeepONet whose branch reads the time and whose trunk reads the position, trained with a warm-up and a
cosine decay:

```python
--8<-- "tutorials/learning/burgers_viscous_1d.py:net"
```

## The residual and the initial condition

The factor `x * (1 - x)` makes $u(0, t) = u(1, t) = 0$ exactly. `.scalar.bind(x=x, t=t)` names the
coordinates once, after which `u.t`, `u.x` and `u.xx` read like the equation:

```python
--8<-- "tutorials/learning/burgers_viscous_1d.py:residual"
```

The initial condition is written with the network call itself rather than with `u(*ci)`, because a bound
PINN view cannot be evaluated at another point set yet (git-bug `c189cd2`).

## Training and the check

```python
--8<-- "tutorials/learning/burgers_viscous_1d.py:solve"
```

## Result

After 5000 epochs the network matches $u^* = e^{-t}\sin(\pi x)$ to relative $L^2$ error
$3.0\times10^{-4}$ on the collocation points. The animation evaluates the trained network on a fine
space-time grid (it is a continuous function of $x$ and $t$) and lays the collocation points RAD left
underneath: they gather where the nonlinear term $u\,u_x$ makes the residual largest.

## What to notice

- The resampling strategy is an argument of `d.variable(...)`; nothing in the training loop changes.
- RAD's schedule counts epochs within one `crux.solve(...)` call, so the tutorial trains in one call (see
  git-bug `14b485f` for training in chunks).
- For the classic inviscid-limit Burgers benchmark ($\nu = 0.01/\pi$, no forcing, $u(x, 0) = -\sin\pi x$)
  the steep front forms near $x = 0$ and RAD helps most; [Adaptive resampling](../../ml/resampling.md)
  has that setup.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/burgers_viscous_1d.py:code"
    ```
