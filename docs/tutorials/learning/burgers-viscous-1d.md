# Viscous Burgers: a shock the network cannot place

<span class="tutorial-tag">PINN</span> [:material-download: `burgers_viscous_1d.py`](burgers_viscous_1d.py){ .tutorial-download download="burgers_viscous_1d.py" }

The viscous Burgers equation $u_t + u\,u_x = \nu\,u_{xx}$ on $x \in [-1, 1]$, $t \in [0, 1]$ with $\nu = 0.01/\pi$ and $u(x, 0) = -\sin(\pi x)$, the classic hard case for a PINN: the smooth start steepens into a shock at $x = 0$ that is only about $0.01$ wide. The exact solution comes from the Cole-Hopf transform. The collocation points are not fixed: **RAD adaptive resampling** moves them toward where the residual is large.

![An animation of the trained network's u(x, t) from t = 0 to t = 1 as an orange curve with a light fill, on top of the dashed Cole-Hopf solution: both start as a negative sine, steepen toward the middle, and the network's steep drop settles about 0.1 to the left of the true shock at x = 0. Blue ticks below mark the collocation points RAD left, densest around the shock.](burgers_viscous_1d.gif)

The network is evaluated on a fine space-time grid (it is a continuous function of $x$ and $t$) and drawn against the Cole-Hopf solution.

## The space-time domain and the sampler

A 1-D `Path` with a time axis is the space-time domain, with 41 time slices. The interior variable carries the resampling strategy, so RAD decides which points the residual is evaluated at:

```python
--8<-- "tutorials/learning/burgers_viscous_1d.py:setup"
```

## The network

A DeepONet whose branch reads the time and whose trunk reads the position, trained with a warm-up and a cosine decay:

```python
--8<-- "tutorials/learning/burgers_viscous_1d.py:net"
```

## The residual and the initial condition

The factor `(1 - x**2)` makes $u(\pm 1, t) = 0$ exactly. `.scalar.bind(x=x, t=t)` names the coordinates once, after which `u.t`, `u.x` and `u.xx` read like the equation:

```python
--8<-- "tutorials/learning/burgers_viscous_1d.py:residual"
```

The initial condition is written with the network call itself rather than with `u(*ci)`, because a bound PINN view cannot be evaluated at another point set yet (git-bug `c189cd2`).

## Training

Every step uses the whole space-time cloud (`min_consecutive=None`); with the default, a step sees a single time slice, which for 41 slices left the network far from the solution between them.

```python
--8<-- "tutorials/learning/burgers_viscous_1d.py:solve"
```

## The reference and the check

The Cole-Hopf solution is a short Gauss-Hermite quadrature in numpy. The check separates the smooth part from the shock:

```python
--8<-- "tutorials/learning/burgers_viscous_1d.py:reference"
```

## Result

After 10 000 epochs (about 13 minutes on a CPU) the relative $L^2$ error over the whole space-time grid is $0.50$, but that number hides a split: **away from the shock the network is good, $7.5\times10^{-2}$; within $0.1$ of $x=0$ (after $t = 0.3$) it is wrong, $1.3$**. The network does form a steep front, but it puts it near $x = -0.1$ instead of at $x = 0$, so near the shock it is off by more than the solution is large. The assertion therefore tests the smooth part only; the shock is the open problem.

## What to notice

- A PINN trained on the residual alone has no way to prefer the true shock position over a nearby one: the residual is small almost everywhere for a displaced front, and the few points that disagree carry little weight. RAD puts points there, and it helps, but not enough with this budget.
- Where the solution is smooth the same network, optimiser and budget are accurate: the failure is local to the layer.
- Things to try: a wider network, more epochs, a second-order phase (`jno.optimizers.ssbroyden()`, see [the optimiser comparison](optimizer-comparison-2d.md)).
- RAD's schedule counts epochs within one `crux.solve(...)` call, so the tutorial trains in one call (see git-bug `14b485f` for training in chunks).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/burgers_viscous_1d.py:code"
    ```
