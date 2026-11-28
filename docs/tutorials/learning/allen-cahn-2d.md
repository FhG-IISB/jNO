# Allen–Cahn with a PINN

<span class="tutorial-tag">PINN</span> [:material-download: `allen_cahn_2d.py`](allen_cahn_2d.py){ .tutorial-download download="allen_cahn_2d.py" }

This example solves a manufactured 2D Allen-Cahn problem and introduces a nonlinear cubic reaction term.

![The trained network's field u(x, y, t) on the unit square in green (the green half of the PiYG map, 0 to 1): a single round bump of peak 1 at t = 0 that fades evenly to a peak of 0.37 at t = 1.](allen_cahn_2d.gif)

The animation shows the **solution in time**, not the training: the trained network $u(x,y,t)$ evaluated on a fine mesh (size $0.0125$, 6500 nodes) at 100 times between $t=0$ and $t=1$ (40 of them drawn), on one fixed colour scale. The network is a continuous function of $(x,y,t)$, so the fine grid in space and time is its own output.

## Problem setup

The PDE has the Allen-Cahn structure `u_t = epsilon^2 Delta u + u - u^3 + f`, with a known exact solution used to build the forcing term.

## Step 1: a manufactured nonlinear problem

The exact solution is substituted into the PDE to derive a forcing term that makes validation straightforward.

```python
--8<-- "tutorials/learning/allen_cahn_2d.py:setup"
```

## Step 2: set up the space-time network

The model learns a field over space and time while respecting the chosen boundary handling. The optimizer is scaled by `jno.fn.adaptive.dlrs`, a loss-adaptive dynamic learning-rate scheduler that shrinks the step when the stiff Allen-Cahn interface stalls the loss and grows it when the loss can still descend.

```python
--8<-- "tutorials/learning/allen_cahn_2d.py:net"
```

## Step 3: the nonlinear residual and the initial condition

The key change relative to the heat equation is the nonlinear reaction term `u - u**3`. The partial derivatives read as on paper once the field is bound to its coordinates. The initial condition anchors the solution at $t=0$ with an additional loss: the same network and ansatz written at the initial coordinates `x0, y0, t0`.

```python
--8<-- "tutorials/learning/allen_cahn_2d.py:residual"
```

## Step 4: train and check

```python
--8<-- "tutorials/learning/allen_cahn_2d.py:solve"
```

## Result

After 5000 epochs the network matches the manufactured $u^* = e^{-t}\sin(\pi x)\sin(\pi y)$ to relative
$L^2$ error $1.6\times10^{-3}$ on the collocation points. The initial condition is written with the
network call at the initial points rather than as `u(*ci)`, because a bound PINN view cannot be evaluated
at another point set yet (git-bug `c189cd2`).

## What to notice

- Nonlinear reaction terms are easy to express once the field is available symbolically.
- Manufactured solutions are especially valuable for nonlinear PDEs.
- This example is a good template for phase-field style problems.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/allen_cahn_2d.py:code"
    ```
