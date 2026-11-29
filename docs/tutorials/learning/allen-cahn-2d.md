# Allen–Cahn: a thin front that moves

<span class="tutorial-tag">PINN</span> [:material-download: `allen_cahn_2d.py`](allen_cahn_2d.py){ .tutorial-download download="allen_cahn_2d.py" }

A manufactured 2D Allen-Cahn problem with a cubic reaction term and a **thin front**: the field is $+1$ inside a circle and $-1$ outside, with a transition about $0.04$ wide, and the circle shrinks from radius $0.4$ to $0.2$. A network has to represent the sharp transition and move it.

![The trained network's field u(x, y, t) next to the exact one, both on the PiYG map from -1 (magenta) to 1 (green), for t from 0 to 1: a green disc on a magenta ground whose radius shrinks from 0.4 to 0.2, with a thin white ring where the field crosses zero. The two panels look the same.](allen_cahn_2d.gif)

The trained network $u(x,y,t)$ is evaluated on a fine mesh (size $0.0125$) at 41 times between $t=0$ and $t=1$ and drawn next to the exact front on one fixed colour scale.

## Problem setup

The PDE has the Allen-Cahn structure `u_t = epsilon^2 Delta u + u - u^3 + f` with $\varepsilon = 0.03$, and a known exact solution, $u^* = \tanh\big((R(t) - r)/(\sqrt2\,\varepsilon)\big)$ with $R(t) = 0.4 - 0.2\,t$ and $r$ the distance from the centre, builds the forcing term.

## Step 1: a manufactured nonlinear problem

The forcing $f$ is $u^*_t - \varepsilon^2\Delta u^* - u^* + u^{*3}$, derived by differentiating the exact expression, so there is no hand algebra. The front is thin, so the 21 time slices and the mesh of size $0.025$ resolve it with a few points across.

```python
--8<-- "tutorials/learning/allen_cahn_2d.py:setup"
```

## Step 2: set up the space-time network

A DeepONet whose branch reads the time and whose trunk reads the position, with a warm-up and cosine decay of the learning rate:

```python
--8<-- "tutorials/learning/allen_cahn_2d.py:net"
```

## Step 3: the nonlinear residual and the conditions

The nonlinear reaction term `u - u**3` reads as on paper once the field is bound to its coordinates. The front does not vanish on the sides, so the boundary values are loss terms too, next to the initial condition, written with the network call at the initial and boundary points (a bound PINN view cannot be evaluated at another point set yet, git-bug `c189cd2`):

```python
--8<-- "tutorials/learning/allen_cahn_2d.py:residual"
```

## Step 4: train and check

The check runs on a finer grid than the collocation points and in space-time, and separates the front from the rest:

```python
--8<-- "tutorials/learning/allen_cahn_2d.py:solve"
```

## Result

After 12 000 epochs (about 11 minutes on a CPU) the network matches the exact front to a relative $L^2$ error of $1.1\times10^{-2}$ over the whole space-time grid, and $2.6\times10^{-2}$ within $0.06$ of the front, where the error concentrates, and an assertion of $0.3$ guards it.

## What to notice

- A front is the hard part: the same network that makes a smooth bump to $10^{-3}$ needs 12 000 steps and a finer collocation grid for the front, and the error is largest on it.
- Because the exact solution is an explicit expression, the forcing and the conditions are written once with `front(x, y, t)` and reused.
- The forcing is derived by jNO from the exact expression, so changing the front's shape or speed changes one line.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/allen_cahn_2d.py:code"
    ```
