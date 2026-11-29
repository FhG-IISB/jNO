# Viscous Burgers: moving the collocation points

<span class="tutorial-tag">PINN</span> [:material-download: `burgers_viscous_1d.py`](burgers_viscous_1d.py){ .tutorial-download download="burgers_viscous_1d.py" }

The viscous Burgers equation $u_t + u\,u_x = \nu\,u_{xx}$ with $\nu = 0.01/\pi$ and $u(x, 0) = -\sin(\pi x)$, $u(\pm 1, t) = 0$, is the classic hard case for a PINN: the smooth start steepens into a shock at $x = 0$ that is only about $0.01$ wide. Here the problem is posed on the **space-time rectangle** $(x, t) \in [-1, 1] \times [0, 1]$, a 2-D domain with $t$ as its second coordinate, so a collocation point is a point of the $x$-$t$ plane and a sampler can move it in both. The same network, from the same initialisation, is trained with four ways of choosing the points: **fixed** uniform points, and jNO's **RAD**, **RAR-D** and **R3** resampling. The exact solution comes from the Cole-Hopf transform.

![Four columns, one per strategy (fixed, RAD, RAR-D, R3). Each column has two panels on the x-t rectangle, x to the right and t upward: above, the network's u(x, t) in red and blue with the collocation points as small dark dots; below, the absolute error against the exact solution, pale where it is small and dark where it is large. The fixed points stay evenly spread. For the three adaptive strategies the dots gather along the vertical line x = 0 for t above about 0.3, where the shock forms, and the error strip there narrows as the training goes on.](burgers_viscous_1d.gif)

The animation shows the training in steps of 500 epochs. The top row is the network's $u(x, t)$ (a continuous function,
evaluated on a fine grid) with the collocation points of each strategy at that epoch, the bottom row its absolute
error against the exact solution. The points are the real ones the sampler holds at that moment: each is a point of the
$x$-$t$ plane, so the gathering at the shock is visible where in time it happens.

## The strategies

Each strategy gets the settings of the examples in the [resampling page](../../ml/resampling.md): every 100 epochs, from epoch 1000, replace 10 % of the points (RAD: choose among $k = 10$ candidates the one nearest a high-residual point; RAR-D: draw new points with probability proportional to residual$^2$). R3 has no fraction: it keeps the points whose residual is above the mean and redraws the rest, within its default limits of 30 % to 90 % kept. Candidates are drawn fresh from the rectangle, since the domain is mesh-free.

```python
--8<-- "tutorials/learning/burgers_viscous_1d.py:setup"
```

## The problem

One function builds the problem for a given strategy, so the four runs differ only in how the 4 000 interior points move. The factor `(1 - x**2)` makes $u(\pm 1, t) = 0$ exactly; `.scalar.bind(x=x, t=t)` names the coordinates so `u.t`, `u.x` and `u.xx` read like the equation. The initial condition is imposed on 500 points of the bottom side, $t = 0$:

```python
--8<-- "tutorials/learning/burgers_viscous_1d.py:problem"
```

## Training

Every step uses all points (`min_consecutive=None`). The resampling schedule counts epochs inside one `solve()` call, so each network is trained in a single call (see git-bug `14b485f` for training in chunks).

```python
--8<-- "tutorials/learning/burgers_viscous_1d.py:solve"
```

## The reference and the check

The Cole-Hopf solution is a short Gauss-Hermite quadrature in numpy, used only as the check. Every network is evaluated on the nodes of a fine mesh of the rectangle, and the error is split in two: within $0.1$ of $x = 0$ after $t = 0.3$ (the shock), and everywhere else.

```python
--8<-- "tutorials/learning/burgers_viscous_1d.py:reference"
```

## Result

![Per strategy, a row: the final network u(x, t) with its points, and the absolute error against the Cole-Hopf solution, which is concentrated in a thin vertical strip at x = 0 for the fixed points and thinner for the adaptive strategies. The figure is the final state of the animation's run.](burgers_viscous_1d.png)

Relative $L^2$ errors after 15 000 epochs (one run each):

| strategy | away from the shock | within 0.1 of the shock |
|---|---|---|
| fixed | $2.0\times10^{-3}$ | $3.2\times10^{-1}$ |
| RAD | $4.1\times10^{-3}$ | $4.6\times10^{-2}$ |
| RAR-D | $1.9\times10^{-2}$ | $5.7\times10^{-2}$ |
| R3 | $3.1\times10^{-3}$ | $3.4\times10^{-2}$ |

The assertion bounds the error away from the shock (below $0.1$ for every strategy). Near the shock the three adaptive
strategies end several times closer to the exact solution than fixed points: RAD and R3 by a factor of 7 to 9, RAR-D
by 5.6. Away from the shock the fixed points are the most accurate, because moving points toward the shock leaves
fewer for the smooth part (R3 and RAD lose less than RAR-D, which draws points by the residual squared).

The points do move to where the solution is hard. In the run of the animation, the share of the 4 000 points that lie
within $0.1$ of $x=0$ and after $t=0.3$ is $6\,\%$ for fixed points (the area share of that strip) and ends at
$55\,\%$ (RAD), $39\,\%$ (RAR-D) and $30\,\%$ (R3).

## What to notice

- The residual of a displaced shock is large only in a thin strip of the $x$-$t$ plane. Uniform points put few of the 4 000 in it; a sampler that follows the residual puts more.
- Each number is one training run from one initialisation, and a rerun differs: the animation's run, which repeats the
  training, ended with RAR-D at $1.5\times10^{-2}$ away from the shock and $1.5\times10^{-1}$ near it, against
  $1.9\times10^{-2}$ and $5.7\times10^{-2}$ in the table. Read the table as "adaptive beats fixed at the shock", not as a
  ranking of the three.
- Resampling here works in both coordinates: because $t$ is a coordinate of the plane, the sampler can leave the
  early times, where the solution is smooth, and gather points at the late times, where the shock stands. A sampler
  that moves points along $x$ only, with the same points at every time, cannot do that.
- The animation comes from a second run that snapshots the network and the points every 250 epochs through a callback (the animation uses every second one); it repeats the training above.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/burgers_viscous_1d.py:code"
    ```
