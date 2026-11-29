# Viscous Burgers: moving the collocation points

<span class="tutorial-tag">PINN</span> [:material-download: `burgers_viscous_1d.py`](burgers_viscous_1d.py){ .tutorial-download download="burgers_viscous_1d.py" }

A smooth wave steepens into a shock only about 0.01 wide: the classic hard case for a PINN. The network learns the
solution on the space-time rectangle, and the question is where to put the collocation points. Fixed uniform
points are compared with three adaptive samplers that move the points to where the residual is large.

![Four columns, one per strategy (fixed, RAD, RAR-D, R3). Each column has two panels on the x-t rectangle, x to the right and t upward: above, the network's u(x, t) in red and blue with the collocation points as small dark dots; below, the absolute error against the exact solution, pale where it is small and dark where it is large. The fixed points stay evenly spread. For the three adaptive strategies the dots gather along the vertical line x = 0 for t above about 0.3, where the shock forms; the error is largest along that line.](burgers_viscous_1d.gif)

One column per strategy. Top: the network's $u(x,t)$ with the collocation points it holds at that epoch. Bottom:
the error against the exact solution.

## The problem

The viscous Burgers equation on $(x,t)\in[-1,1]\times[0,1]$:

$$u_t + u\,u_x = \nu\,u_{xx},\qquad \nu=\frac{0.01}{\pi},\qquad u(x,0)=-\sin\pi x,\qquad u(\pm1,t)=0 .$$

The exact solution comes from the Cole–Hopf transform. Time is the second coordinate of a 2-D domain, so a
collocation point is a point of the $x$–$t$ plane and a sampler can move it in both.

## The jNO code

The four strategies are jNO's resampling options: none, RAD, RAR-D and R3, each replacing points from epoch 1000 on:

```python
--8<-- "tutorials/learning/burgers_viscous_1d.py:setup"
```

One function builds the problem for a given strategy, so the runs differ only in how the points move. The factor
`(1 - x**2)` makes $u(\pm1,t)=0$ exact, and `.scalar.bind(x=x, t=t)` lets `u.t`, `u.x` and `u.xx` read like the
equation:

```python
--8<-- "tutorials/learning/burgers_viscous_1d.py:problem"
```

## Result

![Per strategy, a row: the final network u(x, t) with its points, and the absolute error against the Cole-Hopf solution, which is concentrated in a thin vertical strip at x = 0: thinnest for RAD, about as thin for the fixed points and R3, and a wide dark band for RAR-D, whose error also spreads into the smooth part on either side. The figure is the final state of the animation's run.](burgers_viscous_1d.png)

Rel. $L^2$ errors after 15 000 epochs, one run each:

| strategy | away from the shock | within 0.1 of the shock | points in the shock strip |
|---|---|---|---|
| fixed | $1.5\times10^{-3}$ | $3.9\times10^{-2}$ | 6 % |
| RAD | $3.8\times10^{-3}$ | $2.0\times10^{-2}$ | 37 % |
| RAR-D | $4.1\times10^{-2}$ | $5.7\times10^{-1}$ | 23 % |
| R3 | $4.2\times10^{-3}$ | $4.2\times10^{-2}$ | 20 % |

Near the shock RAD halves the error of the fixed points and R3 is level with them; RAR-D, in this run, is 14 times
further from the exact solution there and 28 times away from it. Away from the shock the fixed points are the most
accurate, because moving points to the shock leaves fewer for the smooth part.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/burgers_viscous_1d.py:code"
    ```
