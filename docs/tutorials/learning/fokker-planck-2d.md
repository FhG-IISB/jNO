# Fokker–Planck: the stationary density of an Ornstein–Uhlenbeck process

<span class="tutorial-tag">PINN</span> [:material-download: `fokker_planck_2d.py`](fokker_planck_2d.py){ .tutorial-download download="fokker_planck_2d.py" }

A particle jitters under random kicks while a spring pulls it back to the origin. Where does it spend its time?
The answer is a probability density, the stationary solution of the Fokker–Planck equation. A network learns it
from the physics, a normalisation, and noisy boundary observations that are drawn fresh at every step.

![The network's density p(x, y) on a disc of radius 3 in magma colours during training: a faint, uneven glow at the first epochs that condenses into the round Gaussian peak of height about 0.31 at the origin, with the epoch counter running from 0 to 15000.](fokker_planck_2d.gif)

The network's density $p(x,y)$ during training, epochs 0 to 15 000, on the colour range $0$ to the exact peak $1/\pi$.

## The problem

The 2-D Ornstein–Uhlenbeck process $dX_t=-X_t\,dt+dW^{(1)}_t$, $dY_t=-Y_t\,dt+dW^{(2)}_t$ has the stationary
Fokker–Planck equation

$$\nabla\cdot(\mathbf x\,p) + \tfrac12\Delta p = 0,\qquad \int_\Omega p\,dA = 1,\qquad p\approx0\ \text{on}\ \partial\Omega,$$

with the exact solution $p^\infty=e^{-(x^2+y^2)}/\pi$.

## The jNO code

`jno.np.vector(...)` builds a vector from scalar components, so the drift divergence reads like the mathematics:

```python
--8<-- "tutorials/learning/fokker_planck_2d.py:residual"
```

`.integrate()` reduces $p$ to $\int_\Omega p$, so the normalisation is one term. `jno.noise.gaussian(std=1e-4)` is a
placeholder that draws a fresh array at every training step, a noisy measurement of the boundary values:

```python
--8<-- "tutorials/learning/fokker_planck_2d.py:constraints"
```

## Result

After 15 000 Adam steps the density matches $p^\infty$ to rel. $L^2=2.3\times10^{-2}$ on the mesh nodes, with a peak of
0.313 against the exact $1/\pi\approx0.318$. The peak forms between epochs 1000 and 5000.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/fokker_planck_2d.py:code"
    ```
