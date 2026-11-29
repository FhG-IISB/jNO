# Variable-coefficient Poisson with a PINN

<span class="tutorial-tag">PINN</span> [:material-download: `variable_coefficient_poisson_2d.py`](variable_coefficient_poisson_2d.py){ .tutorial-download download="variable_coefficient_poisson_2d.py" }

A plate made of two materials that meet along a diagonal, one five times more conductive than the other. The
solution has two scales and a ridge right along the jump in conductivity.

![The network's u(x, y) on the unit square during training, next to the exact solution, both in viridis with a dashed white diagonal where kappa jumps: a nearly uniform green blob at the first epochs that sharpens into the exact field, with a bright peak left of the centre and lower humps along the edges, by epoch 10000.](variable_coefficient_poisson_2d.gif)

The network during training (left) next to the exact solution (right); the dashed diagonal marks the jump in
$\kappa$.

## The problem

$$-\nabla\cdot\big(\kappa(x,y)\,\nabla u\big) = f\quad\text{on}\ [0,1]^2,\qquad u=0\ \text{on}\ \partial\Omega,$$

with $\kappa=1$ below $x+y=1$ and $5$ above (a step about 0.03 wide), and the manufactured solution

$$u^\* = \sin\pi x\sin\pi y + 0.2\sin4\pi x\sin3\pi y + 0.3\,\sqrt{(x+y-1)^2+10^{-4}}\;x(1-x)\,y(1-y) .$$

## The jNO code

The forcing is derived from $\kappa$ and $u^\*$ by jNO, not by hand:

```python
--8<-- "tutorials/learning/variable_coefficient_poisson_2d.py:setup"
```

The residual forms the flux $\kappa\nabla u$ as a vector and takes its divergence, so the line reads like the
equation; the factor $x(1-x)\,y(1-y)$ makes the boundary condition exact:

```python
--8<-- "tutorials/learning/variable_coefficient_poisson_2d.py:residual"
```

## Result

After 10 000 epochs:

| region | rel. $L^2$ error |
|---|---|
| whole square | $4.7\times10^{-3}$ |
| within 0.1 of the jump | $4.1\times10^{-3}$ |

The network learns the large scale first and fills in the smaller one and the ridge later.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/variable_coefficient_poisson_2d.py:code"
    ```
