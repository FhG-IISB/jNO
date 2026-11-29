# Variational PINN: a network trial against the FEM test space

<span class="tutorial-tag">PINN</span> <span class="tutorial-tag">FEM</span> [:material-download: `vpinn_poisson_2d.py`](vpinn_poisson_2d.py){ .tutorial-download download="vpinn_poisson_2d.py" }

A variational PINN keeps the test functions of finite elements but makes the trial function a neural network.
Instead of solving a linear system for coefficients, it minimises the weak-form residual tested against the FE
basis. In jNO it is written like any other `jno.fem` problem, with the network where the unknown would be.

![The network's u(x, y) on the unit square in plasma colours during training: a faint, uneven field at the first epochs that becomes the single round bump x(1-x)y(1-y) with peak 0.0625, with the epoch counter running from 0 to 2500.](vpinn_poisson_2d.gif)

The network's $u(x,y)$ during training, epochs 0 to 2500, on the colour range of the exact solution.

## The problem

Poisson's equation $-\Delta u=f$ on the unit square with $u=x(1-x)y(1-y)$, so $f=2[x(1-x)+y(1-y)]$. The loss is the
weak residual against every interior test function $\varphi_i$:

$$L(\theta) = \sum_i \Big(\int_\Omega \nabla u_\theta\cdot\nabla\varphi_i - f\,\varphi_i\,dA\Big)^2 .$$

## The jNO code

The trial is a network with a factor that vanishes on the boundary:

```python
--8<-- "tutorials/learning/vpinn_poisson_2d.py:setup"
```

The weak form is the standard one with the network as the trial; `jno.fem` detects the network and returns a
trainable residual. The Dirichlet term tells it which test functions live on the boundary, so their residual is
masked:

```python
--8<-- "tutorials/learning/vpinn_poisson_2d.py:weak"
```

```python
--8<-- "tutorials/learning/vpinn_poisson_2d.py:solve"
```

## Result

After 2500 Adam steps the network matches $x(1-x)y(1-y)$ to rel. $L^2=8.3\times10^{-4}$ on a test mesh of size 0.04.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/vpinn_poisson_2d.py:code"
    ```
