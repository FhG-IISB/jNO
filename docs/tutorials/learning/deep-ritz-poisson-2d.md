# Deep Ritz: solve a PDE by minimising an energy

<span class="tutorial-tag">PINN</span> [:material-download: `deep_ritz_poisson_2d.py`](deep_ritz_poisson_2d.py){ .tutorial-download download="deep_ritz_poisson_2d.py" }

A stretched membrane settles where its energy is lowest. The Deep Ritz method uses that directly: the network is
the trial function and the loss is the energy, with no test functions and no assembled system. Only first
derivatives appear. The method is that of E & Yu, *Commun. Math. Stat.* 6:1 (2018), §2 (arXiv:1710.00211).

![The network's u(x, y) on the unit square in inferno colours during training: a faint, uneven field at the first epochs that becomes the single round bump x(1-x)y(1-y) with peak 0.0625, with the epoch counter running from 0 to 4000.](deep_ritz_poisson_2d.gif)

The network's $u(x,y)$ during training, epochs 0 to 4000, on the colour range of the exact solution.

## The problem

For $-\Delta u=f$ with $u=0$ on $\partial\Omega$, the weak solution minimises the energy over $H^1_0$:

$$J[u] = \int_\Omega \Big( \tfrac12\,|\nabla u|^2 - f\,u \Big)\,dx,$$

with $f$ chosen so that the exact solution is $u=x(1-x)y(1-y)$.

## The jNO code

`expr.integrate()` integrates a scalar expression over the mesh, so the method is: the network trial with a hard
boundary factor, the energy density, its integral:

```python
--8<-- "tutorials/learning/deep_ritz_poisson_2d.py:energy"
```

The loss is the signed energy, not a square; `jno.core` minimises it as it is, so it converges to $J_{\min}<0$:

```python
--8<-- "tutorials/learning/deep_ritz_poisson_2d.py:solve"
```

`quadrature="gauss"` integrates at Gauss points inside every element. A rule that samples only the nodes lets an
expressive network build structure between them and push the estimated energy below the true minimum.

## Result

The network matches $x(1-x)y(1-y)$ to rel. $L^2\approx8\times10^{-5}$. The energy reaches the true minimum within a
few hundred epochs and stays there.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/deep_ritz_poisson_2d.py:code"
    ```
