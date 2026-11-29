# Stabilised Navier–Stokes: equal-order P1/P1 with SUPG and PSPG

<span class="tutorial-tag">FEM</span> [:material-download: `navier_stokes_stabilised_2d.py`](navier_stokes_stabilised_2d.py){ .tutorial-download download="navier_stokes_stabilised_2d.py" }

Linear elements for both velocity and pressure are the cheapest choice for flow, but on their own they are not a
stable pair: the pressure carries a spurious checkerboard mode. Residual-based stabilisation (SUPG and PSPG) fixes
that, and in jNO the stabilisation is not an option you switch on; it is two terms you write. The test case is
Kovasznay flow, which has a closed-form solution.

![Speed of the computed Kovasznay flow on [-0.5, 1] x [-0.5, 1.5], with streamlines: fast jets at the left
edge slow down as they flow to the right, with slow regions between them.](navier_stokes_stabilised_2d.png)

The speed of the computed P1 velocity, with streamlines.

## The problem

Steady incompressible Navier–Stokes at $\mathrm{Re}=20$, with Kovasznay's exact solution (1948) on the boundary:

$$(\mathbf u\!\cdot\!\nabla)\mathbf u - \nu\,\Delta\mathbf u + \nabla p = 0,\qquad \nabla\!\cdot\mathbf u = 0 .$$

SUPG adds the strong momentum residual $\mathbf r_M=(\mathbf u\cdot\nabla)\mathbf u-\nu\Delta\mathbf u+\nabla p$,
tested with $\tau\,(\mathbf u\cdot\nabla)\mathbf v$, to the momentum equation; PSPG adds it, tested with $\tau\nabla q$,
to continuity. The weight uses the element metric $G=J^{-\mathsf T}J^{-1}$, so it sees the cell's shape and not only
its size:

$$\tau = \left(\mathbf u^\mathsf T G\,\mathbf u + C_I\,\nu^2\,G\!:\!G\right)^{-1/2}.$$

## The jNO code

`d.cell_metric` is $G$ per quadrature point; `jno.lag` freezes $\tau$ within each Newton linearisation, since it is a
coefficient and not part of the equation:

```python
G = d.cell_metric
tau = jno.lag((dot(u, dot(G, u)) + C_I * NU**2 * ddot(G, G)) ** -0.5)
```

SUPG and PSPG are the same residual with two different test functions, so they are two terms. Each takes the sign
of the equation it joins: momentum is written $+(\mathbf u\cdot\nabla\mathbf u,\mathbf v)$, continuity
$-(q,\nabla\cdot\mathbf u)$:

```python
r_m = adv(u, u) - NU * jno.np.laplacian(u, [x, y]) + grad(p)      # the strong residual

momentum = momentum + tau * dot(adv(v, u), r_m)      # SUPG → momentum   (+)
continuity = continuity - tau * dot(grad(q), r_m)    # PSPG → continuity (−)
```

## Result

Against the closed form, on a mesh of size 0.11, with and without the two terms:

| | velocity error | pressure error |
|---|---|---|
| no stabilisation | 2.53e-02 | 4.09e-01 |
| SUPG + PSPG | 3.07e-02 | 9.42e-02 |

The pressure, which the unstable pair gets wrong, is 4.3 times better. Under refinement the velocity converges at
rate 1.78 and the pressure at 1.70; on a mesh of size 0.03 (12,066 unknowns) the errors are $2.8\times10^{-3}$ and
$9.2\times10^{-3}$.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/navier_stokes_stabilised_2d.py:code"
    ```
