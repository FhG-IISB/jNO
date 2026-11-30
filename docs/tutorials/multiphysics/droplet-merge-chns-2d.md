# Two droplets merge: Cahn–Hilliard–Navier–Stokes

<span class="tutorial-tag">FEM</span> [:material-download: `droplet_merge_chns_2d.py`](droplet_merge_chns_2d.py){ .tutorial-download download="droplet_merge_chns_2d.py" }

Two liquid drops are thrown towards each other. They touch, fuse into a dumbbell, ring, and settle into one round
drop. Two boundaries become one, and that needs no special machinery here, because the interface is not a mesh
boundary: it is a field.

![Two drops colliding and merging in the Cahn–Hilliard–Navier–Stokes model: the computed phase field in blue, from the liquid (dark) to the surrounding fluid (white), with the contour φ = 0 as a black line. Two separate round drops approach, their facing sides flatten into a point, they touch at t = 0.13, join into a dumbbell, stretch sideways, then upright, and settle into one round drop by t = 1.2.](droplet_merge_chns_2d.gif)

The computed phase field on the adapted mesh each step ran on; the black line is the interface $\phi=0$.

## The problem

A phase field $\phi$, $+1$ in the liquid and $-1$ outside, rides beside the flow (Jacqmin 1999; Yue, Feng, Liu & Shen
2004):

$$\rho\,(\partial_t\mathbf u+\mathbf u\!\cdot\!\nabla\mathbf u)=-\nabla p+\eta\,\Delta\mathbf u+\mu\nabla\phi,\qquad \nabla\!\cdot\!\mathbf u=0,$$

$$\partial_t\phi+\mathbf u\!\cdot\!\nabla\phi=\nabla\!\cdot(M\nabla\mu),\qquad \mu=\lambda\Big(-\Delta\phi+\frac{\phi^3-\phi}{\varepsilon^2}\Big),\qquad \sigma=\frac{2\sqrt2}{3}\frac{\lambda}{\varepsilon} .$$

The chemical potential $\mu$ splits the fourth-order operator into two second-order equations, and $\mu\nabla\phi$ is
the capillary force.

## The jNO code

Four ordinary unknowns, and each equation a weak form:

```python
u = d.unknown.vector(2, order=2)  # P2 velocity, P1 pressure: Taylor-Hood
p, phi, mu = (d.unknown.scalar(name=n) for n in ("p", "phi", "mu"))  # pressure, phase field, chemical potential
v, q, psi, chi = u.test(), p.test(), phi.test(), mu.test()

momentum = (  # rho (u_t + u.grad u) = -grad p + eta lap u + mu grad phi, weakly
    RHO * (dot(dt(u), v) + dot(dot(grad(u), u), v))
    + ETA * ddot(grad(u), grad(v))
    - p * jno.np.trace(grad(v))
    - mu * dot(grad(phi), v)  # the capillary force
)
cahn_hilliard = (  # phi_t + u.grad phi = div(M grad mu), weakly
    (dt(phi) + dot(u, grad(phi))) * psi + MOBILITY * dot(grad(mu), grad(psi))
)
chemical_potential = mu * chi - LAM * (phi**3 - phi) / EPS**2 * chi - LAM * dot(grad(phi), grad(chi))
```

The mesh follows the interface: `remesh(criterion=...)` refines on any traced field, here $1-\phi^2$, evaluated on the
live state at every remesh with a fixed budget of unknowns:

```python
phi_now = phi.bind(x=x, y=y)
traj = fem.solve(
    adapt=jno.solve.remesh(criterion=1.0 - phi_now * phi_now, every=12, max_dofs=fem.dofs),  # follow the interface
    nonlinear=jno.solve.newton(direct=True),  # a sparse-direct Newton per step: the saddle needs it
)
```

## Result

17,747 unknowns, 150 steps, twelve remeshes. The bridge opens at $t=0.13$; the merged drop is stretched sideways,
overshoots to upright and is round to 2 % from $t=0.7$ on.

| | start | end |
|---|---|---|
| $\phi$ midway between the drops | $-0.901$ | $+1.033$ (one drop) |
| width / height of the liquid | 2.54 | 1.00 |
| liquid area $\int(1+\phi)/2$ | 0.15116 | 0.15285 (+1.12 %) |

Cahn–Hilliard conserves $\int\phi$ exactly on a fixed mesh: between remeshes the area is constant to
$6\times10^{-17}$, so the 1.12 % is the twelve state transfers.

**References.** D. Jacqmin, *J. Comput. Phys.* **155** (1999) 96–127. P. Yue, J. J. Feng, C. Liu & J. Shen,
*J. Fluid Mech.* **515** (2004) 293–317.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/droplet_merge_chns_2d.py:code"
    ```
