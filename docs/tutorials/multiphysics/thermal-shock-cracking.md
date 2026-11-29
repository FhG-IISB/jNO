# Thermal shock: a quenched slab cracks into a network

<span class="tutorial-tag">FEM</span> [:material-download: `thermal_shock_cracking.py`](thermal_shock_cracking.py){ .tutorial-download download="thermal_shock_cracking.py" }

A hot ceramic slab is dipped in cold water. Its cooled face wants to shrink and is held by the hot material behind
it, so it is stretched until it cracks. Many short cracks start together, most of them stop, and a few run deep,
evenly spaced. Heat conduction, thermo-elasticity and a phase-field fracture model are one coupled term list,
marched through the quench.

![A slab of width 48 and depth 27 seen from the cooled edge at the bottom, the computed temperature drop in light yellow (unchanged) to teal (cooled by the full shock), and the damage in black where it is near one. At first a cold band forms along the bottom; at t = 9 seven short cracks stand in it, side by side; at t = 36 three have run well past the others; by t = 100 two cracks reach depths of about 24 and 21, a third about 13, and the rest stopped between 4 and 6.](thermal_shock_cracking.gif)

The temperature drop (yellow to teal) and the damage (black) of a slab quenched on its lower edge; lengths in units
of the damage length $\ell$.

## The problem

A strip of a wide slab in plane strain, rollers on the sides, quenched on its lower edge; non-dimensional, with the
thermal strain of the full shock $\alpha\Delta T=0.01$:

$$\dot T=\kappa\Delta T,\qquad \nabla\!\cdot\sigma=0,\qquad \sigma=\frac{\partial\psi}{\partial\varepsilon^e},\qquad
\varepsilon^e=\varepsilon(u)-(1+\nu)\,\alpha\Delta T\,T\,I,$$

$$\psi=\big((1-d)^2+\eta\big)\psi^+ + \psi^-,\qquad \frac{3G_c}{8}\Big(\frac{1}{\ell}+2\ell\,\nabla d\cdot\nabla q\Big) = 2(1-d)H,\qquad H=\max_t\psi^+ .$$

The damage is the AT1 phase field, following arXiv:1310.0501. The undamaged face stress,
$\sigma_0=E\alpha\Delta T/(1-\nu)=0.0143$, is 4.26 times the AT1 strength $\sigma_c=\sqrt{3EG_c/(8\ell)}$, so the cracks start
at once. The temperature of a half-space is $T=-\operatorname{erfc}\big(y/2\sqrt{\kappa t}\big)$.

## The jNO code

The stress is the derivative of the degraded energy, so the model is the energy:

```python
ee = eps(u) - (1 + NU) * STRAIN * T * jno.np.identity(2)
dev = ee - tr(ee) / 2 * jno.np.identity(2)
psi_p = 0.5 * K * pos(tr(ee)) ** 2 + mu * ddot(dev, dev)  # tensile energy: drives damage
psi_m = 0.5 * K * neg(tr(ee)) ** 2  # compressive energy: never degraded
sigma = jno.np.diff(((1 - dm) ** 2 + ETA) * psi_p + psi_m, ee)  # the stress is the energy derivative
```

The quench clock is the pseudo-time `tau` of the domain, uniform in $\sqrt t$. The heat equation is a backward-Euler
step on that grid, and the damage history uses `.i(-1)` and `.evolves`:

```python
dt = T_END * (2 * jno.np.maximum(tau, dtau) - dtau) * dtau  # t = T_END tau^2, so dt = T_END (tau^2 - (tau - dtau)^2)
heat = (T - T.i(-1)) / dt * S + KAPPA * dot(grad(T), grad(S))  # backward Euler
momentum = ddot(sigma, eps(v))
damage = 3 * GC / 8 * (q / ELL + 2 * ELL * dot(grad(dm), grad(q))) - 2 * (1 - dm) * Hs.i(-1) * q  # AT1
```

One term list, solved by a staggered sweep over the three coupled fields:

```python
fem = jno.fem(
    [
        heat,
        momentum,
        damage,
        Hs.evolves(jno.np.maximum(Hs.i(-1), psi_p)),  # irreversibility: a crack cannot heal
        dm.bounds(0.0, 1.0),
        T(*cold) - (-1.0 * jno.np.minimum(cold[-1] / dtau, 1.0)),  # the quench: the cold edge drops to -dT at once
        u(*sides)[0] - 0.0,  # rollers: a strip cut from an infinite slab
        u(*top)[1] - 0.0,  # the far edge holds the vertical position
    ]
)
alt = jno.solve.staggered([T, u, dm], max_sweeps=60, rtol=1e-6, atol=1e-9, direct=True)
traj = np.asarray(fem.solve(nonlinear=alt, linear=jno.solve.lu(backend="pardiso")))
```

## Result

40 336 unknowns, 100 steps:

| check | result |
|---|---|
| temperature at $t=4$ against the half-space erfc | within 0.009 |
| roller force in the first step against $\sigma_0\int\lvert T\rvert/W$ | 0.001774 / 0.001774 |

The cracks, counted as clusters of $d>0.5$ at five depths:

| depth | 4 | 6 | 10 | 14 | 20 |
|---|---|---|---|---|---|
| cracks | 7 | 4 | 3 | 2 | 2 |
| mean spacing | 6.9 | 12.0 | 16.0 | 24.0 | 24.0 |

The deep cracks relieve the stress in a band around them, and the neighbours between them stop. Nothing seeds the
pattern: its positions come from the mesh, so the number of deep cracks is what to read, not where they are.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/thermal_shock_cracking.py:code"
    ```
