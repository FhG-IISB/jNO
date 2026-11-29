# Leapfrogging vortex rings

<span class="tutorial-tag">spectral</span> [:material-download: `leapfrogging_vortex_rings_3d.py`](leapfrogging_vortex_rings_3d.py){ .tutorial-download download="leapfrogging_vortex_rings_3d.py" }

Two smoke rings travel one behind the other along the same axis. Each ring's flow squeezes the ring behind it
and widens the one ahead, so the rear ring shrinks, speeds up and slips through the front one; then the roles swap
and it happens again. After two passes the cores overlap and the pair merges into one ring.

![Two vortex rings drawn as iso-surfaces of the vorticity magnitude (orange inside, translucent blue outside) from t = 0 to t = 12: the rear ring contracts and slips through the front ring, then the roles swap and it happens again, before the two rings merge into one.](leapfrogging_vortex_rings_3d.gif)

Two levels of the vorticity magnitude $|\omega|$, computed from the saved velocity, in a window that moves with
the rings.

## The problem

Incompressible Navier–Stokes in a triply periodic box $5\times5\times7.5$, written with $\omega=\nabla\times u$ and
the Bernoulli pressure $P=p+|u|^2/2$:

$$u_t + \omega\times u + \nabla P = \nu\,\Delta u, \qquad \Delta P = -\nabla\cdot(\omega\times u),$$

so $\nabla\cdot u=0$ is carried by the pressure equation. The rings have circulation $\Gamma=2$, radius $R=1$, a
Gaussian core of size $a=0.15$, and start $1.5$ apart; $\nu=5\times10^{-4}$. A single thin ring moves at
Saffman's speed

$$U = \frac{\Gamma}{4\pi R}\left(\ln\frac{8R}{a} - 0.558\right).$$

## The jNO code

Three velocity components and the pressure are four Fourier unknowns. $\omega\times u$ is written out from the
derivatives, `P.mean` fixes the pressure constant, and the periodic ties close the box:

```python
sol = jno.spectral(
    [
        u1.t + f1 + P.x - NU * lap(u1),
        u2.t + f2 + P.y - NU * lap(u2),
        u3.t + f3 + P.z - NU * lap(u3),
        lap(P) + f1.x + f2.y + f3.z,  # Delta P = -div(w x u)
        P.mean,
        *[U(*ci) - jax.numpy.asarray(u0[:, [i]]) for i, U in enumerate(Us)],
        *[F(*lo) - F(*hi) for F in (*Us, Pr) for lo, hi in pairs],  # periodic in x, y and z
    ]
).solve(time=jno.solve.etdrk4(), save_ts=np.linspace(0.0, T, nsaves))
```

The viscous term is linear with constant coefficients, so `etdrk4()` integrates it exactly and only $\omega\times u$
is stepped.

## Result

$85\times85\times121$ Fourier modes, up to $t=12$. The script asserts:

| check | result |
|---|---|
| single ring in a box twice as wide, against Saffman | $0.5403$ against $0.5441$ ($-0.7\,\%$) |
| distance the centroid travels against the integral of its computed speed | $2.8745$ against $2.8706$ |
| energy budget $E(t_1)-E(t_0)+\nu\int\!\!\int\lvert\omega\rvert^2$ | $1.2\times10^{-4}$ relative |
| $\max\lvert\nabla\cdot u\rvert$ at every saved state | $3.4\times10^{-13}$ |

The rear ring overtakes the front one twice, at about $t=4$ and $t=8.7$, with radii between $0.53$ and $1.29$.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/leapfrogging_vortex_rings_3d.py:code"
    ```
