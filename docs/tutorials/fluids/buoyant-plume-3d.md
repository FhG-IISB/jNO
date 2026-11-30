# A buoyant plume in 3-D: a smoke plume rolling up

<span class="tutorial-tag">spectral</span> [:material-download: `buoyant_plume_3d.py`](buoyant_plume_3d.py){ .tutorial-download download="buoyant_plume_3d.py" }

A heated patch warms the air above it. The warm air is lighter, so it rises, draws in cool air at its sides and
forms a narrow column topped by a rounded head: the mushroom of smoke over a fire. Once the head has gone, the stem
stays behind as a steady, laminar plume.

![Iso-surfaces of the temperature of a buoyant plume in a box: a thin grey translucent outer surface, a
translucent orange one inside it and a darker core. A rounded head rises from a heated disc at the bottom, with a
ring-shaped vortex inside it, and trails a narrow stem; when the head reaches the top the stem remains as a
steady column.](buoyant_plume_3d.gif)

Three levels of the computed temperature, $\theta=0.02,\ 0.1,\ 0.3$, the lowest one translucent.

## The problem

Boussinesq flow in a periodic box $1.6\times1.6\times3.2$, written with the Bernoulli pressure $P=p+|u|^2/2$:

$$
\begin{aligned}
\partial_t u + (\nabla\times u)\times u + \nabla P &= \nu\,\Delta u + A g\,(\theta-\langle\theta\rangle)\,\hat e_z - \sigma(z)\,u, \\
\nabla\cdot u &= 0, \\
\partial_t \theta + u\cdot\nabla \theta &= \kappa\,\Delta \theta + Q(x,y,z) - \sigma(z)\,\theta .
\end{aligned}
$$

$\theta$ is the temperature above ambient, $Ag=2$, $\nu=\kappa=5\cdot10^{-4}$. $Q$ is a Gaussian heater switched on
at $t=0$ in still air. An **absorbing layer** $\sigma(z)$ near the top cools and slows the fluid, so the plume
leaves the box instead of coming back in at the bottom. The buoyancy acts on $\theta$ about its box mean
$\langle\theta\rangle$: in a periodic box the mean of a body force would lift the whole fluid. Taking the divergence of the momentum equation gives the
pressure equation

$$\Delta P = -\nabla\cdot(\omega\times u) + A g\,\partial_z\theta - \nabla\cdot(\sigma u),\qquad \omega=\nabla\times u .$$

## The jNO code

Five Fourier unknowns on one box, the vorticity and $\omega\times u$ written out from the derivatives, the heater
and the absorbing layer as expressions of the coordinates, and ETDRK4 with 3/2 dealiasing:

```python
sp = jno.sp(dealias=3 / 2)
u1, u2, u3, th = (F.bind(x=x, y=y, z=z, t=t, scheme=sp) for F in Q)
P = Pr.bind(x=x, y=y, z=z, scheme=sp)
lap = lambda f: f.xx + f.yy + f.zz
w1, w2, w3 = u3.y - u2.z, u1.z - u3.x, u2.x - u1.y  # the vorticity curl(u)
f1, f2, f3 = w2 * u3 - w3 * u2, w3 * u1 - w1 * u3, w1 * u2 - w2 * u1  # w x u
sigma = SIG0 * (1 + jno.np.tanh((z - ZA) / WA)) / 2  # the absorbing layer: it also damps the velocity
heat = Q0 * jno.np.exp(-((x - LXY / 2) ** 2 + (y - LXY / 2) ** 2) / RADIUS**2 - ((z - ZS) / THICK) ** 2)
sol = jno.spectral(
    [
        u1.t + f1 + P.x - NU * lap(u1) + sigma * u1,
        u2.t + f2 + P.y - NU * lap(u2) + sigma * u2,
        u3.t + f3 + P.z - NU * lap(u3) - AG * (th - th.mean) + sigma * u3,  # hot fluid rises, the box does not
        th.t + u1 * th.x + u2 * th.y + u3 * th.z - KAPPA * lap(th) - heat + sigma * th,
        lap(P) + f1.x + f2.y + f3.z - AG * th.z + (sigma * u1).x + (sigma * u2).y + (sigma * u3).z,
        P.mean,
        *[F(*ci) - jax.numpy.asarray(q0[:, [i]]) for i, F in enumerate(Q)],
        *[F(*lo) - F(*hi) for F in (*Q, Pr) for lo, hi in pairs],  # periodic in x, y and z
    ]
).solve(time=jno.solve.etdrk4(), save_ts=np.linspace(0.0, T, nsaves))
```

## Result

$81\times81\times161$ nodes, up to $t=14$. The script asserts:

| check | result |
|---|---|
| heat budget $\frac{\mathrm d}{\mathrm dt}\int\theta=\int Q-\int\sigma\theta$ at every saved time | $3\cdot10^{-5}$ of the heat supplied |
| $\max\lvert\nabla\cdot u\rvert$ | $3.3\cdot10^{-13}$ |
| box mean of the vertical velocity | $4.8\cdot10^{-16}$ |

Of the heat supplied, $0.0532$ is stored in the box at the end and $0.1863$ has left through the absorbing layer.
The head climbs from $z=0.7$ at $t=1.2$ to $2.4$ at $t=3.5$ and leaves the box at $t\approx4.7$; from $t=5$ on the
stem is steady.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/buoyant_plume_3d.py:code"
    ```
