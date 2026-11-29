# Rayleigh–Taylor instability in 3-D: mushrooms of heavy fluid

<span class="tutorial-tag">spectral</span> [:material-download: `rayleigh_taylor_3d.py`](rayleigh_taylor_3d.py){ .tutorial-download download="rayleigh_taylor_3d.py" }

Put heavy fluid on top of light fluid and the interface cannot stay flat: every ripple lets heavy fluid sink and
light fluid rise, so the ripple grows. The tips of the falling heavy fluid roll up into **mushroom caps**, light
fluid pushes up between them, and the plumes interpenetrate. The first stage is checked against the exact growth
rate of the linearised problem.

![The mid-density surface of the Rayleigh-Taylor instability in a periodic box, seen from a low camera. It starts
as a gently rippled sheet; heavy fluid (surface seen from the heavy side: orange) falls in columns whose tips roll
into mushroom caps, while light fluid (seen from the light side: blue) rises between them; the caps and columns
interpenetrate.](rayleigh_taylor_3d.gif)

The level set $s=0$ of the computed density, halfway between the two fluids: orange on the side facing the heavy
fluid, blue on the light side.

## The problem

Boussinesq flow in a periodic box $1\times1\times3$, with the density $s\in[-1,1]$ (heavy: $s=+1$) and the Bernoulli
pressure $P=p+|u|^2/2$:

$$
\begin{aligned}
\partial_t u + (\nabla\times u)\times u + \nabla P &= \nu\,\Delta u - A g\, s\,\hat e_z, \\
\nabla\cdot u &= 0, \\
\partial_t s + u\cdot\nabla s &= \kappa\,\Delta s,
\end{aligned}
$$

with $Ag=1$ and $\nu=\kappa=5\cdot10^{-4}$. The divergence of the momentum equation gives the pressure equation
$\Delta P = -\nabla\cdot(\omega\times u) - A g\,\partial_z s$. A heavy slab fills the middle half of the box; its
lower face is the unstable interface.

For a small ripple $e^{ikx+\sigma t}$ of the frozen profile $s_0(z)$, with $L=\partial_z^2-k^2$, the linearised
equations are an eigenvalue problem for the growth rate $\sigma$:

$$
\sigma\,L\hat w = \nu L^2\hat w + A g k^2\hat s,\qquad
\sigma\,\hat s = -s_0'(z)\,\hat w + \kappa L\hat s .
$$

For $\nu=\kappa=0$ and a sharp step it gives $\sigma=\sqrt{Agk}$.

## The jNO code

Three velocity components, the density and the pressure are five Fourier unknowns. The buoyancy is the plain term
`+ AG * s`, the pressure row is the divergence of the momentum rows, and ETDRK4 integrates the linear part exactly:

```python
sp = jno.sp(dealias=3 / 2)
u1, u2, u3, s = (F.bind(x=x, y=y, z=z, t=t, scheme=sp) for F in Q)
P = Pr.bind(x=x, y=y, z=z, scheme=sp)
lap = lambda f: f.xx + f.yy + f.zz
w1, w2, w3 = u3.y - u2.z, u1.z - u3.x, u2.x - u1.y  # the vorticity curl(u)
f1, f2, f3 = w2 * u3 - w3 * u2, w3 * u1 - w1 * u3, w1 * u2 - w2 * u1  # w x u
sol = jno.spectral(
    [
        u1.t + f1 + P.x - NU * lap(u1),
        u2.t + f2 + P.y - NU * lap(u2),
        u3.t + f3 + P.z - NU * lap(u3) + AG * s,  # buoyancy: heavy fluid (s > 0) is pulled down
        s.t + u1 * s.x + u2 * s.y + u3 * s.z - kappa * lap(s),
        lap(P) + f1.x + f2.y + f3.z + AG * s.z,  # Delta P = -div(w x u) - A g s_z
        P.mean,
        *[F(*ci) - jax.numpy.asarray(q0[:, [i]]) for i, F in enumerate(Q)],
        *[F(*lo) - F(*hi) for F in (*Q, Pr) for lo, hi in pairs],  # periodic in x, y and z
    ]
).solve(time=jno.solve.etdrk4(), save_ts=np.linspace(0.0, T, nsaves))
```

The same `march` runs the one-mode check in a thin box and the full 3-D run.

## Result

**One mode**, wavelength 0.5 ($k=4\pi$), amplitude $2\cdot10^{-4}$: after $t=1.2$ the measured growth rate is
$2.980$ against the eigenvalue $2.973$ (largest difference $0.3\,\%$). Both lie below the inviscid sharp-interface
$\sqrt{Agk}=3.545$, by the effect of the interface width and the viscosity.

**The 3-D run**, $73\times73\times221$ nodes, six random-phase modes in the initial ripple:

| check | result |
|---|---|
| energy: $E_k+E_p$ against the viscous dissipation $\nu\int\lvert\omega\rvert^2$ | $1.4\cdot10^{-5}$ of the potential energy released |
| mean density | conserved to $1.2\cdot10^{-17}$ |
| $\max\lvert\nabla\cdot u\rvert$ | $1.9\cdot10^{-13}$ |

$E_k$ grows to $0.117$ while $E_p$ falls from $0.020$ to $-0.125$.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/rayleigh_taylor_3d.py:code"
    ```
