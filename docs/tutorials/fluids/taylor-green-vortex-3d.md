# Taylor–Green vortex: breakdown to turbulence

<span class="tutorial-tag">spectral</span> [:material-download: `taylor_green_vortex_3d.py`](taylor_green_vortex_3d.py){ .tutorial-download download="taylor_green_vortex_3d.py" }

A smooth array of counter-rotating vortices fills a periodic cube. Within a few turnover times the vortex sheets
roll up, stretch and break into tangled tubes, and the kinetic energy drains into small scales until viscosity
removes it: the classic route from a smooth 3-D flow to turbulence.

![Iso-surfaces of the vorticity magnitude |w| in the periodic cube 0 to 2 pi, at the levels 1 (translucent blue), 3.5 (green) and 7 (vermillion), with the camera fixed, from t = 0 to t = 12: sheets of vorticity roll up into tubes around t = 5 and break into a tangle of thin tubes near the peak of the dissipation at t = 8.7.](taylor_green_vortex_3d.gif)

Three levels of the computed vorticity magnitude $|\boldsymbol\omega|$, the same in every frame.

## The problem

Navier–Stokes in rotation form on $[0,2\pi)^3$, with the Bernoulli pressure $P=p+|\mathbf u|^2/2$, at
$\mathrm{Re}=1/\nu=400$:

$$
\partial_t\mathbf u + \boldsymbol\omega\times\mathbf u + \nabla P = \nu\Delta\mathbf u,\qquad
\Delta P = -\nabla\cdot(\boldsymbol\omega\times\mathbf u),\qquad
\mathbf u_0 = (\sin x\cos y\cos z,\; -\cos x\sin y\cos z,\; 0) .
$$

With $E=\tfrac12\langle|\mathbf u|^2\rangle$ and $Z=\tfrac12\langle|\boldsymbol\omega|^2\rangle$, the pressure and the
nonlinear term do no net work in a periodic box, so exactly

$$\frac{\mathrm dE}{\mathrm dt} = -2\nu Z,\qquad E_0=\tfrac18,\quad Z_0=3E_0 .$$

## The jNO code

Three velocity components and the pressure are four Fourier unknowns on $95^3$ nodes. `jno.sp(dealias=3 / 2)` forms
the product $\boldsymbol\omega\times\mathbf u$ on a grid padded by half, and `etdrk4()` integrates the viscous term
exactly:

```python
sp = jno.sp(dealias=3 / 2)
u1, u2, u3 = (U.bind(x=x, y=y, z=z, t=t, scheme=sp) for U in Us)
P = Pr.bind(x=x, y=y, z=z, scheme=sp)
lap = lambda f: f.xx + f.yy + f.zz
w1, w2, w3 = u3.y - u2.z, u1.z - u3.x, u2.x - u1.y  # the vorticity curl(u)
f1, f2, f3 = w2 * u3 - w3 * u2, w3 * u1 - w1 * u3, w1 * u2 - w2 * u1  # w x u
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

## Result

![Left: kinetic energy E/E0 against time, falling to 29 % at t = 12. Middle: the dissipation rate, the curve 2 nu Z and the markers -dE/dt, which lie on it, with the time of the peak marked. Right: the dissipation spectrum 2 nu k^2 E(k) against the shell wavenumber at t = 4, 6 and at the peak, spread over all shells and falling steeply towards the highest.](taylor_green_vortex_3d_budget.png)

| check | value |
|---|---|
| $E_0$, $Z_0$ | $0.1250$, $0.3750 = 3E_0$ |
| energy budget $E(t)-E_0+2\nu\int_0^t Z$, largest relative residual | $2.9\times10^{-7}$ |
| $\max\lvert\nabla\cdot\mathbf u\rvert$ | $7.9\times10^{-14}$ |
| mirror symmetry about $x=0$, $y=0$, $z=0$, largest violation | $1.6\times10^{-13}$ |
| resolution at peak dissipation, $k_{\max}\eta$ | 1.62 |

The dissipation peaks at $2\nu Z=0.01098$ at $t=8.7$, and by $t=12$ the energy is down to 29 % of $E_0$.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/taylor_green_vortex_3d.py:code"
    ```
