# Taylor-Green vortex: breakdown to turbulence

<span class="tutorial-tag">spectral</span> [:material-download: `taylor_green_vortex_3d.py`](taylor_green_vortex_3d.py){ .tutorial-download download="taylor_green_vortex_3d.py" }

A smooth array of counter-rotating vortices fills a periodic cube. Within a few turnover times the vortex sheets roll up, stretch and break into tangled vortex tubes, and the kinetic energy drains into small scales until viscosity removes it: the classic route from a smooth 3-D flow to turbulence. The flow starts from

$$
\mathbf u_0 = (\sin x\cos y\cos z,\; -\cos x\sin y\cos z,\; 0) \quad\text{in } [0, 2\pi)^3, \qquad \mathrm{Re} = 1/\nu = 400 .
$$

![Iso-surfaces of the vorticity magnitude |w| in the periodic cube 0 to 2 pi, at the levels 1 (translucent blue), 3.5 (green) and 7 (vermillion), with the camera fixed, from t = 0 to t = 12: sheets of vorticity roll up into tubes around t = 5 and break into a tangle of thin tubes near the peak of the dissipation at t = 8.7.](taylor_green_vortex_3d.gif)

Each frame draws three level sets of the computed vorticity magnitude $|\boldsymbol\omega|$ (the same three values in every frame), rendered with Blender. The surfaces are the level sets of the computed Fourier-node values, interpolated linearly in each grid cell; nothing is smoothed.

## Velocity and pressure on a Fourier grid

The velocity components and the pressure $P = p + |\mathbf u|^2/2$ are four Fourier unknowns on $95^3$ nodes (an odd number: with an even number the divergence of the velocity grows on the Nyquist planes). The equations are the rotation form of Navier-Stokes with the pressure Poisson equation that keeps $\nabla\cdot\mathbf u = 0$:

$$
\partial_t\mathbf u + \boldsymbol\omega\times\mathbf u + \nabla P = \nu\Delta\mathbf u,\qquad
\Delta P = -\nabla\cdot(\boldsymbol\omega\times\mathbf u),\qquad \boldsymbol\omega = \nabla\times\mathbf u .
$$

The binding `jno.sp(dealias=3 / 2)` forms the quadratic product $\boldsymbol\omega\times\mathbf u$ on a grid padded by half (Orszag's rule), so no aliasing error enters; `jno.solve.etdrk4()` integrates the viscous term exactly and the rest with fourth-order exponential time differencing, 1200 steps of $\Delta t = 0.01$ to $t = 12$, in four marches of 300 steps (the saved states are kept per march).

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

The divergence is written out as `f1.x + f2.y + f3.z`: the `.div()` of a vector expression does not yet return what this needs (git-bug 749ca76).

## Energy, dissipation and symmetry

![Left: kinetic energy E/E0 against time, falling to 29 % at t = 12. Middle: the dissipation rate, the curve 2 nu Z and the markers -dE/dt, which lie on it, with the time of the peak marked. Right: the dissipation spectrum 2 nu k^2 E(k) against the shell wavenumber at t = 4, 6 and at the peak, spread over all shells and falling steeply towards the highest.](taylor_green_vortex_3d_budget.png)

With $E = \tfrac12\langle|\mathbf u|^2\rangle$ and $Z = \tfrac12\langle|\boldsymbol\omega|^2\rangle$ (means over the cube), integrating the momentum equation gives an exact identity, $\mathrm{d}E/\mathrm{d}t = -2\nu Z$: the pressure and the nonlinear term do no net work in a periodic box. For this initial field $E_0 = 1/8$ and $Z_0 = 3/8 = 3E_0$ exactly. The script checks both, the budget $E(t) - E_0 = -2\nu\int_0^t Z\,\mathrm{d}t'$ at every saved time (the integral of a cubic spline through the saved $Z$), the divergence, and a symmetry. The flow keeps the mirror symmetries of the initial field about the planes $x=0$, $y=0$, $z=0$ (the normal velocity flips sign, the tangential components do not); the script measures how far the computed velocity is from them in every state.

```python
budget = abs(E - E[0] + 2 * NU * CubicSpline(ts, Z).antiderivative()(ts)).max() / E[0]
```

| check | value |
|---|---|
| $E_0$, $Z_0$ | $0.1250$, $0.3750 = 3E_0$ |
| energy budget, largest relative residual over the 61 saved times | $2.9\times10^{-7}$ |
| $\max\lvert\nabla\cdot\mathbf u\rvert$ | $7.9\times10^{-14}$ |
| largest mirror-symmetry violation | $1.6\times10^{-13}$ |
| peak dissipation $2\nu Z$ | $0.01098$ at $t = 8.7$ (a broad maximum between $t\approx 6$ and $9$) |
| $E$ at $t = 12$ | $0.0366$ (29 % of $E_0$) |

The vorticity peaks grow from $|\boldsymbol\omega|_{\max} = 2$ to about 15 while the enstrophy rises almost six-fold: vortex stretching feeds the small scales, which dissipate the energy. The published Taylor-Green curves at $\mathrm{Re}=1600$ show the same sequence with a sharper dissipation peak; no published number is compared here.

## Is $95^3$ enough?

A pseudo-spectral run must resolve the dissipation range. At the peak the highest shell $k_{\max} = 47$ gives $k_{\max}\eta = 1.62$ with the Kolmogorov length $\eta = (\nu^3/\varepsilon)^{1/4}$, and the dissipation spectrum above falls by a factor of about 180 from its maximum to the last shell; the shells beyond $\tfrac23k_{\max}$ carry $2.1\%$ of the dissipation. The script asserts $k_{\max}\eta > 1.4$ and a tail below $3\%$. At $\mathrm{Re}=600$ the same grid gave $k_{\max}\eta = 1.18$ and a tail of $7\%$: too coarse, which is why this page uses $\mathrm{Re}=400$.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/taylor_green_vortex_3d.py:code"
    ```
