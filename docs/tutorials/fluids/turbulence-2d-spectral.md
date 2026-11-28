# Decaying 2-D turbulence on a periodic box

<span class="tutorial-tag">spectral</span> [:material-download: `turbulence_2d_spectral.py`](turbulence_2d_spectral.py){ .tutorial-download download="turbulence_2d_spectral.py" }

Stir an incompressible 2-D fluid at intermediate scales and release it in a doubly-periodic box: unlike 3-D turbulence, two quadratic invariants — kinetic energy $E$ and enstrophy $Z$ — steer the nonlinear cascade in opposite directions at once:

$$
\partial_t \omega + (\mathbf u\cdot\nabla)\omega = \nu \Delta \omega, \qquad
\Delta \psi = -\omega, \qquad
\mathbf u = (\partial_y\psi,\,-\partial_x\psi)
$$

Fine vorticity sheets roll up into thin spiral filaments whose enstrophy cascades to the viscous scale ($E(k)\propto k^{-3}$), while like-sign cores merge and transfer kinetic energy upscale into box-filling coherent vortices. Both regimes come out of a single `jno.spectral` solve marched with fourth-order exponential time differencing (`jno.solve.etdrk4()`).

![Vorticity omega in a periodic 2*pi square at 384x384 resolution, shaded on a symmetric teal-cream-bronze BrBG_r scale: smooth initial patches around k0 = 7.5 wind into crisp thin spiral filaments (peaking near t = 4.5) and successively merge into larger monopole and dipole vortices out to t = 24.](turbulence_2d_spectral.gif)

Each frame plots the computed vorticity $\omega$ on a $384\times384$ Fourier grid (colour scale fixed symmetrically across all frames; bottom-left bar shows unit length). Nothing is smoothed or interpolated between saved instants.

## Vorticity–streamfunction with 3/2 dealiasing

In 2-D incompressible flow, pressure and incompressibility condense into a single scalar Poisson equation $\Delta\psi = -\omega$ for the streamfunction $\psi$. Naming `space=("fourier", "fourier")` fixes a periodic uniform grid on $[0, 2\pi)^2$ and pairing the bindings with `jno.sp(dealias=3/2)` evaluates the quadratic Jacobian $\psi_y \omega_x - \psi_x \omega_y$ on a $576\times576$ Orszag-padded grid before truncating back to $384\times384$:

```python
dealiased = jno.sp(dealias=3 / 2)
w, psi = W.bind(x=x, y=y, t=t, scheme=dealiased), Psi.bind(x=x, y=y, scheme=dealiased)
ts = np.linspace(0.0, T, FRAMES)
fields = jno.spectral(
    [
        w.t + psi.y * w.x - psi.x * w.y - NU * (w.xx + w.yy),
        psi.xx + psi.yy + w,
        psi.mean,
        W(x0, y0) - jax.numpy.asarray(w0.reshape(-1, 1)),
        *[U(*lo) - U(*hi) for U in (W, Psi) for lo, hi in (((xl, yl), (xr, yr)), ((xb, yb), (xt, yt)))],
    ]
).solve(time=jno.solve.etdrk4(), save_ts=ts)
wf, psif = (np.asarray(f) for f in fields)
```

`psi.mean` fixes the periodic $k = 0$ gauge mode of $\psi$. `jno.solve.etdrk4()` keeps the state in Fourier coefficient space for the entire `12,000`-step march, integrating the linear diffusion $-\nu\Delta\omega$ exactly via Kassam–Trefethen contour $\varphi$-functions while solving $\Delta\psi = -\omega$ mode by mode at every RK stage.

## Dual cascade and dissipation budget

Starting from a narrow Gaussian wavenumber ring peaked at $k_0 = 7.5$ with initial kinetic energy $E_0 = \tfrac12\int \psi\omega\,dA = 3.000$ and enstrophy $Z_0 = \tfrac12\int\omega^2\,dA = 163.2$ ($\nu = 10^{-4}$, $\Delta t = 2\times 10^{-3}$ to $t = 24$):

![Left: isotropic 1-D kinetic energy spectrum E(k) on log-log axes at t = 0, peak palinstrophy t = 4.5 (with a slope -3 reference triangle), and t = 24 showing energy piling into k = 1..3. Right: normalised time histories of kinetic energy E/E0, enstrophy Z/Z0, and palinstrophy P/P_max.](turbulence_2d_spectral_spectrum.png)

Measured over the $384\times 384$ GPU solve (`85 s` total with compilation):

| diagnostic | at $t = 0$ | peak / final | check |
|---|---|---|---|
| kinetic energy $E$ | `3.000` | `2.616` at $t = 24$ (**87.2 %** retained) | $E_{\text{end}}/E_0 > 0.80$ |
| enstrophy $Z$ | `163.2` | `33.4` at $t = 24$ (**20.5 %** left) | $Z_{\text{end}}/Z_0 < 0.25$ |
| palinstrophy $P = \tfrac12\int|\nabla\omega|^2\,dA$ | `10,209.7` | `67,928.1` at $t = 4.5$ | $6.7\times$ filament-stretching peak |
| energy dissipation balance | — | $\|(E_T - E_0) + 2\nu\int Z\,dt\| / E_0$ | **`1.94e-05`** ($< 5\times 10^{-4}$) |
| inverse cascade ($k \le 3$ energy) | — | $k=2$: `2.04e-03` $\to$ `1.25` | **`144.7×`** upscale growth ($> 20\times$) |

## What to notice

- **Exact algebraic condensation:** Unlike the mixed velocity–pressure saddle solves in FEM, $\Delta\psi = -\omega$ is diagonal per Fourier wavenumber, so condensing $\psi$ out of every ETDRK4 stage costs $O(N^2)$ scalar divides.
- **Selective decay:** Enstrophy cascades to high wavenumbers where viscosity damps nearly $80\%$ of it away, forming the $k^{-3}$ slope visible at $t = 4.5$, while kinetic energy loses less than $13\%$ and condenses into large-scale vortices.
- **No Nyquist pile-up:** `dealias=3/2` eliminates quadratic aliasing error cleanly; at peak palinstrophy the resolved high-$k$ tail holds $0.26\%$ of the total enstrophy.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/turbulence_2d_spectral.py:code"
    ```
