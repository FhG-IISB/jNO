# Decaying 2-D turbulence on a periodic box

<span class="tutorial-tag">spectral</span> [:material-download: `turbulence_2d_spectral.py`](turbulence_2d_spectral.py){ .tutorial-download download="turbulence_2d_spectral.py" }

Stir a thin layer of fluid and let it go. In two dimensions turbulence runs both ways at once: enstrophy cascades
down to small scales, where thin spiral filaments are wiped out by viscosity, while energy flows up into ever
larger vortices that merge until they fill the box.

![Vorticity omega in a periodic 2*pi square at 384x384 resolution, shaded on a symmetric teal-cream-bronze BrBG_r scale: smooth initial patches around k0 = 7.5 wind into crisp thin spiral filaments (peaking near t = 4.5) and successively merge into larger monopole and dipole vortices out to t = 24.](turbulence_2d_spectral.gif)

The computed vorticity on a $384\times384$ Fourier grid, on one fixed colour scale.

## The problem

Vorticity–streamfunction form on $[0,2\pi)^2$, $\nu=10^{-4}$, from a ring of modes around $k_0=7.5$:

$$
\partial_t \omega + (\mathbf u\cdot\nabla)\omega = \nu \Delta \omega, \qquad
\Delta \psi = -\omega, \qquad
\mathbf u = (\partial_y\psi,\,-\partial_x\psi) .
$$

The energy $E=\tfrac12\int\psi\omega$ and the enstrophy $Z=\tfrac12\int\omega^2$ obey $\mathrm dE/\mathrm dt=-2\nu Z$.

## The jNO code

Two Fourier unknowns; the Jacobian $\psi_y\omega_x-\psi_x\omega_y$ is formed on a 3/2 padded grid, and `psi.mean`
fixes the constant of $\psi$:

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
```

`etdrk4()` integrates the diffusion exactly and solves $\Delta\psi=-\omega$ mode by mode at every stage.

## Result

![Left: isotropic 1-D kinetic energy spectrum E(k) on log-log axes at t = 0, peak palinstrophy t = 4.5 (with a slope -3 reference triangle), and t = 24 showing energy piling into k = 1..3. Right: normalised time histories of kinetic energy E/E0, enstrophy Z/Z0, and palinstrophy P/P_max.](turbulence_2d_spectral_spectrum.png)

| quantity | $t=0$ | $t=24$ |
|---|---|---|
| energy $E$ | 3.000 | 2.616 (87 % kept) |
| enstrophy $Z$ | 163.2 | 33.4 (20 % kept) |
| energy in the mode $k=2$ | $2.04\times10^{-3}$ | 1.25 |

The energy balance $(E_T-E_0)+2\nu\int Z\,dt$ closes to $1.9\times10^{-5}$ of $E_0$. The spectrum at peak palinstrophy
($t=4.5$) follows the $k^{-3}$ of the enstrophy cascade.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/turbulence_2d_spectral.py:code"
    ```
