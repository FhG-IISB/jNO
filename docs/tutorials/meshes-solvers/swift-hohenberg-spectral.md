# Swift–Hohenberg pattern formation

<span class="tutorial-tag">spectral</span> [:material-download: `swift_hohenberg_spectral.py`](swift_hohenberg_spectral.py){ .tutorial-download download="swift_hohenberg_spectral.py" }

Seed a doubly-periodic square with tiny random noise and evolve the fourth-order Swift–Hohenberg equation — a prototype model for Rayleigh–Bénard rolls, biological morphogenesis, and crystal grain boundaries:

$$
\partial_t u = r\,u - (1 + \Delta)^2 u - u^3
$$

The linear symbol $\sigma(k) = r - (1 - k^2)^2$ amplifies only modes near the critical ring $|\mathbf k| = 1$ (wavelength $2\pi$) while damping every shorter wavelength at fourth order ($-k^4$). From featureless noise, the field erupts into fingerprint-like labyrinthine rolls populated by $+1/2$ hairpin caps and $-1/2$ Y-junction disclination cores that glide and annihilate in pairs. Because `jno.solve.etdrk4()` integrates arbitrary-order constant-coefficient spatial operators exactly in Fourier space, the entire $900$-step march to $t = 180$ runs at $\Delta t = 0.2$ — orders of magnitude beyond any explicit fourth-order CFL limit.

![Order parameter u in a periodic 44*pi square at 384x384 resolution, shaded on a symmetric pine-ivory-plum scale centred at u = 0: noise amplifies on |k| = 1 into labyrinthine fingerprint rolls whose defect count coarsens from 138 at t = 20 to 22 at t = 180.](swift_hohenberg_spectral.gif)

Each frame plots $u$ on a $384\times384$ Fourier grid ($22$ critical wavelengths across the box, $r = 0.28$), while the defect cores are found from the phase winding of the smoothed nematic tensor $\Psi_2 = \langle (u_x + i u_y)^2 \rangle_\sigma$. That tracking is image analysis of the computed field, done with numpy after the solve for the figure and its checks; it is not part of the jNO code shown.

## Fourth-order ETDRK4 with cubic dealiasing

In `jno.spectral`, fourth-order partials `u.xxxx`, `u.xxyy`, and `u.yyyy` are folded directly into the exact Fourier linear symbol of `etdrk4()`. Pairing the binding with `jno.sp(dealias=2)` evaluates the cubic nonlinearity $u^3$ on a $2\times$ Orszag-padded grid ($768\times768$) before projecting back to $384\times384$, eliminating cubic aliasing completely:

```python
u = U.bind(x=x, y=y, t=t, scheme=jno.sp(dealias=2))
lap = u.xx + u.yy
biharm = u.xxxx + 2 * u.xxyy + u.yyyy
ts = np.linspace(0.0, T, FRAMES)
uf = np.asarray(
    jno.spectral(
        [
            u.t + (1.0 - R_PARAM) * u + 2 * lap + biharm + u**3,
            U(x0, y0) - jax.numpy.asarray(u0.reshape(-1, 1)),
            U(xl, yl) - U(xr, yr),
            U(xb, yb) - U(xt, yt),
        ]
    ).solve(time=jno.solve.etdrk4(), save_ts=ts)
).reshape(FRAMES, N, N)
```

## Lyapunov energy decay and defect coarsening

The Swift–Hohenberg equation is the $L^2$ gradient flow of the Lyapunov free-energy functional

$$
F[u] = \int \left[\tfrac12 \bigl((1 + \Delta)u\bigr)^2 - \tfrac{r}{2}u^2 + \tfrac14 u^4\right]\mathrm dA, \qquad
\frac{\mathrm d F}{\mathrm d t} = -\int u_t^2\,\mathrm dA \le 0 .
$$

A defect-free 1-D roll $u = \sqrt{4r/3}\cos x$ attains free-energy density $F/L^2 = -r^2/6 = -0.0131$ and RMS amplitude $\sqrt{2r/3} = 0.432$. In 2-D, $+1/2$ and $-1/2$ disclinations hold the pattern slightly above the 1-D ground state while annihilating in charge-neutral pairs ($N_{+1/2} = N_{-1/2}$ by Poincaré–Hopf on $\mathbb{T}^2$):

![Left: Lyapunov free-energy density F[u]/L^2 decreasing monotonically from +1.48e-3 to -0.0113 toward the 1-D roll ground state -0.0131. Middle: total disclination cores falling from 138 at t = 20 to 22 at t = 180 with exact N_{+1/2} = N_{-1/2} balance. Right: azimuthal power spectrum P(k) peaking at k_c = 1 with a cubic 3*k_c harmonic.](swift_hohenberg_spectral_energy.png)

Measured over the $384\times384$ solve:

| diagnostic | measured | theory / check |
|---|---|---|
| Lyapunov free-energy density $F/L^2$ | `1.479e-03` $\to$ **`-0.0113`** | strictly non-increasing; above 1-D roll `-0.0131` |
| topological disclination cores | `138` ($t = 20$) $\to$ **`22`** ($t = 180$) | exact neutrality $N_{+1/2} = N_{-1/2} = 11$ at every frame |
| dominant wavenumber $k_{\text{peak}}$ | **`1.0000`** | $k_c = 1.0$ (within one Fourier bin $\Delta k = 1/22$) |
| RMS roll amplitude | **`0.411`** | 1-D weakly nonlinear roll $\sqrt{2r/3} = 0.432$ |
| high-wavenumber tail ($k \ge 4.5$) | **`5.91e-13`** | $< 10^{-9}$ of total power |

The energy is evaluated through the unknown's own Fourier basis: $(1+\Delta)$ is the factor $1-|\mathbf k|^2$ on the
coefficients, and the integral is the basis's quadrature:

```python
coeffs = [np.asarray(basis.coeffs(frame.ravel())) for frame in uf]


def energy(frame, c):
    one_plus_lap = np.real(np.asarray(basis.values((1.0 - K2) * c))).ravel()
    u_ = frame.ravel()
    return float(np.asarray(basis.integrate(0.5 * one_plus_lap**2 - 0.5 * R_PARAM * u_**2 + 0.25 * u_**4)))
```

## What to notice

- **No fourth-order stiffness penalty:** An explicit fourth-order method on this grid ($k_{\max} \approx 8.7$) would need $\Delta t \lesssim k_{\max}^{-4} \approx 2\times 10^{-4}$; `etdrk4()` takes $\Delta t = 0.2$ cleanly while keeping $F[u]$ strictly monotone.
- **Exact cubic dealiasing:** `jno.sp(dealias=2)` resolves the $3k_c$ harmonic cleanly (visible at $k = 3$ in the spectrum) while holding the $k \ge 4.5$ tail at $5.9\times 10^{-13}$.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/meshes-solvers/swift_hohenberg_spectral.py:code"
    ```
