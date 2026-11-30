# Swift–Hohenberg pattern formation

<span class="tutorial-tag">spectral</span> [:material-download: `swift_hohenberg_spectral.py`](swift_hohenberg_spectral.py){ .tutorial-download download="swift_hohenberg_spectral.py" }

Tiny random noise grows into fingerprint-like labyrinths of rolls: the Swift–Hohenberg equation, a prototype for
convection rolls, animal coat patterns and crystal grain boundaries. The rolls are full of defects, half-integer
disclinations that glide and annihilate in pairs, so the labyrinth slowly straightens.

![Order parameter u in a periodic 44*pi square at 384x384 resolution, shaded on a symmetric pine-ivory-plum scale centred at u = 0: noise amplifies on |k| = 1 into labyrinthine fingerprint rolls whose defect count coarsens from 138 at t = 20 to 22 at t = 180.](swift_hohenberg_spectral.gif)

The computed $u$ on a $384\times384$ Fourier grid, 22 critical wavelengths across. The defect cores are found
afterwards from the computed field, by image analysis.

## The problem

$$\partial_t u = r\,u - (1 + \Delta)^2 u - u^3,\qquad r=0.28,$$

on a doubly periodic square. The linear growth rate $\sigma(k)=r-(1-k^2)^2$ amplifies only modes near the ring
$|\mathbf k|=1$. The equation is the gradient flow of the Lyapunov energy

$$F[u] = \int \left[\tfrac12 \bigl((1 + \Delta)u\bigr)^2 - \tfrac{r}{2}u^2 + \tfrac14 u^4\right]\mathrm dA, \qquad
\frac{\mathrm d F}{\mathrm d t} = -\int u_t^2\,\mathrm dA \le 0,$$

and a defect-free 1-D roll has $F/L^2=-r^2/6$ and rms amplitude $\sqrt{2r/3}$.

## The jNO code

The fourth-order partials go into the equation as they read, and `etdrk4()` integrates the whole linear operator
exactly in Fourier space. `jno.sp(dealias=2)` forms the cubic term on a grid padded to twice the size:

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

The energy is evaluated through the unknown's own Fourier basis: $(1+\Delta)$ is the factor $1-|\mathbf k|^2$ on the
coefficients, and the integral is the basis's quadrature:

```python
def energy(frame, c):
    one_plus_lap = np.real(np.asarray(basis.values((1.0 - K2) * c))).ravel()
    u_ = frame.ravel()
    return float(np.asarray(basis.integrate(0.5 * one_plus_lap**2 - 0.5 * R_PARAM * u_**2 + 0.25 * u_**4)))
```

## Result

![Left: Lyapunov free-energy density F[u]/L^2 decreasing monotonically from +1.48e-3 to -0.0113 toward the 1-D roll ground state -0.0131. Middle: total disclination cores falling from 138 at t = 20 to 22 at t = 180 with exact N_{+1/2} = N_{-1/2} balance. Right: azimuthal power spectrum P(k) peaking at k_c = 1 with a cubic 3*k_c harmonic.](swift_hohenberg_spectral_energy.png)

| check | computed | theory |
|---|---|---|
| energy density $F/L^2$ | non-increasing, $1.48\times10^{-3}\to-0.0113$ | above the 1-D roll's $-0.0131$ |
| disclinations | $138$ at $t=20$ $\to$ $22$ at $t=180$ | $N_{+1/2}=N_{-1/2}$ at every frame |
| dominant wavenumber | $1.0000$ | $k_c=1$ |
| rms amplitude | $0.411$ | 1-D roll $0.432$ |
| power at $k\ge4.5$ | $5.9\times10^{-13}$ | |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/meshes-solvers/swift_hohenberg_spectral.py:code"
    ```
