# Kelvin–Helmholtz instability in a channel

<span class="tutorial-tag">spectral</span> [:material-download: `kelvin_helmholtz_spectral.py`](kelvin_helmholtz_spectral.py){ .tutorial-download download="kelvin_helmholtz_spectral.py" }

Two streams slide past each other in a channel. The thin layer between them is unstable: a small wave on it grows,
the layer rolls up into two cat's-eye vortices, the two vortices pair, and what is left is one large vortex held
between the walls. The channel is periodic along the flow and walled across it, so the solution is a Fourier series
in $x$ times Chebyshev polynomials in $y$.

![Vorticity in a periodic channel 4 x 2, shaded from warm ivory (omega = 0) through teal to deep cobalt (omega = -8): the shear layer rolls into two cat's-eye billows by t = 3.2, the two pair near t = 6.2, and by t = 16 a single vortex fills the channel between the walls.](kelvin_helmholtz_spectral.gif)

The computed vorticity $\omega$ from $t=0$ to $16$, evaluated from the $48\times29$ Fourier × Chebyshev expansion on a
fine uniform grid.

## The problem

The vorticity–streamfunction form of the Navier–Stokes equations in the channel $[0,4)\times[-1,1]$:

$$
\partial_t \omega + \psi_y \omega_x - \psi_x \omega_y = \frac{1}{\mathrm{Re}}\Delta\omega, \qquad
\Delta\psi = -\omega, \qquad
\mathbf u = (\psi_y,\,-\psi_x),
$$

with $\mathrm{Re}=600$, periodic in $x$, and free-slip walls at $y=\pm1$: $\omega=0$ and $\psi=\psi_\text{wall}$. The
initial flow is the shear layer $u_0=\tanh(y/\delta)$, $\delta=0.16$, with a small wave at the fastest-growing
wavenumber $k_2=4\pi/L_x$ and a weaker one at half of it, $k_1=2\pi/L_x$, which drives the pairing.

## The jNO code

`space=("fourier", "chebyshev")` gives one unknown periodic in $x$ and on Gauss–Lobatto nodes in $y$. The wall
conditions are rows on the `bottom` and `top` nodes, the periodic ties close the $x$ axis, and BDF2 marches the
coupled pair with `jno.precond.spectral()`, a block inverse per Fourier mode built once before the march:

```python
sch = jno.sp(dealias=3 / 2)
w = W.bind(x=x, y=y, t=t, scheme=sch)
psi = Psi.bind(x=x, y=y, scheme=sch)

wf, psif = jno.spectral(
    [
        w.t + psi.y * w.x - psi.x * w.y - (1.0 / RE) * (w.xx + w.yy),
        psi.xx + psi.yy + w,
        W(x0, y0) - jax.numpy.asarray(w0.reshape(-1, 1)),
        W(xb, yb) - 0.0,
        W(xt, yt) - 0.0,
        Psi(xb, yb) - psi_wall,
        Psi(xt, yt) - psi_wall,
        W(xl, yl) - W(xr, yr),
        Psi(xl, yl) - Psi(xr, yr),
    ]
).solve(time=jno.solve.bdf2(), precond=jno.precond.spectral(), save_ts=ts)
```

`W.basis(wf[k], xq, yq)` evaluates the expansion at any points, which is how the animation is drawn.

## Result

140 BDF2 steps to $t=16$ on $48\times29$ modes:

| check | result |
|---|---|
| vertical kinetic energy $E_v=\tfrac12\int v^2\,\mathrm dA$ | $4.7\times10^{-3}$ at $t=0.23$, peak $0.480$ at $t=6.2$ |
| wall vorticity $\lvert\omega\rvert$ at the end | $1.2\times10^{-32}$ |
| highest Fourier mode / largest, at the peak | $3.6\times10^{-4}$ |
| highest Chebyshev mode / largest, at the peak | $2.6\times10^{-3}$ |

![Left: the vertical kinetic energy on a log scale, growing through the roll-up and peaking at t = 6.2 when the two vortices pair. Right: the amplitude of each Fourier mode (x) and Chebyshev mode (y) of the vorticity at that instant, divided by the largest, falling to 3.6e-4 and 2.6e-3.](kelvin_helmholtz_spectral_modes.png)

Left: $E_v$ over time. Right: the mode amplitudes of $\omega$ along each axis at the peak, where the gradients are
steepest; the Fourier modes fall by more than three decades, the Chebyshev modes by more than two.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/kelvin_helmholtz_spectral.py:code"
    ```
