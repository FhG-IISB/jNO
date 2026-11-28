# A wave packet through a double slit

<span class="tutorial-tag">spectral</span> [:material-download: `schrodinger_double_slit.py`](schrodinger_double_slit.py){ .tutorial-download download="schrodinger_double_slit.py" }

A quantum particle is a wave packet: $i\,\psi_t=-\tfrac12\Delta\psi+V\psi$ in two dimensions (units $\hbar=m=1$). A Gaussian
packet of wavenumber $k_0=6$ runs at a wall, a potential $V_0=200$ far above its energy $k_0^2/2=18$, with two slits of
width 1.5 a distance $d=5$ apart. Each slit lets through a circular wave; behind the wall the two overlap and interfere,
and the probability of finding the particle, $|\psi|^2$, breaks into fringes on a screen placed $L$ behind the wall:
fringes spaced by $\lambda L/d$, $\lambda=2\pi/k_0$.

![A wave packet meets a wall with two slits and an interference pattern forms behind it. The colour is the phase of psi, one full turn of the hue wheel per wavelength, and the intensity |psi|^2 is the depth of the colour on a white ground. The packet is a plane-wave-like band of uniform colour running to the right; at the dark wall it is reflected except at two slits; behind the wall two circular waves overlap and form fan-shaped beams along the directions of the fringes; the dashed line marks the screen.](schrodinger_double_slit.gif)

The animation is $\psi$ at every second one of the 111 saved instants (56 frames, 20 per second), drawn by **domain colouring**: the hue is the phase $\arg\psi$ on a perceptually even
wheel (OKLCH, fixed lightness and chroma; the wheel is in the corner), and the depth of the colour is $|\psi|^2$ (square
root, so the weak tails show) on a white ground. The wall is the dark band; the dashed line is the screen.

## The route: spectral, ETDRK4, a periodic box

jNO has two ways to march this equation: a complex transient `jno.fem`, or `jno.spectral` with ETDRK4. A wave
packet is a smooth, oscillatory field that has to stay accurate over many wavelengths of travel, which is where a
spectral method is the right tool: the error of a Fourier discretisation falls geometrically with the number of
modes, so $768\times512$ points resolve $k$ up to 40 with no numerical dispersion, where a P1 mesh would have to carry a
phase error per wavelength for the whole run. The price is a periodic box, a rectangle and no complex unknown: so the wave
leaving the box would wrap around. The box is therefore made large enough that nothing reaches its edge in the time shown,
which is a check (below), and the equation is written for the real and imaginary parts.

## The equation as two real fields

With $\psi=a+ib$ the equation $i\psi_t=-\tfrac12\Delta\psi+V\psi$ splits into

$$a_t=-\tfrac12\Delta b+Vb,\qquad b_t=\tfrac12\Delta a-Va .$$

The wall $V$ is written as a smooth indicator (a $\tanh$ edge 0.04 wide) with two slits cut out, and the initial
packet is $\psi_0=G\,e^{ik_0x}$ with a Gaussian $G$ of norm one, wider than the slit spacing in $y$ so that both slits are lit:

```python
K0, SX, SY, X0 = 6.0, 1.5, 5.0, -8.0  # packet: wavenumber, widths, start
V0, WALL, GAP, SLIT = 200.0, 0.4, 5.0, 1.5  # wall height and thickness, slit spacing d, slit width
XS = 12.0  # the screen sits at x = XS
LX, LY, NX, NY = (-30.0, 30.0), (-24.0, 24.0), 768, 512
T, STEPS, FRAMES = 4.4, 4400, 111

d = jno.shape.rect(LX[0], LY[0], LX[1], LY[1]).domain(time=(0.0, T, STEPS + 1))
A, B = d.unknown(space="spectral", order=(NX, NY)), d.unknown(space="spectral", order=(NX, NY))
x, y, t = d.variable("interior", split=True)
x0, y0, _ = d.variable("initial", split=True)
a, b = A.bind(x=x, y=y, t=t), B.bind(x=x, y=y, t=t)
lap = lambda w: w.xx + w.yy
box = lambda s, lo, hi, e=0.04: 0.5 * (jnn.tanh((s - lo) / e) - jnn.tanh((s - hi) / e))  # smooth indicator of [lo, hi]
slits = box(y, -GAP / 2 - SLIT / 2, -GAP / 2 + SLIT / 2) + box(y, GAP / 2 - SLIT / 2, GAP / 2 + SLIT / 2)
V = V0 * box(x, -WALL / 2, WALL / 2) * (1 - slits)  # the wall, with two slits cut out
G = jnn.exp(-((x0 - X0) ** 2 / (2 * SX**2) + y0**2 / (2 * SY**2))) / np.sqrt(2 * np.pi * SX * SY)  # norm 1
```

```python
(xl, yl, _), (xr, yr, _) = d.variable("left", split=True), d.variable("right", split=True)
(xb, yb, _), (xt, yt, _) = d.variable("bottom", split=True), d.variable("top", split=True)

fields = jno.spectral(
    [
        a.t + 0.5 * lap(b) - V * b,  # Re of  i psi_t = -1/2 lap psi + V psi
        b.t - 0.5 * lap(a) + V * a,  # Im
        A(x0, y0) - G * jnn.cos(K0 * x0),  # the packet, wavenumber K0 along x
        B(x0, y0) - G * jnn.sin(K0 * x0),
        *[P(*lo) - P(*hi) for P in (A, B) for lo, hi in (((xl, yl), (xr, yr)), ((xb, yb), (xt, yt)))],  # periodic box
    ]
).solve(time=jno.solve.etdrk4(), save_ts=np.linspace(0.0, T, FRAMES))
re, im = (np.asarray(f) for f in fields)  # (FRAMES, nodes)
```

`jno.solve.etdrk4()` integrates a periodic box with fourth-order exponential time differencing; the periodic ties
make both axes Fourier. The cross terms of the two real fields are not diagonal in Fourier space, so they are treated
explicitly with the rest, and the step $\Delta t=10^{-3}$ is set by the stability of that explicit part (the largest
frequency, $\tfrac12(k_{x,max}^2+k_{y,max}^2)\approx1.4\times10^3$ plus the wall's 200, times the step must stay below the RK4 limit $2.8$). A step of
$2\times10^{-3}$ was unstable and blew up.

## Checks

The reference is a conservation law and a geometric formula. The solve takes 768 x 512 Fourier modes per field
(786 432 nodes each), 4 400 steps of $10^{-3}$ to $t=4.4$ and 111 saved instants: 5.3 minutes on four CPU cores.

```python
# Checks. The box is Fourier on a uniform grid: the norm is a plain sum.
dA = (LX[1] - LX[0]) / NX * (LY[1] - LY[0]) / NY
rho = (re**2 + im**2).reshape(FRAMES, NX, NY)  # |psi|^2 on the grid, x first
ts = np.linspace(0.0, T, FRAMES)
norm = rho.sum((1, 2)) * dA
drift = np.abs(norm / norm[0] - 1).max()
edge = max(rho[:, [0, -1], :].max(), rho[:, :, [0, -1]].max()) / rho.max()
xs, ys = np.linspace(*LX, NX, endpoint=False), np.linspace(*LY, NY, endpoint=False)
ix = np.argmin(np.abs(xs - XS))
screen = rho[:, ix, :].sum(0) * (ts[1] - ts[0])  # time-integrated intensity on the screen
lam, L = 2 * np.pi / K0, xs[ix] - WALL / 2  # wavelength; wall face to screen
inside = np.abs(ys) < lam * L / SLIT  # the central lobe of one slit's diffraction
peaks = ys[inside][find_peaks(screen[inside], prominence=0.05 * screen.max())[0]]
central = peaks[np.abs(peaks) < 1.5 * lam * L / GAP]  # the fringe at 0 and its two neighbours
fringe, expected = np.diff(central).mean(), lam * L / GAP
print(
    f"norm drift {drift:.1e}, edge intensity {edge:.1e}; {len(peaks)} fringes, central spacing {fringe:.3f} vs lambda L / d = {expected:.3f}"
)
assert drift < 1e-6 and edge < 1e-3 and abs(fringe / expected - 1) < 0.05
```

- **The norm is conserved.** $\int|\psi|^2\,dA$ drifts by at most $3.1\times10^{-9}$ over the run (relative; the
  assert is $10^{-6}$). The potential is real and the equation unitary, so a drift is time-stepping error and nothing else.
- **Nothing reaches the periodic edge.** The largest $|\psi|^2$ on any edge of the box, relative to the largest anywhere, is
  $1.7\times10^{-4}$, ripples of high wavenumber that the wall's edge sheds and that travel fast; the packet and the
  reflected wave never get there (the assert is $10^{-3}$). The box is $60\times48$ for that reason.
- **The fringes are spaced by $\lambda L/d$.** The packet has $\lambda=2\pi/6=1.047$; the screen is $L=11.83$ behind
  the wall face (the grid column nearest 12), the slits are $d=5$ apart, so $\lambda L/d=2.478$. The probability that passes
  the screen, $\int|\psi|^2dt$ (below), has five maxima, at $y=0,\pm2.44,\pm5.25$: the central spacing is **2.438**, 1.6 % from
  $\lambda L/d$ (the assert is 5 %). The screen is not in the far field ($d^2/\lambda L=2$), so the fringes are those of two point
  sources and widen away from the axis: the exact angle $d\sin\theta=m\lambda$ puts the second maximum at 5.46, the
  paraxial formula at 4.96, and the computed one at 5.25, between the two.

![Time-integrated probability on the screen behind the wall as a curve of fringes, with dashed vertical lines at multiples of the predicted spacing.](schrodinger_double_slit_screen.png)

The curve is $\int|\psi|^2dt$ at the screen, the probability that passes it, with the dashed lines at multiples of
$\lambda L/d$.

## What to notice

- A potential that is large against the energy is a wall: the packet is reflected except through the two slits, where
  each hole acts as a new source, which is Huygens' principle written out by the equation.
- The wave is the same at every wavelength: the phase colours show the wavefronts of the two slit waves crossing, and the
  fringes are where they meet in phase.
- The scheme is unitary to the accuracy of the time stepping, so the norm is the check that does not need a reference.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/schrodinger_double_slit.py:code"
    ```
