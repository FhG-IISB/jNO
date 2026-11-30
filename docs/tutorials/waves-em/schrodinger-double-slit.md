# A wave packet through a double slit

<span class="tutorial-tag">spectral</span> [:material-download: `schrodinger_double_slit.py`](schrodinger_double_slit.py){ .tutorial-download download="schrodinger_double_slit.py" }

A quantum particle runs at a wall with two slits. Each slit lets through a circular wave; behind the wall the two
overlap and interfere, and the probability of finding the particle breaks into fringes on a screen: the experiment
that made quantum mechanics strange.

![A wave packet meets a wall with two slits and an interference pattern forms behind it. The colour is the phase of psi, one full turn of the hue wheel per wavelength, and the intensity |psi|^2 is the depth of the colour on a white ground. The packet is a plane-wave-like band of uniform colour running to the right; at the dark wall it is reflected except at two slits; behind the wall two circular waves overlap and form fan-shaped beams along the directions of the fringes; the dashed line marks the screen.](schrodinger_double_slit.gif)

$\psi$ by domain colouring: the hue is the phase $\arg\psi$ (wheel in the corner), the depth of the colour is
$|\psi|^2$. The wall is the dark band, the dashed line the screen.

## The problem

The Schrödinger equation in two dimensions, $\hbar=m=1$:

$$i\,\psi_t=-\tfrac12\Delta\psi+V\psi,\qquad \psi_0=G\,e^{ik_0x},$$

with a Gaussian packet of wavenumber $k_0=6$ (energy 18) and a wall of height $V_0=200$ with two slits 1.5 wide and
$d=5$ apart. Behind the wall the fringes on a screen a distance $L$ away are spaced by

$$\Delta y = \frac{\lambda L}{d},\qquad \lambda=\frac{2\pi}{k_0} .$$

With $\psi=a+ib$ the equation is two real ones, $a_t=-\tfrac12\Delta b+Vb$ and $b_t=\tfrac12\Delta a-Va$.

## The jNO code

The wall is a smooth indicator with two slits cut out, written in the coordinates:

```python
box = lambda s, lo, hi, e=0.04: 0.5 * (jnn.tanh((s - lo) / e) - jnn.tanh((s - hi) / e))  # smooth indicator of [lo, hi]
slits = box(y, -GAP / 2 - SLIT / 2, -GAP / 2 + SLIT / 2) + box(y, GAP / 2 - SLIT / 2, GAP / 2 + SLIT / 2)
V = V0 * box(x, -WALL / 2, WALL / 2) * (1 - slits)  # the wall, with two slits cut out
G = jnn.exp(-((x0 - X0) ** 2 / (2 * SX**2) + y0**2 / (2 * SY**2))) / np.sqrt(2 * np.pi * SX * SY)  # norm 1
```

The two real fields on a periodic Fourier box, marched with ETDRK4; a Fourier discretisation carries the packet over
many wavelengths with no numerical dispersion:

```python
fields = jno.spectral(
    [
        a.t + 0.5 * lap(b) - V * b,  # Re of  i psi_t = -1/2 lap psi + V psi
        b.t - 0.5 * lap(a) + V * a,  # Im
        A(x0, y0) - G * jnn.cos(K0 * x0),  # the packet, wavenumber K0 along x
        B(x0, y0) - G * jnn.sin(K0 * x0),
        *[P(*lo) - P(*hi) for P in (A, B) for lo, hi in (((xl, yl), (xr, yr)), ((xb, yb), (xt, yt)))],  # periodic box
    ]
).solve(time=jno.solve.etdrk4(), save_ts=np.linspace(0.0, T, FRAMES))
```

## Result

![Time-integrated probability on the screen behind the wall as a curve of fringes, with dashed vertical lines at multiples of the predicted spacing.](schrodinger_double_slit_screen.png)

The probability that passes the screen, $\int|\psi|^2dt$, with dashed lines at multiples of $\lambda L/d$.
$768\times512$ modes per field, 4 400 steps:

| check | result |
|---|---|
| norm $\int\lvert\psi\rvert^2$, largest drift | $3.1\times10^{-9}$ |
| largest $\lvert\psi\rvert^2$ on the box edge, relative | $1.7\times10^{-4}$ |
| central fringe spacing against $\lambda L/d=2.478$ | 2.438 (1.6 %) |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/schrodinger_double_slit.py:code"
    ```
