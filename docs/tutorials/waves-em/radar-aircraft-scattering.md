# Radar waves and an aircraft: the echo, and a coating that hides it

<span class="tutorial-tag">FEM</span> [:material-download: `aircraft_radar_scattering.py`](aircraft_radar_scattering.py){ .tutorial-download download="aircraft_radar_scattering.py" }

A radar sends a wave at an aircraft and listens for what comes back. How much comes back, the **echo width**,
decides whether the aircraft is seen. A plane wave scatters off a small jet in plan view, and a thin absorbing
coating along the outline is designed by gradient descent through the finite-element solve to cut the echo near the
nose. The cell that makes such a coating is the [absorber cell tutorial](radar-absorber-unit-cell.md).

![Two panels of the radar wave around the jet over one period. Left: the bare conductor, with a strong interference lattice in front of the wings. Right: the jet with the designed coating, where the incoming wave keeps a clean pattern and little is reflected.](aircraft_radar_scattering.gif)

The radar wave, travelling towards the nose, over one period. Left: a perfectly conducting jet reflects it into a
standing-wave lattice. Right: the jet with the designed coating.

This is a scaled model: the jet is 9 wavelengths long, and the problem is two-dimensional, with the electric field
normal to the page (TM).

![Left: a polar plot of the echo width in dB over all directions for the bare conductor, a uniform coating and the designed coating, with the radar on the left. Right: the monostatic echo width in dB against the radar direction from nose-on to 60 degrees, the design sector shaded.](aircraft_radar_scattering.png)

Left: the echo width over all directions for a radar at the nose. Right: the echo back to the radar against its
direction; the shaded sector is what the design was asked to hide.

## The problem

The scattered field $u_s$ obeys the Helmholtz equation, with a stretch $S$ that turns the outer frame into a
perfectly matched layer, and the jet's surface carries the impedance (Leontovich) condition with admittance $y$:

$$-\nabla\cdot(S\nabla u_s) - k^2\det(S)\,u_s = 0,\qquad \partial_n E = ik\,y\,E\ \text{on the surface},\qquad E = u_s + e^{ik\,\mathbf e\cdot\mathbf x} .$$

$y\to\infty$ is a perfect conductor, and a passive coating has $\mathrm{Re}\,y\ge0$. The coating cell gives
$y=1/\rho+i\cot(kd)$ for a sheet resistance $\rho$ and a spacer $d$. The design minimises the echo back to the radar,
in dB, averaged over three radar directions (0°, 15°, 30°):

$$\min_\theta\ \frac13\sum_{a}10\log_{10}\sigma(a;\,y_\theta),\qquad \sigma = \frac{|I|^2}{4k},$$

with $I$ the far field, a weighted integral of $u_s$ over a ring around the jet. The optical theorem gives the power
taken from the incident wave from the forward far field alone, $-\mathrm{Im}\,I_0/k$.

## The jNO code

**The jet** is three polygons joined into one outline:

```python
aircraft = lambda h: polygon(fuselage, h) | polygon(wings, h) | polygon(tail, h)  # one outline
```

**The scattering problem** for any radar direction and any admittance, a number or a function of position:

```python
def scatter(angle, y_s):
    """FEM problem for the scattered field; the surface admittance ``y_s`` is a number or a function y_s(xb, yb)."""
    adm = y_s(xb, yb) if callable(y_s) else y_s
    inc, dinc = incident(angle)
    weak = (Sy / Sx) * ui.x * vi.x + (Sx / Sy) * ui.y * vi.y - K**2 * Sx * Sy * ui * vi
    surface = -(1j * K * adm * us + (1j * K * adm * inc - dinc)) * vs  # dE_s/dn = ik y E_s + (ik y E_i - dE_i/dn)
    return jno.fem([weak, surface, u(*frame) - 0.0], quad_degree=4)
```

**The coating as a design field.** Two small networks of the position give $\rho$ and $d$ along the outline, so the
coating is smooth, symmetric, and passive for any weights ($\mathrm{Re}\,y=1/\rho>0$):

```python
nets = [jno.nn(foundax.mlp(in_features=2, hidden_dims=24, num_layers=3, key=jax.random.PRNGKey(i))) for i in (0, 1)]
cell = lambda xb, yb: (  # (rho, d) at a point of the outline; the design is mirror-symmetric, so the nets see |y|
    jno.np.exp(1.5 * jno.np.tanh(0.25 * nets[0](xb / 5, jno.np.abs(yb) / 5))),  # rho in [0.22, 4.5] eta0
    0.05 + 0.2 * (1 + jno.np.tanh(0.25 * nets[1](xb / 5, jno.np.abs(yb) / 5))),  # d in [0.05, 0.45] lambda
)
```

**The objective** differentiates through three finite-element solves and the far-field integral:

```python
fems = [design.scatter(a, admittance) for a in SECTOR]
sigma = [echo((design.u * design.far(a + np.pi)).integrate(f)) for a, f in zip(SECTOR, fems)]  # monostatic echo width
backscatter_dB = sum(10 * jno.np.log(s) / np.log(10) for s in sigma) / len(sigma)
crux = jno.core([backscatter_dB.name("backscatter_dB")])
```

## Result

| check | result |
|---|---|
| cylinder, conductor and coated, against the Bessel–Hankel series: field / echo width | $1.7\times10^{-3}$ / $1.6\times10^{-3}$ |
| bare jet: scattered width against extinction | 15.47 / 15.47 |
| uniform coating: extinction − scattered against absorbed $\int\mathrm{Re}\,y\,\lvert E\rvert^2$ | 7.431 / 7.430 |
| designed coating: the same | 7.036 / 7.036 |

![The designed coating drawn along the outline of the jet: left, the sheet resistance in ohms per square, highest at the nose; right, the spacer thickness in wavelengths, thinnest at the nose.](aircraft_radar_scattering_coating.png)

The designed coating: highest sheet resistance and thinnest spacer at the nose, where the radar looks first.

![The coating forming over the 30 optimiser iterations on the coarse mesh: sheet resistance on the left, spacer thickness on the right.](aircraft_radar_scattering_design.gif)

The echo back to the radar, averaged over the design sector (0° to 30°):

| surface | mean echo width (dB re wavelength) |
|---|---|
| bare conductor | −6.1 |
| uniform Salisbury coating ($y=1$) | −19.3 |
| designed coating | −25.8 |

Outside the sector the design loses its edge: at 45° the uniform coating is better. The optimiser improved the
directions it was asked about.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/aircraft_radar_scattering.py:code"
    ```
