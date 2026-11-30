# A radar absorber cell: the Salisbury screen and a patterned sheet

<span class="tutorial-tag">RCWA</span> [:material-download: `radar_absorber_cell.py`](radar_absorber_cell.py){ .tutorial-download download="radar_absorber_cell.py" }

The coating of the [aircraft tutorial](radar-aircraft-scattering.md) is one number per point of the outline, a
surface impedance. This page is the cell that makes that number: a resistive sheet on a spacer above a metal
ground plane, a periodic structure solved with `jno.Rcwa`. The cell is checked against closed forms, turned into the
impedance the aircraft uses, and a patterned sheet is optimised for a band of frequencies and angles.

![The ink pattern of the cell forming over 200 optimisation steps, drawn as 3 by 3 cells on a yellow-green-blue scale: it starts as a uniform grey-green sheet and ends as vertical strips of ink, separated by narrow bare gaps at the cell edges, with darker blobs along each strip.](radar_absorber_cell.gif)

The ink density of the sheet during the optimisation, over 3 by 3 cells; the electric field is along the strips.

![Three panels. Left: the optimised ink pattern, 2 by 2 cells. Middle: the reflectance in dB against frequency, for a uniform sheet and for the patterned sheet, at normal incidence and at 50 degrees. Right: a map of the patterned cell's reflectance in dB over frequency and angle, with white contours at -10 and -20 dB.](radar_absorber_cell.png)

Left: the optimised pattern. Middle: reflectance against frequency, uniform and patterned, at 0 and 50 degrees.
Right: the patterned cell over frequency and angle.

## The problem

From the top: air, a thin conductive sheet of sheet resistance $\rho\,\eta_0$, a spacer of thickness $d$, and metal.
A sheet of thickness $t$ is a layer of permittivity $1+i/(\rho kt)$. The cell's period, 0.3 wavelengths, keeps every
higher diffraction order evanescent, so the cell has one reflection coefficient $r$. At normal incidence it gives the
admittance the aircraft's boundary condition uses, and the circuit of a sheet in front of a shorted spacer predicts
it:

$$y = \frac{\eta_0}{Z_s} = \frac{1-r}{1+r},\qquad y_\text{circuit} = \frac{1}{\rho} + i\cot(kd) .$$

The Salisbury screen, $\rho=1$ a quarter wave above the metal, reflects nothing at its design frequency.

## The jNO code

`jno.Rcwa` takes the stack as `[(thickness, eps), ...]`, with `eps` a number or a grid for a pattern:

```python
def cell(layers, period=PERIOD, orders=9):
    """One coating cell as a ``jno.Rcwa`` problem: layers = [(thickness, eps), ...] from air down to the metal."""
    return jno.Rcwa([(INF, 1.0), *layers, (INF, GROUND)], period=(period, period), orders=orders, wavelength=1.0,
                    assume_periodic=True, polarization="y")  # fmt: skip
```

The patterned sheet is a $32\times32$ ink density, mirrored to the cell's symmetry. The objective, the reflectance
averaged over five frequencies and three angles (15 RCWA solves), enters `jno.core` through `jno.fn`, and the
gradient goes through every solve:

```python
logits = (
    jno.np.parameter((NG // 2, NG // 2), name="ink")
    .initialize(start)
    .optimizer(optax.adam(optax.cosine_decay_schedule(0.12, 200)))
)
logits.dtype(jnp.float64)
objective = jno.fn(lambda z: band_reflectance(density_of(z)), [logits]).name("R")
crux = jno.core([objective], domain=dummy)
```

## Result

| check | result |
|---|---|
| lossy slab, s and p at 0–60°, against a Fresnel transfer matrix | $1.1\times10^{-15}$ |
| Salisbury screen at its design frequency | reflectance $6.7\times10^{-6}$ |
| Salisbury screen below −10 dB | from 0.63 to 1.37 of the design frequency |
| $y$ from RCWA against $1/\rho+i\cot(kd)$, four cells | within 1.5 % |

So any $y$ with a positive real part is a sheet and a spacer, $\rho=1/\mathrm{Re}\,y$ and $d=\cot^{-1}(\mathrm{Im}\,y)/k$.
The surface impedance does not know the angle; the cell does, and the two agree to a few thousandths up to 15°.

Over the band and the angles, the best uniform sheet reflects 0.0707 on average and the patterned sheet 0.0475, 33 %
less. The pattern is strips along the electric field with bare gaps at the cell edge: a capacitive coupling between
neighbouring strips that a uniform sheet cannot have.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/radar_absorber_cell.py:code"
    ```
