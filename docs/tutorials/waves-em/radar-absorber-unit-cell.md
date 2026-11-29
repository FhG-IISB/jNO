# A radar absorber cell: the Salisbury screen and a patterned sheet

<span class="tutorial-tag">RCWA</span> [:material-download: `radar_absorber_cell.py`](radar_absorber_cell.py){ .tutorial-download download="radar_absorber_cell.py" }

The coating of the [aircraft tutorial](radar-aircraft-scattering.md) is a surface impedance, one number per point of the outline. This page is the other end of that number: the **coating cell** that makes it, a resistive sheet a spacer above a metal ground plane, a periodic structure solved exactly with `jno.Rcwa`. The page checks the cell against closed forms, turns its reflection coefficient into the impedance the aircraft used, and optimises a patterned sheet for a band of frequencies and a range of angles, with gradients through the RCWA solve.

![The ink pattern of the cell forming over 200 optimisation steps, drawn as 3 by 3 cells on a yellow-green-blue scale: it starts as a uniform grey-green sheet and ends as vertical strips of ink, separated by narrow bare gaps at the cell edges, with darker blobs along each strip.](radar_absorber_cell.gif)

*The ink density of the optimised cell (dark blue is thick ink, pale yellow is bare), after every 5 steps of the optimisation, drawn over 3 by 3 cells. The wave's electric field is along the strips (vertical).*

![Three panels. Left: the optimised ink pattern, 2 by 2 cells. Middle: the reflectance in dB against frequency, for a uniform sheet and for the patterned sheet, at normal incidence and at 50 degrees. Right: a map of the patterned cell's reflectance in dB over frequency and angle, with white contours at -10 and -20 dB.](radar_absorber_cell.png)

*Left: the optimised pattern. Middle: the reflectance against frequency for the best uniform sheet (orange, blue) and the patterned sheet (green, red), at 0 and 50 degrees; the grey band is what the optimisation sees. Right: the patterned cell's reflectance over frequency and angle.*

## The cell, and why it is an RCWA problem

Units: the design wavelength is 1 and the vacuum impedance $\eta_0$ is 1. From the top, the stack is air, a thin conductive sheet (thickness $10^{-3}$, sheet resistance $\rho$ in units of $\eta_0$), a spacer of thickness $d$ and a metal half-space (permittivity $-10^6$, a surface impedance of $10^{-3}\eta_0$). The cell repeats with a period of $0.3$, less than half the shortest wavelength of the study ($f \le 1.4$), so by the grating equation only the zeroth order propagates at any angle: the cell has one reflection coefficient. The electric field lies along the surface (s polarisation), the case of the 2-D radar tutorial.

`jno.Rcwa` takes the stack as `[(thickness, eps), ...]`, with `eps` a number or a grid for a pattern, and solves it at a wavelength and an incident wave vector:

```python
def cell(layers, period=PERIOD, orders=9):
    """One coating cell as a ``jno.Rcwa`` problem: layers = [(thickness, eps), ...] from air down to the metal."""
    return jno.Rcwa([(INF, 1.0), *layers, (INF, GROUND)], period=(period, period), orders=orders, wavelength=1.0,
                    assume_periodic=True, polarization="y")  # fmt: skip
```

A conductive sheet of thickness $t$ and sheet resistance $\rho\eta_0$ is a layer of permittivity $1 + i/(\rho k t)$ ($k = 2\pi f$): the conductivity, not the permittivity, is constant with frequency.

## Checks against closed forms

**A lossy slab at oblique incidence.** A two-layer lossy slab on a lossy substrate, in s and in p polarisation at $0, 20, 40, 60^\circ$, against a transfer matrix written from the Fresnel coefficients in a few lines: the largest difference in reflectance is $1.1\times10^{-15}$ (tolerance $10^{-8}$). An open issue of `jno.Rcwa` (git-bug a20b207) is that a uniform stack at oblique incidence is wrong once a higher diffraction order propagates; the period of $0.3$ keeps every higher order evanescent, and the script asserts it from the grating equation, so the angles of this page are in the range where the check passes.

**The Salisbury screen.** A sheet of resistance $\eta_0$ a quarter wave above the ground reflects nothing at the frequency where the spacer is a quarter wave. The RCWA reflectance at that frequency is $6.7\times10^{-6}$ (tolerance $10^{-4}$; what remains is the finite thickness of the sheet and the finite conductivity of the ground). The reflectance stays below $0.1$ ($-10$ dB) for frequencies from $0.63$ to $1.37$ of the design frequency.

## The cell as a surface impedance

At normal incidence the reflection coefficient $r$ at the top of the coating gives the surface impedance $Z_s = \eta_0 (1 + r)/(1 - r)$ and the admittance $y = \eta_0/Z_s$ that the aircraft tutorial puts in its boundary condition. For a sheet in front of a shorted spacer the circuit gives $y = \eta_0/R_s + i\cot(kd)$: the sheet's conductance in parallel with the spacer's susceptance. The same four cells through RCWA:

| $\rho$ | $d$ | $y$ from RCWA | $y = 1/\rho + i\cot(kd)$ |
|---|---|---|---|
| 1.0 | 0.25 | $1.000 - 0.005i$ | $1.000 + 0.000i$ |
| 0.5 | 0.20 | $1.996 + 0.325i$ | $2.000 + 0.325i$ |
| 2.0 | 0.15 | $0.498 + 0.716i$ | $0.500 + 0.727i$ |
| 0.7 | 0.32 | $1.433 - 0.475i$ | $1.429 - 0.471i$ |

They agree to $1.5\%$ (the script asserts $3\%$), so the two scales connect: **any $y$ with a positive real part is a sheet resistance and a spacer thickness**, $\rho = 1/\mathrm{Re}\,y$ and $d = \cot^{-1}(\mathrm{Im}\,y)/k$, and a coating whose $\rho$ and $d$ vary along the outline is the design variable of the aircraft tutorial.

The surface impedance condition is local and does not know the angle. The cell does: for the first cell of the table, the reflectance at $0, 15, 30, 45, 60^\circ$ is $0, 0.001, 0.014, 0.068, 0.199$ from RCWA and $0, 0, 0.005, 0.029, 0.111$ from the condition $\partial_n E = -ik\,y E$ at the same $y$. They agree to a few thousandths up to $15^\circ$ and the condition is optimistic beyond: a coating designed with it is judged at the angles where it was designed.

## A patterned sheet, optimised

The sheet's ink density $\in[0, 1]$ is a $32\times32$ grid over the cell, mirrored in both directions so the pattern has the cell's symmetry (the parameter is the $16\times16$ quarter, through a sigmoid). The objective is the reflectance averaged over five frequencies from $0.7$ to $1.3$ and three angles ($0, 30, 50^\circ$), 15 RCWA solves per step. It enters `jno.core` as a function of the trainable ink parameter through `jno.fn`, and Adam does the rest:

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

The baseline is the best uniform sheet at the same spacer, found by a scan of the ink fraction ($0.25$). The pattern starts from it and may take any density in each pixel. The mean reflectance over the band and the angles falls from $0.0707$ for the best uniform sheet to $0.0475$ for the pattern, a $33\%$ reduction ($-11.5$ dB to $-13.2$ dB). The pattern that comes out is a set of strips along the electric field, separated by bare gaps at the cell edge: a capacitive coupling between neighbouring strips that a uniform sheet cannot have. The reflectance map shows where it pays: the pattern trades the deep null of the Salisbury screen at normal incidence for a response that stays below $-10$ dB over a wide range of angles near the design frequency.

## What to notice

- The cell has to be small enough that one order propagates, and the checks only mean something there: that is the condition under which the transfer matrix is the exact answer, and the condition the script asserts.
- The spacer is fixed during the optimisation. Making the spacer thickness a trainable value raises inside `jno.Rcwa` (git-bug 67e1a02), so the coating of the aircraft tutorial gets its second degree of freedom from the circuit formula above, which the table checks, rather than from this optimiser.
- The design is judged by a mean reflectance over 15 points; the maps show the reflectance on a finer grid ($41$ frequencies, $13$ angles), outside the points it saw.
- The sheet is a lossy film of constant conductivity, thin compared to the wavelength. A real printed resistive film has its own frequency dependence and a finite edge resistance between patches; neither is modelled.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/radar_absorber_cell.py:code"
    ```
