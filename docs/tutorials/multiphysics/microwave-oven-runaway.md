# A lossy load in a microwave oven: thermal runaway

<span class="tutorial-tag">FEM</span> [:material-download: `microwave_oven_runaway.py`](microwave_oven_runaway.py){ .tutorial-download download="microwave_oven_runaway.py" }

A waveguide feeds a 2.45 GHz field into a metal cavity with a wet disk in the middle. The field heats the disk, and
the disk's loss grows with temperature, so a warm spot absorbs more, warms faster and absorbs more still: the
thermal runaway of microwave heating. Then the field rearranges around the hot spot and limits it.

![A microwave oven heating a lossy disk, in metres: left, the computed magnitude of the electric field over the cavity and the feeding guide, the load outlined; right, the computed temperature of the load alone, from 20 degrees Celsius to above 500, enlarged. The field first crosses the load as a standing wave; a hot spot then forms on the load's guide-facing side, runs away in a few seconds, and the field around the load rearranges.](microwave_oven_runaway.gif)

Left: $|E|$ over the cavity and the guide. Right: the load's temperature, enlarged.

## The problem

The electric field $E_z$, a complex amplitude, and the temperature in the load, coupled through the complex
permittivity and the absorbed power:

$$\nabla^2E_z+k_0^2\,\varepsilon(T)\,E_z=0,\qquad
\rho c\,\partial_tT-\nabla\!\cdot(k\nabla T)=Q=\tfrac12\,\omega\varepsilon_0\,\varepsilon''(T)\,|E_z|^2,$$

with $\varepsilon'(T)=40-0.05\,\Delta T$ and $\varepsilon''(T)=0.3\,e^{\Delta T/60\,\mathrm{K}}$ in the load, metal walls
$E_z=0$, and a port on the guide's end that launches its single mode and absorbs what comes back. A straight guide
ending in a metal wall behind a lossy slab has a closed form with a known reflection coefficient $R$.

## The jNO code

The load is its own region; $\chi$ is 1 in it and 0 in the air, so one permittivity expression holds everywhere:

```python
cavity = jno.shape.rect(0, 0, LC, HC) | jno.shape.rect(-L_G, (HC - A_G) / 2, 0, (HC + A_G) / 2)
load = jno.shape.disk(XL, YL, RL, size=SIZE_LOAD)
d = (load.name("load").attach(chi=1.0) + (cavity - load).sized(SIZE_AIR).name("air").attach(chi=0.0)).domain(
    time=(0.0, T_END, STEPS + 1)
)
Er, Ei = d.unknown.scalar(order=2, name="Er"), d.unknown.scalar(order=2, name="Ei")  # E_z = Er + i Ei, everywhere
T = d.unknown.scalar(name="T", region="load")  # the temperature, in the load only
```

The real and imaginary parts of Helmholtz, the matched port, the metal, and the heat equation are one term list;
every step solves the field of the current temperature together with the heat:

```python
eps_r = 1 + d.chi * (EPS_R0 - 1 - DEPS_R * dT)  # eps': 1 in the air
eps_i = d.chi * EPS_I0 * jno.np.exp(dT / DT_E)  # eps'': the loss, only in the load, growing with temperature
Q = 0.5 * W * EPS0 * eps_i * (Erb**2 + Eib**2)  # absorbed power density, W/m^3

fem = jno.fem(
    [
        dot(Erb, vrb) - K0**2 * (eps_r * Erb - eps_i * Eib) * vrb,  # div grad E + k0^2 (eps' + i eps'') E = 0,
        dot(Eib, vib) - K0**2 * (eps_r * Eib + eps_i * Erb) * vib,  # real and imaginary parts
        KX * Eip * vrp,  # the port, matched to the guide mode: dE/dn - i kx E = -2 i kx E_in
        -KX * (Erp - 2 * E_in) * vip,
        Er(*wall) - 0.0,  # metal: E_z = 0
        Ei(*wall) - 0.0,
        d.chi * (RHO_C * Tb.t * sb + K_TH * dot(Tb, sb)) - Q * sb,  # rho c T_t = div(k grad T) + Q, in the load
        H_LOSS * (Tw - T0) * sw,  # heat lost through the load's surface
        T(*ci) - T0,
    ],
    quad_degree=4,
)
```

## Result

43,693 unknowns, 80 steps to 480 s:

| check | result |
|---|---|
| heat balance: absorbed = stored + lost, every step | $9.0\times10^{-8}$ |
| port balance: incident = absorbed + reflected | $3.9\times10^{-8}$ |
| guide with a lossy slab against the closed form | rel. $L^2$ $5.8\times10^{-4}$ |
| slab: absorbed against $P_\text{in}(1-\lvert R\rvert^2)$ | $6.8\times10^{-4}$ |

The load absorbs 63 % of the guide's power at first, falls to 1699 W/m as the warming load detunes the standing wave,
then runs away: from 148 °C at 96 s to a peak of 569 °C at 132 s, on its guide-facing side, absorbing 99 % of the
incident power. After that the spot spreads and the field rearranges, and the load keeps tuning and detuning itself.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/microwave_oven_runaway.py:code"
    ```
