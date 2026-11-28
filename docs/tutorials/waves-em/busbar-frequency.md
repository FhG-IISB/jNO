# A busbar pair: where the current goes at frequency

<span class="tutorial-tag">PEEC</span> [:material-download: `busbar_frequency.py`](busbar_frequency.py){ .tutorial-download download="busbar_frequency.py" }

A DC-link busbar is two flat conductors carrying equal and opposite current. At low frequency the
current spreads evenly. Raise the frequency and two things happen at once, both of them
redistribution:

- **skin effect**: current retreats to the surface of each bar;
- **proximity effect**: because the return is right there, it crowds onto the **facing** edges,
  where the two currents are closest and the loop encloses least flux.

Both are the same statement: current arranges itself to minimise stored magnetic energy. So the
resistance climbs while the inductance falls, and the inductance **flattens**, because once the
current has reached the facing edges there is nowhere further for it to go.

![Animation of the current density in a coplanar busbar pair as the frequency sweeps from 1 kHz to 10 MHz, on a logarithmic black-to-yellow scale: an even purple spread at 1 kHz that collapses onto the two facing edges, with the hottest cells at the shorted far end.](busbar_frequency.gif)

The animation is the sweep, 81 frequencies from 1 kHz to 10 MHz, all from one solve. Each cell shows the
current density of the filaments that meet in it (per direction, combined in quadrature), divided by the
density an even spread would have: 1 is uniform, 10 is ten times as crowded. The scale is the same in every
frame; cells above 10 saturate. The gap between the bars carries no metal and is left blank.

## An array `freq=` is one solve

```python
freqs = np.logspace(3, 7, 81)  # 20 per decade
sol = jno.peec([A - B - 1.0], freq=freqs).solve()  # one volt across the pads, every frequency in one solve
```

`sol.R` and `sol.L` (and `sol.i`, the filament currents behind the animation) are arrays over the sweep.
The lattice has 5618 filaments, 0.25 mm across the width; at the decades of the sweep:

| $f$ | $R$ | $L$ | skin depth |
|---:|---:|---:|---:|
| 1 kHz | 382 µΩ | 37.197 nH | 2.09 mm |
| 10 kHz | 517 µΩ | 33.106 nH | 0.66 mm |
| 100 kHz | 1519 µΩ | 31.009 nH | 0.21 mm |
| 1 MHz | 7081 µΩ | 30.138 nH | 0.066 mm |
| 10 MHz | 36937 µΩ | 29.611 nH | 0.021 mm |

$R$ rises 97×; $L$ falls 20 %, and only 1.7 % of that in the last decade. (On the 1 mm-wide cells of an
earlier version of this tutorial the same sweep gave 43× and 15 %: resolving the width lets the current
crowd onto narrower edge strips, so both numbers grow with the resolution. The script asserts the trend,
monotone $R$ and $L$ and a flat top, not the numbers.)

## Nothing here was imposed

There is no skin-depth formula in the input and no current profile assumed. The bars are cut into
filaments **across their width**, each is free to carry what it likes, and the redistribution is what
the circuit solves for.

!!! warning "One current per filament"
    The skin effect *within* a filament is not represented; what is captured is redistribution
    *between* them. That is the right model here, because the bars are one cell thick and the
    crowding is across the width. A conductor thick against its own skin depth needs either one cell
    through the thickness (exact: it then carries a current sheet per face) or cells fine enough to
    resolve the profile. `jno.peec` refuses to guess and says so by name.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/busbar_frequency.py:code"
    ```
