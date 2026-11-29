# A busbar pair: where the current goes at frequency

<span class="tutorial-tag">PEEC</span> [:material-download: `busbar_frequency.py`](busbar_frequency.py){ .tutorial-download download="busbar_frequency.py" }

A DC-link busbar is two flat copper bars carrying equal and opposite current. At low frequency the current spreads
evenly. As the frequency rises it retreats to the surface of each bar (skin effect) and crowds onto the facing
edges, where the return current is closest (proximity effect). The resistance climbs and the inductance falls, then
flattens once the current has nowhere further to go.

![Animation of the current density in a coplanar busbar pair as the frequency sweeps from 1 kHz to 10 MHz, on a logarithmic black-to-yellow scale: an even purple spread at 1 kHz that collapses onto the two facing edges, with the hottest cells at the shorted far end.](busbar_frequency.gif)

The current density from 1 kHz to 10 MHz, relative to an even spread, on one logarithmic scale.

## The problem

The partial-element equivalent circuit of the bars, cut into filaments across their width, each free to carry its
own current:

$$\big(R + j\omega L_p\big)\,\mathbf i = \mathbf A^\top\mathbf v,\qquad \mathbf A\,\mathbf i = \mathbf 0\ \text{(Kirchhoff at every node)},$$

with $R$ the filament resistances and $L_p$ the partial inductances between all pairs of filaments. The current
arranges itself to minimise the stored magnetic energy; no skin depth or current profile is put in. The skin depth
$\delta=\sqrt{2/(\omega\mu_0\sigma)}$ only serves to read the result.

## The jNO code

An array `freq=` is one solve over the whole sweep:

```python
freqs = np.logspace(3, 7, 81)  # 20 per decade
sol = jno.peec([A - B - 1.0], freq=freqs).solve()  # one volt across the pads, every frequency in one solve
```

`sol.R`, `sol.L` and the filament currents `sol.i` are arrays over the sweep.

## Result

5618 filaments, 0.25 mm across the width:

| $f$ | $R$ | $L$ | skin depth |
|---:|---:|---:|---:|
| 1 kHz | 382 µΩ | 37.197 nH | 2.09 mm |
| 10 kHz | 517 µΩ | 33.106 nH | 0.66 mm |
| 100 kHz | 1519 µΩ | 31.009 nH | 0.21 mm |
| 1 MHz | 7081 µΩ | 30.138 nH | 0.066 mm |
| 10 MHz | 36937 µΩ | 29.611 nH | 0.021 mm |

$R$ rises 97 times; $L$ falls 20 %, and only 1.7 % of that in the last decade.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/busbar_frequency.py:code"
    ```
