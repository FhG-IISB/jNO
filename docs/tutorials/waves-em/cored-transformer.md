# A cored transformer: an open secondary and a lossy core

<span class="tutorial-tag">PEEC</span> [:material-download: `cored_transformer.py`](cored_transformer.py){ .tutorial-download download="cored_transformer.py" }

Everything in the [two-wire loop](../first-steps/two-wire-loop.md) and [busbar](busbar-frequency.md) tutorials was
conductors in air. A region that declares `mu_r` instead
of — or as well as — `sigma` is a **magnetic material**, and it is solved for: the core becomes a
second family of elements on the shared cell grid, carrying magnetisation currents that couple back
into the circuit.

![Three views of the square core with the primary winding on its left limb, coloured by current density from dark blue to yellow: the primary current is largest for mu_r = 200, ten times smaller for 2000 and ten times smaller again for 20000; the open secondary on the right limb is drawn dashed with no current.](cored_transformer.png)

The figure is the same one-volt drive on three cores. Each primary filament is coloured by its current
density as the solution exports it, on one logarithmic scale: the better the core, the smaller the
magnetising current. The secondary is open, so it carries none (dashed). The light-grey ring is the core's
input geometry; its magnetisation currents are not drawn. The cell pitch is 2 mm, a demonstration pitch
(see the [PEEC page](../../methods/peec.md) on convergence).

Nothing is switched on. **What a region carries decides what it is:**

```python
core = jno.shape.box(...).attach(mu_r=2000 - 200j).name("core")   # complex ⇒ lossy
turn = jno.shape.box(...).attach(sigma=CU).name("pri")            # metal
```

## An open terminal has a voltage

The secondary carries no current by construction, so `current` and the port impedance say nothing
about it — the induced voltage lives in the nodal potentials, and `sol.voltage` is how they are read:

```python
pad = lambda tag, where: d.variable(tag, where=where, split=True, sample=(2, None))
P0 = pad("P0", lambda x, y, z: (x < -0.0021) & (z < 0.0021) & (z > 0.0001))  # the primary's two pads
...
return jno.peec(
    [
        v(*P0) - v(*P1) - 1.0,  # drive the primary with one volt
        i(*S0) - 0.0,  # the secondary is OPEN: no current
        v(*S1) - 0.0,  # and a reference to measure the induced volts against
    ],
    freq=freq,
).solve()
```

With one turn on each limb, the ideal-transformer law appears on its own — and gets closer as the
permeability rises, because a better core leaks less flux:

| $\mu_r$ | $L_\text{pri}$ | $V_\text{sec}/V_\text{pri}$ |
|---:|---:|---:|
| 200 | 207 nH | 0.8115 |
| 2 000 | 1 803 nH | 0.9754 |
| 20 000 | 17 760 nH | **0.9953** |

Nothing in the input imposes a turns ratio. It is the geometry.

## A complex permeability is a lossy core

The imaginary part of $\chi = \mu_r - 1$ is the lossy component of the magnetisation, exactly as a
complex permittivity carries dielectric loss. It comes back from `dissipation()` under `.mu_r` —
named for the property that caused it — while the ohmic loss stays under `.sigma`.

The check is **power balance**, which needs no reference value and no volume. Driven by one volt a
passive network takes in $\mathrm{Re}(1/Z)$, and whatever `joule` does not account for is the core:

| $\mu_r$ | in | copper | core |
|---|---:|---:|---:|
| $2000$ | 7.698e-4 W | 7.698e-4 W | **0** |
| $2000-200j$ | 8.655e-2 W | 7.623e-4 W | **8.579e-2 W** |

A real permeability is lossless *exactly*, not approximately. A lossy one dominates the copper by
two orders of magnitude here.

!!! note "`dissipation()` is a density, on purpose"
    It returns W/m³ per unit of the discretisation's own summed element volume, because a heat
    source is a density — it is shaped for `d.attach`, not for totalling. `joule` is the total
    that pairs with it on the copper side; the core channel has no such total today, which is why
    the balance above is written with `joule` and `Re(1/Z)`.

A core is **linear** (no saturation), is refused **at DC** — the magnetisation reaches the circuit
only through $j\omega K'$, which vanishes there — and cannot be welded to a `Shape.line`.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/cored_transformer.py:code"
    ```
