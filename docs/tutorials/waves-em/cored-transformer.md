# A cored transformer: an open secondary and a lossy core

<span class="tutorial-tag">PEEC</span> [:material-download: `cored_transformer.py`](cored_transformer.py){ .tutorial-download download="cored_transformer.py" }

A square iron core with one turn of copper on each limb: drive the primary with a volt and leave the secondary open.
How much voltage appears on the secondary, and how much power does the core eat? The core is a magnetic region,
solved for: its magnetisation currents couple back into the circuit.

![Three views of the square core with the primary winding on its left limb, coloured by current density from dark blue to yellow: the primary current is largest for mu_r = 200, ten times smaller for 2000 and ten times smaller again for 20000; the open secondary on the right limb is drawn dashed with no current.](cored_transformer.png)

The same one-volt drive on three cores, the primary coloured by its current density on one logarithmic scale: the
better the core, the smaller the magnetising current. The open secondary carries none (dashed).

## The problem

An ideal one-to-one transformer has $V_\text{sec}/V_\text{pri}=1$; a real core leaks flux, less as $\mu_r$ grows. A
complex permeability $\mu_r=\mu'-j\mu''$ is a lossy core, as a complex permittivity is a lossy dielectric. Driven by one
volt, a passive network takes in

$$P_\text{in} = \operatorname{Re}\frac{1}{Z},$$

and what the copper does not dissipate is the core loss.

## The jNO code

What a region carries decides what it is: `mu_r` makes a magnetic material, `sigma` a conductor, and a complex
`mu_r` a lossy core:

```python
core = jno.shape.box(...).attach(mu_r=2000 - 200j).name("core")   # complex ⇒ lossy
turn = jno.shape.box(...).attach(sigma=CU).name("pri")            # metal
```

The terminals are terms: one volt on the primary, zero current on the open secondary, and a reference node to read
the induced voltage against:

```python
return jno.peec(
    [
        v(*P0) - v(*P1) - 1.0,  # drive the primary with one volt
        i(*S0) - 0.0,  # the secondary is OPEN: no current
        v(*S1) - 0.0,  # and a reference to measure the induced volts against
    ],
    freq=freq,
).solve()
```

`sol.voltage` reads the induced voltage, and `dissipation()` returns the loss under `.sigma` (copper) and `.mu_r`
(core).

## Result

| $\mu_r$ | $L_\text{pri}$ | $V_\text{sec}/V_\text{pri}$ |
|---:|---:|---:|
| 200 | 207 nH | 0.8115 |
| 2 000 | 1 803 nH | 0.9754 |
| 20 000 | 17 760 nH | 0.9953 |

Power balance at one volt:

| $\mu_r$ | in | copper | core |
|---|---:|---:|---:|
| $2000$ | 7.698e-4 W | 7.698e-4 W | 0 |
| $2000-200j$ | 8.655e-2 W | 7.623e-4 W | 8.579e-2 W |

A real permeability is lossless exactly; a lossy one dominates the copper by two orders of magnitude.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/cored_transformer.py:code"
    ```
