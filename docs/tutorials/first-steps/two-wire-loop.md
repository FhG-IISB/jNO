# A two-wire loop: resistance and inductance with nothing meshed

<span class="tutorial-tag">PEEC</span> [:material-download: `two_wire_loop.py`](two_wire_loop.py){ .tutorial-download download="two_wire_loop.py" }

A copper hairpin: out along one wire, across the far end, back along the other, with a port at the two open ends.
What are its resistance and its inductance? `jno.peec` answers with a partial-element method: it discretises only
the metal and never meshes the air. The field between the conductors is carried by the partial inductances that
couple one filament to another.

![The magnetic flux density of the solved hairpin in its own plane, as log10 of |B| in tesla in cividis: brightest in the thin gap between the two wires and fading with distance outside them, with a white band where no readout is made around the conductors.](two_wire_loop.png)

The flux density in the plane of the loop, a Biot–Savart sum over the solved currents (no readout inside the
copper).

## The problem

At DC the current fills the wire section, so the resistance is exact:

$$R = \rho\,\frac{\ell}{A}.$$

The textbook two-wire line has the **external** inductance, the flux in the air between wires of radius $a$ a
distance $D$ apart,

$$\frac{L_\text{ext}}{\ell} = \frac{\mu_0}{\pi}\,\operatorname{acosh}\!\frac{D}{2a},$$

and a round wire with uniform current adds the **internal** inductance $\mu_0/8\pi$ per unit length per wire.

## The jNO code

The geometry carries the material; the constraint list says only what is impressed on the terminals:

```python
loop = jno.shape.line(route, r=RAD, size=2e-3).attach(sigma=CU).name("loop")
sol = jno.peec([v(*at("A")) - v(*at("B")) - 1.0], freq=0.0).solve()  # one volt across the open ends
```

`sol.L` is the total magnetic energy, so it holds the flux inside the copper as well as between the wires.

## Result

| quantity | against | difference |
|---|---|---|
| $R$ | $\rho\ell/A$ | 12 digits |
| $L$ | external term alone | +8.7 % (a different quantity) |
| $L$ | external + internal | −2.0 % (the closed form has no ends) |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/first-steps/two_wire_loop.py:code"
    ```
