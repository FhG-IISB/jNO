# A thermal barrier coating: two meshes, one solve

<span class="tutorial-tag">FEM</span> [:material-download: `tied_coating_multiscale.py`](tied_coating_multiscale.py){ .tutorial-download download="tied_coating_multiscale.py" }

A thin ceramic coating on a thick metal substrate, like the coating on a turbine blade. The layer is 20 times thinner
and 20 times less conductive, so it carries the same temperature drop as the whole substrate beneath it: all the
action is inside a sliver. Each body gets its own mesh, and the two are tied across the interface.

![The computed temperature on both meshes, in YlOrRd. Left: the whole body, the thin coating on top and a dashed window on the interface. Right: that window with both meshes drawn, the fine coating mesh above the coarse substrate mesh; the temperature rises by half its range across the coating alone.](tied_coating_multiscale.png)

The computed temperature on the two meshes; the black line is the interface, where the node layouts do not match.

## The problem

Steady conduction, a flux $q$ into the top and $T=0$ at the base. In series the thermal resistances $L/k$ add, so

$$T_\text{interface} = \frac{q L_\text{sub}}{k_\text{sub}} = 0.050,
\qquad
T_\text{top} = T_\text{interface} + \frac{q L_\text{film}}{k_\text{film}} = 0.100 .$$

The coating, 5 % of the thickness, carries half the temperature rise.

## The jNO code

`conforming=False` meshes each body at its own size, so the shared surface exists twice. The tie `T(fine) - T(main)`
glues them with a mortar (integrated) constraint, and it is one more entry in the list:

```python
d = jno.shape.regions(
    substrate=jno.shape.rect(0, 0, 1, L_SUB, size=H_SUB),
    coating=jno.shape.rect(0, L_SUB, 1, L_SUB + L_FILM, size=H_FILM),
    conforming=False,  # no fragment: each body keeps its own mesh and the shared surface exists twice
).domain()
T = d.unknown()
phi = T.test()

fem = jno.fem(
    [
        K_SUB * (Ts.x * ps.x + Ts.y * ps.y),  # steady conduction in each body
        K_FILM * (Tc.x * pc.x + Tc.y * pc.y),
        -Q * phi.bind(x=xt, y=yt),  # flux in at the top
        T(*fine) - T(*main),  # the tie, a mortar constraint between the two node layouts
        T(*d.variable("bottom", split=True)) - 0.0,
    ]
)
```

The first side of the tie is the secondary, whose interface unknowns are eliminated, so it is the finer one.

## Result

| | asked $h$ | coating $h$ | substrate $h$ |
|---|---|---|---|
| one conforming mesh | 0.0125 / 0.12 | 0.0227 | 0.0995 |
| two tied meshes | 0.0125 / 0.12 | 0.0119 | 0.1084 |

```text
Coating (tied, two mesh resolutions): dofs=620
  T at interface  FEM=0.05000  exact=0.05000
  T at top        FEM=0.10000  exact=0.10000
  the 0.05-thick coating carries 50% of the temperature rise
```

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/tied_coating_multiscale.py:code"
    ```
