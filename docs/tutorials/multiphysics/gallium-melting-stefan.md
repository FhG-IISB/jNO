# Melting gallium by conduction: the Stefan problem

<span class="tutorial-tag">FEM</span> [:material-download: `gallium_melting_stefan.py`](gallium_melting_stefan.py){ .tutorial-download download="gallium_melting_stefan.py" }

A slab of solid gallium sits just below its melting point of 29.6 °C, and one wall is held 9.7 K hotter than the other.
A melt front starts at the hot wall and moves in, slowed by the latent heat it has to supply. The front is a moving
boundary that the mesh does not follow: the unknown is the enthalpy, which holds both the sensible and the latent
heat.

![The melting of gallium by conduction, in the units of the model: above, the computed temperature of a thin strip heated from the left wall, with the melting point as a white line; below, the computed temperature along the strip (orange markers) on the exact solution (dashed), with the melting range shaded. The melt front moves in as the square root of time, and the temperature keeps its place on the exact curve.](gallium_melting_stefan.gif)

Above: the computed temperature of the strip, with the melting point as a white line. Below: the temperature along
the strip against the exact solution of the same model.

## The problem

The two-phase Stefan problem as one fixed-mesh equation for the enthalpy $h$, with the liquid fraction $f$ rising
across a melting range from $T_s$ to $T_\ell$:

$$\partial_t h=\nabla^2T,\qquad h=T+\frac{f(T)}{\mathrm{Ste}},\qquad
f=\operatorname{clip}\!\Big(\frac{T-T_s}{T_\ell-T_s},0,1\Big),$$

nondimensional, with the Stefan number $\mathrm{Ste}=c\,\Delta T/L=0.0462$ and the melting point 0.1526 of the way from
the cold to the hot wall (gallium's values, from the benchmark of Hannoun, Alexiades & Mai, 2003). For a half-space
the model has a similarity solution in $\eta=x/(2\sqrt t)$: liquid for $\eta<\eta_\ell$, the melting range, where the
latent heat acts as an extra heat capacity, and solid beyond, with the edges fixed by a continuous gradient at both,
$\eta_\ell=0.1076$ and $\eta_s=0.3349$.

## The jNO code

The law $f(h)$ is written once, and the enthalpy is one P1 unknown on a long thin strip:

```python
liquid = lambda e: jno.np.minimum(jno.np.maximum((e - TH_S) / DH, 0.0), 1.0)  # f(h)
h = d.unknown.scalar(name="h")  # the enthalpy, P1
```

$\nabla T=(\mathrm{d}T/\mathrm{d}h)\,\nabla h$, with the slope 1 outside the melting range and small inside it, frozen within
each Newton step by `jno.lag`. The coefficient jumps inside a cell, so the quadrature is high:

```python
dT = 1 - jno.np.where((hq > TH_S) * (hq < TH_S + DH), 1.0, 0.0) / (STE * DH)  # dT/dh: 1, or small inside the range

fem = jno.fem(
    [
        h.bind(x=x, y=y, t=t).t * s + jno.lag(dT) * dot(grad(hq), grad(s)),  # h_t = div grad T, with grad T = dT/dh grad h
        h(*left) - (1 + 1 / STE),  # the hot wall: T = 1 and liquid
        h(*right) - 0.0,  # the cold wall; top and bottom are insulated
        h(*ci) - 0.0,  # solid gallium at the cold temperature
    ],
    quad_degree=8,  # the law has a kink inside a cell: integrate it finely
)
traj = np.asarray(fem.solve(nonlinear=jno.solve.newton(direct=True), linear=jno.solve.lu(backend="host")).eval())
```

## Result

478 unknowns, 120 steps to $t=0.3$. The liquid length, the integral of $f$, follows $\sqrt t$:

| check | result |
|---|---|
| liquid length at $t=0.3$ | 0.1607 (exact 0.1603) |
| worst gap over $0.1\le t\le0.3$ | 1.6 % |
| temperature at the end against the exact profile | within 0.0079 of the wall difference |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/gallium_melting_stefan.py:code"
    ```
