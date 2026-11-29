# Melting gallium by conduction: the Stefan problem

<span class="tutorial-tag">FEM</span> [:material-download: `gallium_melting_stefan.py`](gallium_melting_stefan.py){ .tutorial-download download="gallium_melting_stefan.py" }

A slab of solid gallium sits just below its melting point of 29.6 °C, and one wall is held 9.7 K hotter than
the other. A melt front starts at the hot wall and moves in; the latent heat that the front must supply makes it
slow. The temperature and the front position are coupled through the latent heat, and the front is a moving
boundary that the mesh does not follow. This is the two-phase **Stefan problem**, written as one fixed-mesh equation for
the **enthalpy** $h$, the heat content that holds both the sensible and the latent part,

$$\partial_t h=\nabla^2T,\qquad h=T+\frac{f(T)}{\mathrm{Ste}},\qquad
f=\operatorname{clip}\!\Big(\frac{T-T_s}{T_\ell-T_s},0,1\Big),$$

where $f$ is the liquid fraction, rising from 0 to 1 across a melting range from the solidus $T_s$ to the liquidus $T_\ell$.
Lengths are in a unit $\ell$, time in $\ell^2/\alpha$ and temperature in units of the wall difference, so the material
enters through two numbers: the Stefan number $\mathrm{Ste}=c\,\Delta T/L=0.0462$ (sensible heat over latent heat) and the
melting point $0.1526$ of the way from the cold to the hot wall. The values of gallium, $c=381.5$ J/(kg K), $L=8.016\times10^{4}$ J/kg, melting point 302.78 K and wall temperatures
311.0 K and 301.3 K, are from the benchmark table of Hannoun, Alexiades and Mai (2003). The solid starts at the
cold wall's temperature and the other three sides are insulated.

![The melting of gallium by conduction, in the units of the model: above, the computed temperature of a thin strip heated from the left wall, with the melting point as a white line; below, the computed temperature along the strip (orange markers) on the exact solution (dashed), with the melting range shaded. The melt front moves in as the square root of time, and the temperature keeps its place on the exact curve.](gallium_melting_stefan.gif)

*The computed temperature (inferno) of the strip, its melting-point isoline, and the temperature along the strip
against the exact solution of the same model, 60 of the 120 steps. The temperature is the computed enthalpy mapped
back through the law $T=h-f/\mathrm{Ste}$.*

## The enthalpy is the unknown

The unknown is the enthalpy, one P1 field, on a long thin strip that makes the problem one-dimensional. The mesh is
fine (0.01) where the front travels and coarsens beyond. The law $f(h)$ is written once and used wherever the
temperature is needed:

```python
liquid = lambda e: jno.np.minimum(jno.np.maximum((e - TH_S) / DH, 0.0), 1.0)  # f(h)

mesh_size = lambda x, y, z: min(0.1, 0.01 + 0.12 * max(0.0, x - 0.6))  # fine where the front travels
d = jno.shape.rect(0, 0, L, HEIGHT, size=mesh_size).domain(time=(0.0, T_END, STEPS + 1))
x, y, t = d.variable("interior", split=True)
left, right, ci = (d.variable(s, split=True) for s in ("left", "right", "initial"))
h = d.unknown.scalar(name="h")  # the enthalpy, P1
s = h.test()
```

## The equation, and where jNO stops

The conservation law $h_t=\nabla\!\cdot\nabla T$ needs $\nabla T=\mathrm{d}T/\mathrm{d}h\,\nabla h$. The book form
would differentiate $T(h)$ directly, but the FEM assembler accepts gradients of unknowns only, not of a function
of one, and the same holds for $\partial_t H(T)$ (git-bug `1d16902`). So the chain rule is written out by hand,
with the slope $\mathrm{d}T/\mathrm{d}h$ equal to 1 outside the melting range and small inside it, and it is frozen
within each Newton step with `jno.lag`, which keeps the iteration stable across the kink and leaves the converged
solution unchanged. The boundary values are terms like any other:

```python
grad = lambda w: jno.np.jacobian(w, [x, y])
dot = jno.np.inner
hq = h.bind(x=x, y=y)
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

`quad_degree=8` is not a luxury. The coefficient $\mathrm{d}T/\mathrm{d}h$ jumps inside a cell where the enthalpy crosses
an edge of the melting range, and the default quadrature misses that jump. In a test on a coarser strip (mesh 0.02, 60 steps) the front at $t=0.3$ lagged the
exact one by 17 % with the default degree and by 9 % with degree 6, against 1.4 % with degree 8 (and 1.7 % with degree 10, a slower assembly). The melting range is
$T_\ell-T_s=0.3$, far wider than the sharp melting point of pure gallium: it is a regularisation that the
mesh has to resolve (a few cells across it), and the exact solution below is the one **of this model**, not of the
sharp melting point.

## The check: an exact solution

For a half-space the model has a similarity solution in $\eta=x/(2\sqrt t)$: liquid for $\eta<\eta_\ell$ with an error-function
profile, the melting range for $\eta_\ell<\eta<\eta_s$ where the latent heat acts as an extra heat capacity (a smaller
diffusivity $1/(1+1/(\mathrm{Ste}\,(T_\ell-T_s)))$) and solid beyond, with the temperature gradient continuous at both edges. Two equations fix the
edges, $\eta_\ell=0.1076$ and $\eta_s=0.3349$, and the liquid length follows by integrating the liquid fraction:

```python
slope = lambda a, e: 2 / np.sqrt(np.pi) * np.exp(-(e**2) / a) / np.sqrt(a)  # d erf(e / sqrt(a)) / de
amp = lambda e: (T_LIQ - T_SOL) / (erf(e[0] / np.sqrt(A_M)) - erf(e[1] / np.sqrt(A_M)))  # T = T_LIQ + amp (erf - erf)
# the gradient of T is continuous at the two edges of the range
edges = lambda e: [
    -(1 - T_LIQ) * slope(1, e[0]) / erf(e[0]) - amp(e) * slope(A_M, e[0]),
    amp(e) * slope(A_M, e[1]) + T_SOL * slope(1, e[1]) / erfc(e[1]),
]
e_l, e_s = fsolve(edges, [0.1, 0.3])
```

The computed liquid length is the integral of $f$ over the strip, read from the rows of `liquid(hq) * s`, and it must follow the exact one:

```python
assert front_err < 0.03 and T_err < 0.03  # the front within 3 % and the temperature within 0.03 of the hot-cold difference
```

At $t=0.3$ the liquid length is 0.1607 against the exact 0.1603; over $0.1\le t\le0.3$ the worst gap is 1.6 %, and the
temperature at the end differs from the exact profile by at most 0.0079 of the wall difference. For comparison, the two-phase solution with a sharp melting point
(Neumann's, front $0.1498$ at $t=0.3$) lies 6.5 % behind the regularised one: that is the price of the wide range.

## What it produces

478 DOFs, 120 steps of 0.0025 up to $t=0.3$. The front advances as $\sqrt t$, as the exact solution says, and the temperature is a smooth fall from the hot wall with a change of slope where the melting range begins. The liquid length is $0.1607$ at $t=0.3$.

## What this is not: the convection

The melting of gallium in a cavity heated from the side is a problem of **natural convection** in the melt, which tilts the front
and drives it, and this page is only its conduction limit. The coupled model adds a Boussinesq buoyancy, a
Carman-Kozeny drag that stops the flow in the solid, and a Taylor-Hood velocity and pressure to this enthalpy equation
(26,550 DOFs on the cavity). Its conduction limit is the check above. But a coupled march at that size is too large to
be a tutorial, and its energy balance (the heat entering the hot wall against the enthalpy stored) did not close in the first steps,
so the convective melt is not shown here and no flow is claimed.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/gallium_melting_stefan.py:code"
    ```
