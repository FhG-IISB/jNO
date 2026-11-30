# A bimetallic strip curls when heated: thermo-elasticity

<span class="tutorial-tag">FEM</span> [:material-download: `bimetallic_strip.py`](bimetallic_strip.py){ .tutorial-download download="bimetallic_strip.py" }

Bond a stiff layer that hardly expands to a soft layer that expands three times as much, clamp one end and heat the
strip. Each layer wants to grow by a different amount, the bond forces them together, and the strip bends towards
the side that expands less: the bimetal of a thermostat.

![A bimetallic strip curling as it heats: the axial stress, in percent of the soft layer's modulus, on the strip at its true displacement. The stiff top layer (green near the bond) is pulled in tension and the soft bottom layer (purple near the bond) pushed in compression; the strip curls upward, clamped at the left.](bimetallic_strip.gif)

The computed displacement at true scale, coloured by the axial stress $\sigma_{xx}$ in percent of $E_2$.

## The problem

A temperature field that enters the elasticity as an eigenstrain, with a different $E$ and $\alpha$ in each layer
(plane stress, quasi-static):

$$\rho c\,\partial_t T-\nabla\!\cdot(k\nabla T)=q,\qquad
\nabla\!\cdot\boldsymbol\sigma=\mathbf 0,\qquad
\boldsymbol\sigma=\mathbb C:\big(\boldsymbol\varepsilon(\mathbf u)-\alpha\,T\,\mathbf I\big).$$

Timoshenko (1925) gave the curvature of a bonded strip of two layers ($m=t_1/t_2$, $n=E_1/E_2$, total thickness $h$)
heated by $\Delta T$:

$$\kappa=\frac{6\,(\alpha_2-\alpha_1)\,\Delta T\,(1+m)^2}{h\,\big[\,3(1+m)^2+(1+mn)\big(m^2+\tfrac{1}{mn}\big)\big]},$$

and for small angles the tip rises by $\kappa L^2/2$.

## The jNO code

Each layer is a shape with its own material attached; `+` meshes them with one conforming interface, and `d.E`,
`d.alpha` read the layer's value in every cell:

```python
top = jno.shape.rect(0, T2, L, T1 + T2, size=0.1).name("layer1").attach(E=E1, alpha=A1)
bottom = jno.shape.rect(0, 0, L, T2, size=0.1).name("layer2").attach(E=E2, alpha=A2)
d = (bottom + top).domain(time=(0.0, T_END, N_STEPS + 1))  # two bodies, one conforming interface
```

The temperature and the displacement are two unknowns of one `jno.fem`, and the stress holds the thermal strain:

```python
mu, lam = d.E / (2 * (1 + NU)), d.E * NU / (1 - NU**2)  # plane-stress Lame parameters, layer by layer
sigma = lambda w, Tw: 2 * mu * eps(w) + (lam * tr(eps(w)) - d.E * d.alpha * Tw / (1 - NU)) * jno.np.identity(2)

fem = jno.fem(
    [
        RHOC * T.bind(x=x, y=y, t=t).t * S + K * dot(grad(T), grad(S)) - RHOC * DT_END / T_END * S,  # uniform heating
        ddot(sigma(u, T), eps(v)),  # sigma(u, T) : eps(v) = 0, quasi-static
        u(*root) - (0.0, 0.0),  # clamped root
        T(*ci) - 0.0,
    ]
)
```

## Result

11,425 unknowns, 60 time steps:

| | computed | Timoshenko |
|---|---|---|
| tip deflection | 1.4627 | 1.4545 ($\kappa=0.0291$) |
| ratio | 1.0056 | 1 |

The stress jumps at the bond: the stiff layer is in tension there, the soft one in compression, each bent on top of
that.

**Reference.** S. Timoshenko, "Analysis of bi-metal thermostats", *J. Opt. Soc. Am.* **11** (1925) 233–255.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/bimetallic_strip.py:code"
    ```
