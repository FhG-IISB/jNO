# A bimetallic strip curls when heated: thermo-elasticity

<span class="tutorial-tag">FEM</span> [:material-download: `bimetallic_strip.py`](bimetallic_strip.py){ .tutorial-download download="bimetallic_strip.py" }

Bond a stiff layer that hardly expands to a soft layer that expands three times as much, clamp one end,
and heat the strip evenly. Each layer wants to grow by a different amount; the bond forces them to grow
together, so the strip bends toward the side that expands less. This is the thermostat's bimetal, and the
oldest coupled problem in the book: a **temperature field** that enters the elasticity as an eigenstrain,

$$\rho c\,\partial_t T-\nabla\!\cdot(k\nabla T)=q,\qquad
\nabla\!\cdot\boldsymbol\sigma=\mathbf 0,\qquad
\boldsymbol\sigma=\mathbb C:\big(\boldsymbol\varepsilon(\mathbf u)-\alpha\,T\,\mathbf I\big),$$

with a different $E$ and $\alpha$ in each layer (plane stress, so the thermal strain is $\alpha T$ in both
directions). Here $T$ is the temperature rise over the reference state, $q$ is a uniform heating, and
the mechanics is quasi-static: it follows $T(t)$ with no inertia.

![A bimetallic strip curling as it heats: the axial stress, in percent of the soft layer's modulus, on the strip at its true displacement. The stiff top layer (green near the bond) is pulled in tension and the soft bottom layer (purple near the bond) pushed in compression; the strip curls upward, clamped at the left.](bimetallic_strip.gif)

*The computed P2 displacement at true scale (factor 1), one frame per time step, coloured by the axial stress $\sigma_{xx}$ in percent of $E_2$. The stress is derived from the displacement gradient at the vertices and averaged within each layer, because it jumps at the bond.*

## Two materials on one mesh

Each layer is a shape with its own material properties attached; `+` meshes them as two bodies with one
conforming interface, and `d.E`, `d.alpha` read the layer's value in every cell:

```python
top = jno.shape.rect(0, T2, L, T1 + T2, size=0.1).name("layer1").attach(E=E1, alpha=A1)
bottom = jno.shape.rect(0, 0, L, T2, size=0.1).name("layer2").attach(E=E2, alpha=A2)
d = (bottom + top).domain(time=(0.0, T_END, N_STEPS + 1))  # two bodies, one conforming interface
```

## The model is the term list

The temperature and the displacement are two unknowns of one `jno.fem`; the stress is written once, with
the thermal strain inside it, and the elasticity term is $\sigma(u,T):\varepsilon(v)$:

```python
u = d.unknown.vector(2, order=2)  # P2: constant-strain triangles are too stiff in bending
T = d.unknown.scalar(name="T")  # the temperature rise over the reference state
v, S = u.test(), T.test()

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

The heat equation has no boundary term, so every side is insulated and the strip warms evenly: $T = q\,t/\rho c$ in
both layers (the heat capacity is the same). The displacement block has no time derivative, so each step
solves the elasticity for the current temperature.

## The check: Timoshenko's formula

Timoshenko (1925) gave the curvature of a bonded strip of two layers of thickness $t_1,t_2$ (total $h$)
and moduli $E_1,E_2$, heated uniformly by $\Delta T$, with $m=t_1/t_2$, $n=E_1/E_2$ and layer 2 the one that
expands more:

$$\kappa=\frac{6\,(\alpha_2-\alpha_1)\,\Delta T\,(1+m)^2}{h\,\big[\,3(1+m)^2+(1+mn)\big(m^2+\tfrac{1}{mn}\big)\big]}.$$

For small angles the strip is an arc and the tip rises by $\kappa L^2/2$:

```python
m, n, h = T1 / T2, E1 / E2, T1 + T2  # Timoshenko (1925): the curvature of a heated bimetal strip
kappa = 6 * (A2 - A1) * DT_END * (1 + m) ** 2 / (h * (3 * (1 + m) ** 2 + (1 + m * n) * (m**2 + 1 / (m * n))))
exact = kappa * L**2 / 2  # a circular arc of curvature kappa, for small angles
```

## What it produces

11,425 DOFs on 1,319 vertices (P2 displacement, P1 temperature), 60 time steps, about **10 s** on a CPU.

| | computed | Timoshenko ($\kappa = 0.0291$) |
|---|---|---|
| tip deflection | **1.4627** | $\kappa L^2/2 = 1.4545$ |
| ratio | **1.0056** | 1 |

The tip deflection agrees to **0.6 %**; the script asserts 3 %. The temperature is uniform to $10^{-14}$,
and the whole bend is $\kappa L = 0.29$ rad, small enough that the linear theory of both the formula and the
finite elements holds. The drawing is at true scale: the tip rises by 1.46, one and a half strip
thicknesses.

The stress picture is what the formula does not tell you. The stress is a straight line through each layer
with a jump at the bond: the stiff layer is in tension at the bond and the soft layer in compression, and
each is bent on top of that. At the clamp the wall forbids the free cross-section from turning and the stress
concentrates in the corners (the colour range ends at the 99th percentile).

## What this model is not

- **Small deflection.** Linear elasticity and a linear kinematic strain: for a strip that curls through a
  large angle, the geometry would need to be nonlinear.
- **Plane stress, a narrow strip.** A wide plate would bend in both directions (anticlastic curvature);
  Timoshenko's formula is the narrow-strip case.
- **Uniform heating only.** The temperature field is exactly uniform here; with a heated face or a
  convective boundary the same two-term model gives a transient gradient through the thickness, and the
  curvature follows it, which the closed formula does not cover.

**References.** S. Timoshenko, "Analysis of bi-metal thermostats", *J. Opt. Soc. Am.* **11** (1925) 233-255.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/bimetallic_strip.py:code"
    ```
