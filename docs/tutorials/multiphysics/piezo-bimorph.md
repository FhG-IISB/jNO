# A piezoelectric bimorph bends with the voltage: electro-mechanics

<span class="tutorial-tag">FEM</span> [:material-download: `piezo_bimorph.py`](piezo_bimorph.py){ .tutorial-download download="piezo_bimorph.py" }

A piezoelectric ceramic strains when a field is applied across it. Bond two layers poled in opposite directions into
a cantilever and put a voltage across the pair: the same field makes one layer longer and the other shorter, and
the beam bends. This is the series bimorph, the actuator in a piezo fan or a micro-positioner.

![A piezoelectric bimorph cantilever bending as the voltage across it swings through one sine period, in millimetres, clamped at the left: the computed electric field along the poling, from -500 to 500 V/mm, in two layers (teal and brown, which swap as the voltage reverses), with the lines of the potential every 100 V in white and the two electrodes in ink. At +500 V the beam bends down, at -500 V up; the beam is drawn at 60 times its true displacement.](piezo_bimorph.gif)

The beam over one voltage period, at sixty times its displacement, coloured by the field along each layer's own
poling axis; the white lines are equipotentials.

## The problem

Displacement $\mathbf u$ and potential $\varphi$, linked by the piezoelectric coupling tensor $\mathbf e$, in plane stress:

$$\nabla\!\cdot\!\big(\mathbb C\boldsymbol\varepsilon-\mathbf e^{\mathsf T}\mathbf E\big)=\mathbf 0,\qquad
\nabla\!\cdot\!\big(\mathbf e\,\boldsymbol\varepsilon+\boldsymbol\kappa^{\varepsilon}\mathbf E\big)=0,\qquad
\mathbf E=-\nabla\varphi,$$

with a PZT-5A-like ceramic. $\mathbf e$ is $+$ in the upper layer and $-$ in the lower. Euler–Bernoulli bending with the
strain jump $\pm d_{31}V/t$ gives the tip deflection

$$\delta=\frac{3\,d_{31}\,V\,L^2}{2\,t^2},$$

and keeping the field that the bending itself feeds back, with $k_{31}^2=Yd_{31}^2/\kappa^\sigma$, multiplies it by
$(1-k_{31}^2)/(1-\tfrac34k_{31}^2)$.

## The jNO code

Two layers meshed with one conforming interface, each carrying its poling direction `pol`; both fields are P2:

```python
up = jno.shape.rect(0, T / 2, L, T, size=0.06).name("up").attach(pol=1.0)
down = jno.shape.rect(0, 0, L, T / 2, size=0.06).name("down").attach(pol=-1.0)
d = (down + up).domain()
u, phi = d.unknown.vector(2, order=2), d.unknown.scalar(name="phi", order=2)
```

The coupling is written once, `couple`, the tensor $\mathbf e$ on a strain, and used in both equations; the electrodes
are the two Dirichlet conditions on $\varphi$:

```python
couple = lambda w: E31 * eps(w)[..., 0, 0] + E33 * eps(w)[..., 1, 1]  # e : eps(w), the coupling tensor on a strain
phi_y, psi_y = phi.bind(x=x, y=y).y, psi.bind(x=x, y=y).y
fem = jno.fem(
    [
        ddot(stress(u), eps(v)) + d.pol * phi_y * couple(v),  # div(C eps - e E) = 0, E = -grad phi
        KAPPA_S * dot(grad(phi), grad(psi)) - d.pol * psi_y * couple(u),  # div(e eps + kappa E) = 0
        u(*root) - (0.0, 0.0),  # clamped root
        phi(*top) - volts,
        phi(*bottom) - 0.0,
    ]
)
```

## Result

83,115 unknowns, 500 V across a beam 20 mm long and 1 mm thick:

| tip deflection | value |
|---|---|
| computed | −0.04943 mm |
| $3d_{31}VL^2/(2t^2)$ | −0.05130 mm (ratio 0.9635) |
| with the $k_{31}^2$ correction | −0.04966 mm (ratio 0.9953) |

A second solve at $-V/2$ gives $-\tfrac12$ of the displacement to $10^{-9}$: the model is linear.

**References.** A. Erturk and D. J. Inman, *Piezoelectric Energy Harvesting* (Wiley, 2011); IEEE Standard on
Piezoelectricity, ANSI/IEEE Std 176-1987.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/piezo_bimorph.py:code"
    ```
