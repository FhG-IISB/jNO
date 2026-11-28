# A piezoelectric bimorph bends with the voltage: electro-mechanics

<span class="tutorial-tag">FEM</span> [:material-download: `piezo_bimorph.py`](piezo_bimorph.py){ .tutorial-download download="piezo_bimorph.py" }

A piezoelectric ceramic strains when a field is applied across it, and produces a voltage when it is strained. Bond
two layers poled in *opposite* directions into a cantilever and put a voltage across the pair: the same field makes
one layer longer and the other shorter, and the beam bends. This is the series **bimorph**, the actuator in a
piezo fan, a valve or a micro-positioner, and a coupled problem in two fields, the **displacement** $\mathbf u$ and
the **electric potential** $\varphi$, linked by the piezoelectric coupling tensor $\mathbf e$,

$$\nabla\!\cdot\!\big(\mathbb C\boldsymbol\varepsilon-\mathbf e^{\mathsf T}\mathbf E\big)=\mathbf 0,\qquad
\nabla\!\cdot\!\big(\mathbf e\,\boldsymbol\varepsilon+\boldsymbol\kappa^{\varepsilon}\mathbf E\big)=0,\qquad
\mathbf E=-\nabla\varphi,$$

in plane stress, with a PZT-5A-like ceramic ($Y=61$ GPa, $d_{31}=-171$ pC/N, $d_{33}=374$ pC/N, permittivity
$\kappa^\sigma=1730\,\varepsilon_0$). The beam is 20 mm long and 1 mm thick, two layers of 0.5 mm, clamped at
the left; the top face is the electrode at the voltage, the bottom face is grounded, and there is no electrode
between the layers. The coupling tensor changes sign with the poling, $+\mathbf e$ in the upper layer and $-\mathbf e$ in the lower.

![A piezoelectric bimorph cantilever bending as the voltage across it swings through one sine period, in millimetres, clamped at the left: the computed electric field along the poling, from -500 to 500 V/mm, in two layers (teal and brown, which swap as the voltage reverses), with the lines of the potential every 100 V in white and the two electrodes in ink. At +500 V the beam bends down, at -500 V up; the beam is drawn at 60 times its true displacement.](piezo_bimorph.gif)

*The computed beam at sixty times its displacement, one frame per step of one voltage period. The colour is the field
component along each layer's own poling axis, $\mathbf E\!\cdot\!\mathbf p$, taken from the potential on each triangle: the two
layers are poled oppositely in a field that points the same way in both, so they carry opposite signs, and the
bend follows from that difference. The frames of the sine are the solved state at +500 V scaled by $V(t)/500$ V: the model is
linear, and the script checks the scaling (below).*

## The ceramic and its sign convention

Lengths are in millimetres, forces in newtons and potentials in volts, with charge in millicoulombs, so stress is in
MPa and the coupling $e$ in mC/mm$^2$. The strain constants $d_{31}$ and $d_{33}$ (strain per field along the poling
axis) are the data sheet's; in plane stress the stress per unit field is $e_{31}=(\lambda+2\mu)d_{31}+\lambda d_{33}$,
$e_{33}=\lambda d_{31}+(\lambda+2\mu)d_{33}$ with the plane-stress Lame constants, and the permittivity at constant
strain is $\kappa^\varepsilon=\kappa^\sigma-\mathbf e\!\cdot\!\mathbf d$:

```python
# PZT-5A-like ceramic in mm, N, V and mC (so MPa for stress, mC/mm^2 for charge density)
Y, NU = 6.1e4, 0.3  # Young's modulus (MPa) and Poisson ratio of the ceramic
D31, D33 = -1.71e-7, 3.74e-7  # piezoelectric strain constants (mm/V): strain per field along the poling axis
KAPPA = 1.53e-8  # permittivity at constant stress (mC/(V mm))
L, T, VOLTS = 20.0, 1.0, 500.0  # the beam's length and total thickness (mm), the voltage across it
lam, mu = Y * NU / (1 - NU**2), Y / (2 * (1 + NU))  # plane-stress Lame parameters
E31, E33 = (lam + 2 * mu) * D31 + lam * D33, lam * D31 + (lam + 2 * mu) * D33  # stress per unit field, plane stress
KAPPA_S = KAPPA - (E31 * D31 + E33 * D33)  # permittivity at constant strain
```

## Two layers, opposite poling

The layers are two shapes meshed as bodies with one conforming interface, as in the bimetallic strip, and each carries
its poling direction as a property, `pol`, that every cell reads: $+1$ along $+y$ and $-1$ along $-y$. Both fields are
P2 on the one mesh:

```python
# two bonded layers, poled in opposite directions (pol = +1: along +y, -1: along -y)
up = jno.shape.rect(0, T / 2, L, T, size=0.06).name("up").attach(pol=1.0)
down = jno.shape.rect(0, 0, L, T / 2, size=0.06).name("down").attach(pol=-1.0)
d = (down + up).domain()
x, y, _ = d.variable("interior", split=True)
root, top, bottom = (d.variable(side, split=True) for side in ("left", "top", "bottom"))
u, phi = d.unknown.vector(2, order=2), d.unknown.scalar(name="phi", order=2)
v, psi = u.test(), phi.test()
```

## The coupling is the term list

The two equations are the weak forms of $\nabla\!\cdot\boldsymbol\sigma=0$ and $\nabla\!\cdot\mathbf D=0$ with the coupling
written once, `couple`, the tensor $\mathbf e$ acting on a strain, and used twice: in the mechanical equation as the
stress the field produces, $\mathrm{pol}\,\varphi_{,y}\,\mathbf e\!:\!\boldsymbol\varepsilon(\mathbf v)$, and in the electrical equation as
the charge the strain produces, $\mathrm{pol}\,\psi_{,y}\,\mathbf e\!:\!\boldsymbol\varepsilon(\mathbf u)$. The ceramic is poled along $y$,
so only $E_y$ couples. The function takes the voltage so that the check can ask for a second one:

```python
grad, eps, tr = (lambda w: jno.np.jacobian(w, [x, y])), (lambda w: jno.np.symgrad(w, [x, y])), jno.np.trace
dot, ddot = jno.np.inner, lambda a, b: jno.np.inner(a, b, n_contract=2)
stress = lambda w: 2 * mu * eps(w) + lam * tr(eps(w)) * jno.np.identity(2)  # the ceramic's elastic stress
couple = lambda w: E31 * eps(w)[..., 0, 0] + E33 * eps(w)[..., 1, 1]  # e : eps(w), the coupling tensor on a strain
phi_y, psi_y = phi.bind(x=x, y=y).y, psi.bind(x=x, y=y).y


def bimorph(volts):
    """u and phi with the top electrode at `volts` and the bottom one grounded (the two layers share one field)."""
    fem = jno.fem(
        [
            ddot(stress(u), eps(v)) + d.pol * phi_y * couple(v),  # div(C eps - e E) = 0, E = -grad phi
            KAPPA_S * dot(grad(phi), grad(psi)) - d.pol * psi_y * couple(u),  # div(e eps + kappa E) = 0
            u(*root) - (0.0, 0.0),  # clamped root
            phi(*top) - volts,
            phi(*bottom) - 0.0,
        ]
    )
    sol = fem.solve(linear=jno.solve.lu())
    return fem, np.asarray(sol.u).reshape(-1, 2), np.asarray(sol.phi)
```

The electrodes are the two Dirichlet conditions on $\varphi$; the top and bottom faces are the whole electrode
area, and the potential inside is whatever the equations make of it.

## The check: the bimorph formula

For a bimorph of two equal layers, poled oppositely under the same field $E=V/t$, each layer wants to stretch by
$\pm d_{31}E$ along the beam. Euler-Bernoulli bending of a beam with that strain jump gives the curvature
$\kappa=3\,d_{31}V/t^2$, and a cantilever of length $L$ deflects at its tip by

$$\delta=\frac{\kappa L^2}{2}=\frac{3\,d_{31}\,V\,L^2}{2\,t^2}$$

(the sign of $\delta$ is that of $d_{31}V$ for a top electrode at $+V$ over a layer poled along $+y$). The formula assumes
a slender beam, $\sigma_y=0$, and the field $V/t$ uniform: it leaves out how the bending itself charges the layers
and changes the field. Keeping that, with $k_{31}^2=Yd_{31}^2/\kappa^\sigma$, the same beam theory gives
$\delta\,(1-k_{31}^2)/(1-\tfrac34k_{31}^2)$, a 3 % reduction for this ceramic ($k_{31}^2=0.117$). The script
asserts the plain formula to 5 % and the corrected one to 1 %, and the linearity of the model with a second solve at
$-V/2$:

```python
fem, disp, pot = bimorph(VOLTS)
tip = np.asarray(fem.field_points[fem.block_index(u)])[:, 0] > L - 1e-9
deflection = disp[tip, 1].mean()
classical = 3 * D31 * VOLTS * L**2 / (2 * T**2)  # series bimorph, E = V/t in both layers
k2 = Y * D31**2 / KAPPA  # electromechanical coupling k31^2: the field the beam's own bending feeds back
corrected = classical * (1 - k2) / (1 - 0.75 * k2)
half = bimorph(-VOLTS / 2)[1]  # linear problem: half the voltage, reversed, gives -1/2 of the displacement
print(f"bimorph: {fem.dofs} DOFs; tip deflection {deflection:.5f} mm, 3 d31 V L^2 / (2 t^2) = {classical:.5f} mm")
print(f"  ratio {deflection / classical:.4f}; with the coupling correction ({k2:.3f}) {deflection / corrected:.4f}")
assert abs(deflection / classical - 1) < 0.05  # the beam formula, to the slenderness and the coupling it neglects
assert abs(deflection / corrected - 1) < 0.01 and np.abs(half + disp / 2).max() < 1e-9 * np.abs(disp).max()
```

## What it produces

83,115 DOFs on a mesh of 0.06 mm, **19 s** on a CPU for the two solves.

| tip deflection (mm) | computed | formula |
|---|---|---|
| $3d_{31}VL^2/(2t^2)$ | **-0.04943** | -0.05130 |
| with the $k_{31}^2$ correction | **-0.04943** | -0.04966 |

The computed deflection is **0.9635** of the textbook formula and **0.9953** of the corrected one, so the finite
elements reproduce the beam theory to half a percent and show the 3.7 % it leaves out. The tip moves 0.049 mm, 0.25 % of the length, which is why the figure draws it at sixty times; the field in the layers is
the applied 500 V/mm (0.5 MV/m) and the sign of the bend flips with the voltage. The linearity check
holds to $10^{-9}$: the displacement at $-V/2$ is $-\tfrac12$ of that at $V$.

## What this model is not

- **Quasi-static and linear.** No inertia (the beam follows the voltage at once) and no hysteresis or saturation:
  real ceramics are close to linear at moderate fields, and a PZT driven hard is not.
- **Plane stress, one poling axis.** A beam much wider than it is thick would be closer to plane strain, and
  the shear coupling $d_{15}$ is left out; with only $d_{31}$ and $d_{33}$ the plane model reproduces the
  formula's $d_{31}$ bending.
- **Ideal electrodes.** The whole top and bottom faces are equipotentials and the interface carries no charge.

**References.** A. Erturk and D. J. Inman, *Piezoelectric Energy Harvesting* (Wiley, 2011) (the bimorph
cantilever); IEEE Standard on Piezoelectricity, ANSI/IEEE Std 176-1987.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/piezo_bimorph.py:code"
    ```
