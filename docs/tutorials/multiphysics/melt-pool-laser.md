# A laser melt pool: melting, thermal stress and distortion

<span class="tutorial-tag">FEM</span> [:material-download: `melt_pool_laser.py`](melt_pool_laser.py){ .tutorial-download download="melt_pool_laser.py" }

A laser crosses a steel plate at 0.15 m/s. Metal melts behind it, the pool travels with the beam, and when the beam
leaves the pool freezes and the plate cools. The hot solid around the pool wants to expand and is held by the cold
metal, so it carries a large stress; the liquid carries none. The whole chain, laser, conduction with latent heat,
melt pool, thermal stress, freezing, is one term list marched once.

![A laser crossing a steel plate, in two panels of the top 0.4 mm of the plate. Above, the computed temperature from 300 K (dark) to 2800 K (light yellow) with a white contour at the 1690 K solidus that outlines the melt pool, and a marker for the laser position. Below, the von Mises stress of the solid in GPa on its own colour scale: a ring of high stress hugs the pool, the liquid inside carries none, and the stress fades as the pool freezes after the beam leaves at 6 ms.](melt_pool_laser.gif)

Above: the temperature, with the solidus as a white line. Below: the von Mises stress of the solid, on one scale for
every frame. The plate is 1.2 mm long and 0.4 mm deep.

## The problem

Conduction with latent heat as an apparent heat capacity, and plane-strain thermo-elasticity with moduli that vanish
in the liquid:

$$\rho\,c_{\text{eff}}(T)\,\dot T = \nabla\!\cdot(k\nabla T),\qquad c_{\text{eff}} = c_p + L_f\,\frac{\mathrm{d}f_\ell}{\mathrm{d}T},\qquad \nabla\!\cdot\boldsymbol\sigma = 0,$$

$$\boldsymbol\sigma = (1-f_\ell)^2\Big[2G\,\boldsymbol\varepsilon(\mathbf w) + \lambda\,\mathrm{tr}\,\boldsymbol\varepsilon(\mathbf w)\,\mathbf I - (3\lambda + 2G)\,\alpha\,(T - T_0)\,\mathbf I\Big],$$

with $f_\ell$ a smooth ramp through the mushy range. Radiation $\varepsilon\sigma(T^4-T_0^4)$ is written as
$h_\text{rad}(T)(T-T_0)$ with $h_\text{rad}=\varepsilon\sigma(T^2+T_0^2)(T+T_0)$. A plate heated by $\Delta T$ everywhere
and free to expand has no in-plane stress; in plane strain its von Mises stress is $E\alpha\Delta T$.

## The jNO code

The phase change, the moving source and the coupling are all terms. The latent heat is a formula:

```python
fl = 0.5 * (1.0 + tanh((Ti - T_MID) / T_HALF))
c_eff = CP + L_FUS * 0.5 * (1.0 - tanh((Ti - T_MID) / T_HALF) ** 2) / T_HALF
```

The liquid goes soft, so it is in the stress equation but carries almost none of it:

```python
solid = (1.0 - fl) ** 2 + E_MIN
thermal = lambda f: (3 * LAM + 2 * G_EL) * ALPHA * (Ti - T0) * f  # the stress that blocked thermal expansion would carry
sigma = jno.lag(solid) * (2 * G_EL * eps(w) + LAM * tr(eps(w)) * I2 - thermal(I2))
```

The pool is about 50 µm deep in a 400 µm plate, so the mesh is graded: `size=` takes a function of position.

```python
h_of = lambda x, y, z: (
    H_FINE + (H_COARSE - H_FINE) * min(1.0, max(0.0, (LY - y) / BAND))
)  # three arguments, as gmsh calls it
d = jno.shape.rect(0, 0, LX, LY, size=h_of).domain(time=(0.0, T_END, NSTEPS + 1))
```

The stress is read from the solution: `fem.eval` of an expression times the test function, divided by the rows of the
test function alone, is a nodal average.

```python
lump = np.asarray(fem.eval(1.0 * S, traj[0]))[fem.blocks[fem.block_index(T)]]  # nodal weights: rows of a term are integrals
vm = lambda state: np.asarray(fem.eval(mises * S, state))[fem.blocks[fem.block_index(T)]] / lump  # nodal average per step
```

## Result

4,280 nodes, 12,840 unknowns, 2000 steps over 20 ms:

| | |
|---|---|
| peak temperature | 2756 K (solidus 1690 K) |
| melt pool | 350 µm long, 53 µm deep (13 cells through the depth) |
| pool at 20 ms | frozen, 450 K |
| peak distortion | 13.143 µm; surface rise 6.20 µm against the bound $\alpha\,\Delta T\sqrt{\alpha t}=6.43$ µm |
| peak von Mises stress | 5.25 GPa in the solid; below 0.0001 GPa at the pool's hottest node |
| plate heated evenly by 300 K | 1.0200 GPa everywhere, $E\alpha\Delta T$ to six digits |

The stress is the linear-elastic response: steel yields near 0.3 GPa, and the model has no plasticity, so it keeps
no residual stress once the temperature is uniform again.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/melt_pool_laser.py:code"
    ```
