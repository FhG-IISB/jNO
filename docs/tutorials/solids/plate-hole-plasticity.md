# Plate with a hole loaded past yield

<span class="tutorial-tag">FEM</span> [:material-download: `plate_hole_plasticity.py`](plate_hole_plasticity.py){ .tutorial-download download="plate_hole_plasticity.py" }

A plate with a round hole is pulled until the metal yields. The stress at the edge of the hole is three times the
applied stress, so the plastic zone starts there and spreads into the ligament as two crossing bands. When the load
comes off, a permanent plastic strain and a compressive residual stress stay behind. Plasticity is not a module in
jNO: the return map is a formula in the term list, and the plastic state is a named update.

![Left, the equivalent plastic strain in units of the yield strain, white where the material is still elastic; right, the von Mises stress in units of the yield stress, both on the deformed plate. The load is raised from zero: the plastic zone appears at the hole edge on the axis across the load, then spreads as two crossing bands inclined to the load. During unloading the stress falls and the plastic strain stays.](plate_hole_plasticity.gif)

Left: the equivalent plastic strain in yield strains, white where the material is elastic. Right: the von Mises
stress in units of $\sigma_y$. The load rises to 2.6 times first yield and comes off again.

## The problem

Plane-strain $J_2$ plasticity with linear isotropic hardening, $E=200$, $\nu=0.3$, $\sigma_y=0.2$, $H=10$, on a quarter
plate of side $10a$. At each load step the stress is the elastic predictor about the previous plastic state,
returned radially onto the hardened yield surface:

$$
D=\operatorname{dev}(\varepsilon(u)-\varepsilon^p_{n-1}),\quad
\Delta\gamma=\frac{\max\big(\sqrt{6}\,\mu\,\|D\|-(\sigma_y+H p_{n-1}),\,0\big)}{3\mu+H},\quad
\sigma=K\operatorname{tr}\varepsilon\,I+2\mu\Big(D-\sqrt{\tfrac32}\,\Delta\gamma\,\tfrac{D}{\|D\|}\Big),
$$

and the state advances by $\varepsilon^p_n=\varepsilon^p_{n-1}+\sqrt{3/2}\,\Delta\gamma\,D/\|D\|$, $p_n=p_{n-1}+\Delta\gamma$.
Kirsch's elastic solution for an infinite plate gives the stress along the ligament,
$\sigma_{xx}(0,y)=\tfrac{p}{2}(2+a^2/y^2+3a^4/y^4)$, three times the load at the hole edge.

## The jNO code

The return map, as it reads; `ep.i(-1)` and `al.i(-1)` are the previous step's plastic strain and hardening:

```python
e = eps(u)
D, Dz = e - ep.i(-1) - tr(e) / 3 * I2, tr(ep.i(-1)) - tr(e) / 3  # deviatoric elastic predictor, in plane and out of plane
dd = jno.np.sqrt(ddot(D, D) + Dz**2 + 1e-30)  # its norm (the 1e-30 keeps it differentiable at zero)
dg = jno.np.maximum(rt * 2 * mu * dd - (sy + H * al.i(-1)), 0.0) / (3 * mu + H)  # plastic multiplier of the return map
n = D / dd  # flow direction
s2, szz = 2 * mu * (D - rt * dg * n), 2 * mu * (Dz - rt * dg * Dz / dd)  # deviatoric stress, in plane and out of plane
sigma = K * tr(e) * I2 + s2  # returned Cauchy stress
```

The load path is the pseudo-time `tau` of the domain. Equilibrium, the load, the state updates `.evolves(...)` and a
nodal readout of the quadrature-point fields are one term list, and `fem.solve()` returns every load step; the
Newton tangent is the consistent elastoplastic one, by automatic differentiation:

```python
fem = jno.fem(
    [
        ddot(sigma, eps(v)),  # equilibrium
        -load * v.bind(x=cr[0], y=cr[1], tau=cr[-1])[0],  # the pull on the right edge
        ep.evolves(ep.i(-1) + rt * dg * n),  # plastic strain advances
        al.evolves(al.i(-1) + dg),  # hardening advances
        jno.np.inner(post - jno.np.vector(mises, sigma[..., 0, 0], al.i(-1) + dg), q, n_contract=1),  # nodal readout
        u(*cl)[0] - 0.0,  # symmetry: no x displacement on x = 0
        u(*cb)[1] - 0.0,  # symmetry: no y displacement on y = 0
    ]
)
traj = np.asarray(fem.solve())  # (steps, dofs): the whole load path
```

## Result

24970 unknowns, 100 load steps:

| check | result | reference |
|---|---|---|
| stress concentration at the hole edge | 3.084 | 3 (Kirsch, infinite plate) |
| ligament profile, $a<y<3a$ | within 2.7 % | Kirsch |
| first plastic step | load 0.0760 | 0.0730 from the elastic solution |
| von Mises stress above $\sigma_y+Hp$ | at most 3 % of $\sigma_y$ | 0 |
| residual $\sigma_{xx}$ at the hole edge after unloading | $-1.3\,\sigma_y$ | compressive |

The finite plate carries the same force through a narrower ligament than the infinite one, hence 3.084 rather than 3.
The residual stress is large enough that the hole edge yields again in compression while the load comes off.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/plate_hole_plasticity.py:code"
    ```
