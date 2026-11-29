# Plate with a hole loaded past yield

<span class="tutorial-tag">FEM</span> [:material-download: `plate_hole_plasticity.py`](plate_hole_plasticity.py){ .tutorial-download download="plate_hole_plasticity.py" }

A square plate with a central circular hole is pulled in one direction until the material yields. The elastic
stress at the edge of the hole is three times the applied stress (Kirsch), so the plastic zone starts there, at
$90^\circ$ to the load, and spreads from the hole into the ligament. The material is von Mises ($J_2$) plastic with
linear isotropic hardening; the load is raised in 70 steps to 2.6 times the load at which the hole edge first yields,
then removed in 30, which leaves a permanent plastic strain and a residual stress. Plasticity is not a module in jNO:
the return map is a formula in the term list, and the plastic state is a named update
([Elasto-plasticity](../../methods/fem/formulations.md)).

![Left, the equivalent plastic strain in units of the yield strain, white where the material is still elastic; right, the von Mises stress in units of the yield stress, both on the deformed plate. The load is raised from zero: the plastic zone appears at the hole edge on the axis across the load, then spreads as two crossing bands inclined to the load. During unloading the stress falls and the plastic strain stays.](plate_hole_plasticity.gif)

The computed quarter plate ($x,y\ge 0$) is reflected across the two symmetry axes to draw the whole hole, with the
displacement multiplied by 60 (the dashed circle is the undeformed hole). The equivalent plastic strain $p$ is in
units of the yield strain $\sigma_y/E$; stress in units of $\sigma_y$. Both fields are nodal projections of the
quadrature-point values (below), so the colours are smooth but a few percent blurred at the edges. The load, the
stress $\sigma_{xx}$ on the right edge in units of $\sigma_y$, is in the label of the right panel (up while it
rises, down while it falls). The window shows the hole and the region within $3.5a$ of it.

## The model

The plate is thick, so the state is **plane strain** ($\varepsilon_{zz}=0$): the hole's axis is long compared to
the plate's thickness and nothing relaxes along it. Plane strain is also what jNO's 2-D return map is, and it keeps
the formula short. The plastic strain is deviatoric, so $\varepsilon^p_{zz}=-\operatorname{tr}\varepsilon^p$ and
the elastic out-of-plane strain is $\operatorname{tr}\varepsilon^p$. With $E=200$, $\nu=0.3$ the yield stress is
$\sigma_y=0.2$ ($\sigma_y/E=10^{-3}$) and the hardening modulus $H=10$ ($H/E=0.05$); the hole has radius
$a=1$ in a quarter plate of side $10a$, under the stress $p_x$ on the right edge, with symmetry conditions
$u_x=0$ on $x=0$ and $u_y=0$ on $y=0$.

At each load step the stress is the elastic predictor about the previous plastic state, returned radially onto the
hardened yield surface:

$$
D=\operatorname{dev}(\varepsilon(u)-\varepsilon^p_{n-1}),\quad
\Delta\gamma=\frac{\max\big(\sqrt{6}\,\mu\,\|D\|-(\sigma_y+H p_{n-1}),\,0\big)}{3\mu+H},\quad
\sigma=K\operatorname{tr}\varepsilon\,I+2\mu\Big(D-\sqrt{\tfrac32}\,\Delta\gamma\,\tfrac{D}{\|D\|}\Big),
$$

and the state advances by $\varepsilon^p_n=\varepsilon^p_{n-1}+\sqrt{3/2}\,\Delta\gamma\,D/\|D\|$ and
$p_n=p_{n-1}+\Delta\gamma$, so $p$ is the equivalent plastic strain. In the script `ep.i(-1)` and `al.i(-1)` read
the previous step, and `ep.evolves(...)`, `al.evolves(...)` are the updates; the Newton tangent is the consistent
elastoplastic tangent, from automatic differentiation of the formula.

```python
e = eps(u)
D, Dz = e - ep.i(-1) - tr(e) / 3 * I2, tr(ep.i(-1)) - tr(e) / 3  # deviatoric elastic predictor, in plane and out of plane
dd = jno.np.sqrt(ddot(D, D) + Dz**2 + 1e-30)  # its norm (the 1e-30 keeps it differentiable at zero)
dg = jno.np.maximum(rt * 2 * mu * dd - (sy + H * al.i(-1)), 0.0) / (3 * mu + H)  # plastic multiplier of the return map
n = D / dd  # flow direction
s2, szz = 2 * mu * (D - rt * dg * n), 2 * mu * (Dz - rt * dg * Dz / dd)  # deviatoric stress, in plane and out of plane
sigma = K * tr(e) * I2 + s2  # returned Cauchy stress
```

The geometry is a quarter plate with the hole **cut** out of it, graded towards the hole edge. The load path is
the pseudo-time coordinate `tau` of the domain: the stress on the right edge rises linearly to its peak at
$\tau=0.7$ and falls back to zero.

```python
size = lambda x, y, z: np.minimum(h_max, h_min + 0.05 * np.maximum(np.hypot(x, y) - a, 0))  # fine at the hole edge
d = (jno.shape.rect(0, 0, L, L) - hole).sized(size).domain(tau=(0.0, 1.0, NSTEP + 1))  # quarter plate; tau: the load path
```

The equations and the march are one term list, and `fem.solve()` returns every load step:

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

The plastic state lives at the quadrature points and is not part of the solution vector. To draw it and to check it
the term list carries a third, nodal field `post`, a projection that is solved at every step: the term
$\int (\text{post}-(\sigma_{vm},\sigma_{xx},p))\cdot q=0$ gives the von Mises stress, $\sigma_{xx}$ and $p$ at the
mesh nodes (an $L^2$ projection, so near a sharp gradient it can overshoot by a few percent).

## Checks against references

The mesh has 2304 nodes and 24970 degrees of freedom (quadratic displacement); the script prints:

```
24970 dofs, 2304 nodes, 100 steps
elastic scaling spread 8.8e-06
Kirsch: Kt = 3.084 (3 for an infinite plate), ligament profile within 2.7%
first yield at p = 0.0730 (elastic scaling; 0.365 sigma_y), first plastic step p = 0.0760; the hole edge's von Mises stress is 2.738 per unit load
peak load 0.19: plastic strain 4.26e-03 (4.3 yield strains), plastic nodes 757
yield-surface excess 6.6e-03, smallest plastic-strain increment -1.7e-05, residual sigma_xx at the hole edge -0.2645
after unloading: plastic strain 4.53e-03 (peak load 4.26e-03), plastic nodes 757, smallest increment while unloading -1.5e-05
```

* **Stress concentration.** In the first (elastic) step the stress at the hole edge, at $90^\circ$ to the load, is
  3.084 times the applied stress. Kirsch's solution for a hole in an infinite plate gives exactly 3, and along the
  ligament $\sigma_{xx}(0,y)=\tfrac{p}{2}(2+a^2/y^2+3a^4/y^4)$; the run is within 2.7 % of that profile for
  $a<y<3a$. The 3 % excess at the edge is the finite plate (the side is 20 hole radii): the plate carries the same
  force through a ligament narrower than the infinite plate's, and the nodal projection adds a little. The assert
  allows 5 % at the edge (0.15 in the factor) and 8 % on the profile.
* **First yield.** The elastic response is proportional to the load, so the hole edge reaches yield when the load is
  $\sigma_y$ divided by its von Mises stress per unit load; in plane strain that stress is
  $3\sqrt{1-\nu+\nu^2}=2.67$ times the load for Kirsch, and the run has 2.74 (the same factor, plus the finite plate).
  The assert checks the proportionality of the stress to the load before first yield to $10^{-4}$, and that the
  first plastic step is within $-3\,\%$/$+8\,\%$ of that load (0.0730); the first plastic step is at 0.0760, 4 %
  above, at the hole edge on the symmetry axis, as the elastic solution says. The load step is 0.0027.
* **Plastic consistency.** The nodal von Mises stress exceeds the hardened yield stress $\sigma_y+Hp$ by at most
  $6.6\cdot10^{-3}$ (3 % of $\sigma_y$), the projection's overshoot; the plastic strain does not decrease in
  loading (the worst increment is $-1.7\cdot10^{-5}$, a projection ripple, 0.4 % of the peak). The assert allows 5 %
  of $\sigma_y$ and 1 % of the peak strain.
* **Unloading.** The plastic strain stays: after the peak it never falls by more than $1.5\cdot10^{-5}$ (the same
  projection ripple, allowed up to 2 % of the peak), and at zero load a permanent displacement and a **compressive
  residual stress** $\sigma_{xx}=-0.2645$ remain at the hole edge, $-1.3\,\sigma_y$, the plastic stretch of the edge
  pushed back by the elastic ligament. The residual stress is so large that the edge yields again in compression
  while the load comes off: its plastic strain grows from $4.26\cdot10^{-3}$ at the peak to $4.53\cdot10^{-3}$
  (6 %) in the last steps, over the same 757 nodes. The assert checks that the edge is in compression and that the
  plastic strain at the end is not below its peak value.

Perfect plasticity ($H=0$) and the net-section limit load are not checked here: the load is controlled, so the path
cannot approach the limit load stably, and in plane strain the limit load of the ligament is not simply
$\sigma_y$ times its width (it needs the plane-strain yield stress, $2\sigma_y/\sqrt3$, and is only a bound).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/plate_hole_plasticity.py:code"
    ```
