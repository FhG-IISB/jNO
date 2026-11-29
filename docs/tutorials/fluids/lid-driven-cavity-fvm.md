# Lid-driven cavity with finite volumes

<span class="tutorial-tag">FVM</span> [:material-download: `lid_driven_cavity_fvm.py`](lid_driven_cavity_fvm.py){ .tutorial-download download="lid_driven_cavity_fvm.py" }

A square box of fluid whose lid slides sideways: the classic first test of an incompressible flow solver. The lid
drags the fluid into one large vortex, with small counter-rotating eddies in the bottom corners.

![The Re = 100 cavity on 64 x 64 cells, one flat colour per cell showing the speed in cividis from dark blue at rest to yellow along the moving lid at the top, with white streamlines of one large clockwise vortex and small counter-rotating vortices in the bottom corners.](lid_driven_cavity_fvm.png)

One flat colour per cell, the speed; the streamlines go through the cell-centre velocity.

## The problem

Steady incompressible Navier–Stokes at $\mathrm{Re}=100$, the lid at $u=1$, no slip on the other walls:

$$(\mathbf u\!\cdot\!\nabla)\mathbf u - \nu\Delta\mathbf u + \nabla p = 0,\qquad \nabla\!\cdot\mathbf u = 0 .$$

## The jNO code

Momentum and continuity are written as for `jno.fdm`. `jno.fvm` finds the constraint by structure: the continuity
equation has no term in its own unknown $p$, so it gets the Rhie–Chow mass flux and $p$ is its multiplier.

```python
U, P = d.unknown.vector(2), d.unknown()
Ui, pi = U.bind(x=x, y=y), P.bind(x=x, y=y)
u, v = Ui[0], Ui[1]
s = jno.fv()
momentum = (u * Ui).d(x, scheme=s) + (v * Ui).d(y, scheme=s) - NU * (Ui.xx + Ui.yy) + jno.np.stack([pi.x, pi.y], axis=-1)
prob = jno.fvm([momentum, u.x + v.y, U(*lid) - (1.0, 0.0), *[U(*w) - 0.0 for w in walls], P(*pin) - 0.0])
sol = np.asarray(prob.solve())
```

## Result

Against the centre-line table of Ghia, Ghia & Shin (1982):

| cells | max. deviation | minimum of $u$ (Ghia: $-0.2109$) |
|---|---|---|
| $32\times32$ | $3.2\times10^{-3}$ | $-0.2103$ |
| $64\times64$ | $4.6\times10^{-3}$ | $-0.2136$ |

The table is itself a numerical solution on a $129\times129$ grid.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/lid_driven_cavity_fvm.py:code"
    ```
