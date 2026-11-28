# Lid-driven cavity with finite volumes

<span class="tutorial-tag">FVM</span> [:material-download: `lid_driven_cavity_fvm.py`](lid_driven_cavity_fvm.py){ .tutorial-download download="lid_driven_cavity_fvm.py" }

Incompressible Navier-Stokes at Re = 100 with the classical constant lid, compared with Ghia, Ghia & Shin (1982).

![The Re = 100 cavity on 64 x 64 cells, one flat colour per cell showing the speed in cividis from dark blue at rest to yellow along the moving lid at the top, with white streamlines of one large clockwise vortex and small counter-rotating vortices in the bottom corners.](lid_driven_cavity_fvm.png)

The figure draws the cell values as they are, one flat colour per cell. The streamlines go through the cell-centre velocity interpolated bilinearly between cell centres, and held constant in the half-cell next to the walls (derived, not solved for).

## Result

On $64 \times 64$ cells the centre-line velocity is within $4.6\times10^{-3}$ of Ghia et al., with a minimum of $-0.2136$ against their $-0.2109$. The $32 \times 32$ run agrees more closely with the table ($3.2\times10^{-3}$, minimum $-0.2103$): refining moves the answer away from a table that is itself a numerical solution, on a $129 \times 129$ grid.

## The script

```python
--8<-- "tutorials/fluids/lid_driven_cavity_fvm.py:code"
```

## What to notice

- `jno.fvm` finds the constraint by structure. The continuity equation has no term in its own unknown $p$, so it gets the Rhie-Chow mass flux and $p$ is its multiplier.
- The pressure gradient `jnn.stack([pi.x, pi.y], axis=-1)` is read in Green-Gauss form, which is conservative.
- `nonlinear=jno.solve.simple()` and `precond=jno.precond.saddle(schur="simple")` solve the same system. The default is Newton on the assembled tangent.

See [Finite Volume Method](../../methods/fvm.md) for how each term is read.
