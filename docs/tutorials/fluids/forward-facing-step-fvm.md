# Mach 3 flow over a forward-facing step

<span class="tutorial-tag">FVM</span> [:material-download: `forward_facing_step_fvm.py`](forward_facing_step_fvm.py){ .tutorial-download download="forward_facing_step_fvm.py" }

A wind tunnel 3 long and 1 high with a step 0.2 high starting 0.6 from the inlet. The gas starts everywhere in the Mach 3 stream (impulsive start), and the 2-D Euler equations, written as the flux of a four-component unknown $(\rho, \rho u, \rho v, E)$, form the bow shock, a Mach stem at the triple point and the shocks reflected between the ceiling and the step.

![Numerical schlieren of the density in the Mach 3 tunnel from t = 0 to t = 4: a curved bow shock builds up in front of the step, meets the ceiling shock at a triple point, and a reflected shock bounces between the step top and the ceiling.](forward_facing_step_fvm.gif)

The picture is derived from the computed cell densities: they are interpolated onto a fine regular grid and the animation shows $1 - \exp(-|\nabla\rho|/g_0)$ (dark where the density changes fast), with one $g_0$ for every frame. The solve has $37\,372$ triangular cells of size $0.0125$ and $121$ saved states up to $t = 4$ with a fixed step of $0.1$ cell.

## Checks

Before the step, the same `euler` problem is run on three cases with exact answers.

- **Conservation:** in a closed tube with a smooth jump, the ends untouched, mass and energy are constant and the momentum grows by $(p_\text{left}-p_\text{right})$ times the section times $t$, all to $10^{-15}$.
- **A normal shock:** the stream reflected by a wall sends a shock of speed $0.859$ back; behind it the gas rests with $p/p_\infty = 17.205$ against $17.208$ from the Rankine-Hugoniot relations, and $\rho/\rho_\infty = 4.492$ against $4.492$.
- **An oblique shock:** a $15^\circ$ ramp makes a shock at $32.21^\circ$ against $32.24^\circ$ from the $\theta$-$\beta$-$M$ relation; the plateau has $p/p_\infty = 2.822$ against $2.822$ and $\rho/\rho_\infty = 2.008$ against $2.032$.

## Result

The density stays in $[0.127, 8.412]$ and the pressure, computed from the conserved state, in $[-0.515, 17.729]$. The scheme has no positivity fix: the pressure is not positive in 2 of $4.5\times10^6$ cell states (at the floor, $x = 0.383$, $t = 0.43$), a start-up artefact that the picture does not show. The step corner is a singular point of the flow, so the lowest densities and the strongest gradients sit there, and the entropy layer along the step top is the usual numerical trace of the corner: the cells are not modified to hide it.

## The script

```python
--8<-- "tutorials/fluids/forward_facing_step_fvm.py:code"
```

## What to notice

- The whole system is one `jno.fvm` problem with a stacked flux; `euler` is reused for the three checks and the step.
- The Rusanov flux with Venkatakrishnan's limiter is used: the HLL flux turned non-finite on this mesh, and the step is fixed (no `cfl=`) because the CFL-driven march recompiles for every new substep count.
- Slip walls are the term $(\rho u, \rho v)\cdot n = 0$ on each wall edge; the free state on the inlet is a Dirichlet term, and the outlet has no term.

See [Finite Volume Method](../../methods/fvm.md) for how each term is read.
