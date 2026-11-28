# Phase-field fracture of a notched specimen (SENT)

<span class="tutorial-tag">FEM</span> [:material-download: `phase_field_fracture_sent.py`](phase_field_fracture_sent.py){ .tutorial-download download="phase_field_fracture_sent.py" }

A single-edge-notched specimen pulled in tension, with the crack regularized into a damage field
$d\in[0,1]$. What makes this worth its own tutorial is not the physics (that is the standard
second-order AT2 model) but that **none of it is driven from outside `jno.fem`**. The coupled system,
the irreversible history, the bound on the damage, the alternating solver and the non-uniform load path
are all either a term in the list or a slot on `fem.solve`.

| what | how |
|---|---|
| the stress **is** the energy derivative | `sigma = jno.np.diff(psi, eps(u))` |
| irreversible history $H=\max_\tau \psi^+$ | `Hs.evolves(maximum(Hs.i(-1), psi_p))` on a *coupled* system |
| damage is a fraction | `dm.bounds(0.0, 1.0)`, an inequality in the term list |
| the energy is non-convex in $(u,d)$ jointly | `nonlinear=jno.solve.staggered([u, dm])` |
| the load path is not uniform | `tau=jno.solve.adaptive(limit=[(dm, 0.5)])` |
| the reaction force | `fem.eval(momentum, u_k)[grip]` |

![The damage field of a notched square specimen pulled at its top edge, in bone from white (intact) to black (broken), on the deformed shape (displacement times 20, undeformed outline in grey). The slit opens, damage grows from its tip, and at the end of the load path a band runs across the specimen to the right edge and the specimen is cut through.](phase_field_fracture_sent.gif)

Each frame is one load step of an explicit, uniform load path (61 points: grip displacement 0 to 0.014, the
whole path, so the crack is seen to cross the specimen and the band to fill), drawn on the mesh itself, with the displacement multiplied by 20 so that the
opening of the slit is visible; the thin grey line is the undeformed specimen. Nothing is interpolated between
frames. The still is the last frame: from the 43rd step on, the specimen is cut through and the damage in the band
settles at $d=0.95$.

## The model

The elastic energy is split volumetric/deviatoric so only the **tensile** part drives damage and a
closed crack still carries compression (Amor, Marigo & Maurini, *JMPS* **57** (2009) 1209–1229):

$$
\psi^+ = \tfrac12 K \langle \operatorname{tr}\varepsilon\rangle_+^2 + \mu\, \varepsilon_{\text{dev}}\!:\!\varepsilon_{\text{dev}},
\qquad
\sigma = \frac{\partial}{\partial\varepsilon}\Big[ g(d)\,\psi^+ + \psi^- \Big].
$$

That last line is written literally: `jno.np.diff` differentiates the energy, so there is no
hand-derived stress anywhere. Irreversibility comes from the history field $H=\max_\tau\psi^+$, so a
crack cannot heal (Miehe, Welschinger & Hofacker, *IJNME* **83** (2010) 1273–1311), and the damage
equation is the standard AT2 form $(G_c/\ell)\,d - G_c\ell\,\Delta d = 2(1-d)H$.

```python
e = eps(u)  # bound once: the stress differentiates with respect to this object
dev = e - tr(e) / 2 * jno.np.identity(2)
psi_p = 0.5 * K * pos(tr(e)) ** 2 + mu * ddot(dev, dev)  # tensile: drives damage
psi_m = 0.5 * K * neg(tr(e)) ** 2  # compressive: never degraded
g = (1 - dm) ** 2 + eta  # AT2 degradation
sigma = jno.np.diff(g * psi_p + psi_m, e)  # the stress is the energy derivative
```

The notch is **cut**, not painted on: a real slit removed from the geometry with `jno.shape`, so the
stress concentration at its tip is the mesh's own and the damage field needs no seeding. The mesh
is graded (`.sized`) to $h=0.01$ along the crack plane $y=0.5$, $h/\ell=0.17$, and to $0.03$ far from it.

```python
plate = jno.shape.rect(0, 0, 1, 1)
slit = jno.shape.rect(-0.01, 0.5 - w_slit, 0.5, 0.5 + w_slit)  # the notch is cut, not painted on
size = lambda x, y, z: np.minimum(h_max, h_min + 0.1 * np.abs(y - 0.5))  # fine along the crack plane
d = (plate - slit).sized(size).domain(tau=(0.0, 1.0, NOUT))  # tau: the load path
```

Loading is **displacement-controlled**: `u(*ct) - jno.np.vector(0.0, DELTA * ct[-1])`, the grip displacement
ramped in $\tau$. That is not a stylistic choice: under load control a brittle specimen snaps at the peak and
there is no branch left to follow, so a softening response can only be traced by prescribing the grip.

## What it shows, and what it refuses to

Damage initiates at the notch tip and grows smoothly while the load rises. That part is **stable**, and
the adaptive controller resolves it: starting from a small step it grows the step by a factor 1.5 as long as
the damage changes by less than the limit, so the schedule comes back as
`[0, 0.017, 0.042, 0.079, 0.135, 0.22, 0.346, 0.536, 0.821, 1.0]`. The reaction rises to a peak and then
softens, read straight off `fem.eval`.

Propagation across the ligament is **not** stable for this geometry. Ask the controller for a finer
resolution of the same path and it cannot deliver one:

```
tighter limit (0.25): refused, and named the unstable branch rather than returning a path
```

That is the correct answer, not a solver failure: it diagnoses the run-through instead of grinding to the
step floor and returning a plausible-looking path that never happened. On the uniform path of the animation
the $d=0.5$ contour stays at the notch tip for the first 25 of 61 steps (the damage there climbs to 0.5 and
beyond), then advances about 0.03 per step and has crossed the ligament by the 43rd. A coarser uniform path of
21 steps takes the same crack across in one increment (the contour jumps from $x=0.61$ to the free edge).
Following the branch with a controlled advance needs arc-length continuation, and `jno.solve.arclength` is
documented to refuse the `staggered` driver this model uses.

## Notes on the numbers

* The bound is **solved, not clipped**: damage stays in $[0,1]$ through the KKT conditions of the
  variational inequality, and is monotone because the history field is a running max.
* `fem.block_index(dm)` resolves the damage block: field order is *first appearance in the term walk*,
  and the degradation factor puts `dm` ahead of `u`. Never hardcode the index.
* The degradation floor $\eta$ is still needed even with the bound: at $d=1$ exactly, $(1-d)^2$ makes
  the displacement block singular. The bound keeps $d$ in range; it does not make the operator
  well-posed.
* AT2 has **no elastic threshold**, so $d>0$ everywhere from the first increment. Statements about
  localization have to be about *substantial* damage, not about where the field is nonzero.
* The two stragglers outside the crack band are the **grip corners**, where a fully clamped edge meets
  a free lateral edge and the elastic field is singular, a property of the boundary conditions rather
  than of the model.

For the **fourth-order** regularization on a biharmonic (Morley/Argyris) element, see
[Brittle Fracture — 4th-order phase-field](phase-field-fracture-2d.md); that model needs a $C^1$-ish
space, which the load-path march does not yet carry.

## Result

```
SENT: 3287 nodes, 9861 dofs, h_min/ell = 0.17, 10 adaptive load steps
  damage in [0.0e+00, 0.930], crack tip x = 1.00, peak reaction 0.8936, final 0.5430
```

The mesh has 3287 nodes and 9861 degrees of freedom; the adaptive march takes about 50 seconds, the refused
solve about three minutes, and the replay of the explicit 61-point path for the animation another twenty or so (a whole run
is about 27 minutes on the CPU). The damage stays in $[0,1]$ exactly, grows monotonically, peaks at the notch
tip, and the reaction softens after its peak (0.8936 to 0.5430 at the end of the path).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/phase_field_fracture_sent.py:code"
    ```
