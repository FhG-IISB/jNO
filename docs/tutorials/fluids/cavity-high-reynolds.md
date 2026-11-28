# How far the stabilised pair goes: the cavity to Re = 5000

<span class="tutorial-tag">FEM</span> [:material-download: `cavity_high_reynolds.py`](cavity_high_reynolds.py){ .tutorial-download download="cavity_high_reynolds.py" }

The [stabilised-flow tutorial](navier-stokes-stabilised-2d.md) verifies equal-order P1/P1 against a
closed form at **Re = 20**. Stabilisation exists for convection-dominated flow, so that is a
correctness check, not an envelope. This run measures the envelope, and checks the answer against the
inf-sup-**stable** pair rather than against itself.

![The cavity across the whole Reynolds ladder, 100 to 5000: the primary vortex centre migrates toward the
geometric centre while the corner eddies grow; the speed is in colour, from dark (still) to light (the
moving lid), with white streamlines.](cavity_high_reynolds.gif)

The colour is the speed of the computed P1 velocity (the scale saturates at 0.8, so only the thin layer under
the lid is clipped); the white lines are streamlines traced through it, from the same start points in every
frame. Each frame is one rung of the continuation ladder: 87 steady solutions from Re = 100 to Re = 5000, of which the animation shows every other one.

## Two things carry the run

**A regularised lid.** The classical cavity drives the lid at constant speed, putting a discontinuity
— and a pressure singularity — in each top corner. Newton from rest does not survive it: measured, it
fails at **Re = 100** already. `16x²(1−x)²` is the standard fix.

**Continuation in Re.** Even regularised, a cold solve at Re = 1000 drives the iterate somewhere its
own tangent is exactly singular. `nu` is left as a `jno.np.parameter`, so the sweep is a solver slot,
not a hand-written loop:

```python
nu = jno.np.parameter((1,), name="nu")          # in the form
...
newton, lu = jno.solve.newton(direct=True, rtol=1e-9, atol=1e-9), jno.solve.lu(backend="host")
continuation = jno.solve.continuation(nu=[1 / re for re in ladder], keep=keep)  # raises on a rung that fails
fem.solve(nonlinear=newton, linear=lu, continuation=continuation)
```

One `fem.solve`, not one per rung — the form compiles once and `nu` arrives as a runtime argument.
And `continuation` **raises** on the first rung that fails, so arriving at the top *is* the
convergence statement: there is no quietly-unconverged rung.

## Measured

64×64 structured mesh, 12,675 DOFs, 87 rungs in 130 s on the CPU. The primary vortex strengthens
monotonically with Re — the classic cavity signature, and its centre migrates toward the middle as the
corner eddies grow:

| Re | min `u_x` on x = 0.5 | `u_y` range on y = 0.5 |
|---|---|---|
| 100 | −0.1635 | −0.1954 … +0.1394 |
| 400 | −0.2341 | −0.3278 … +0.2113 |
| 1000 | −0.2763 | −0.3759 … +0.2609 |
| 2000 | −0.2971 | −0.3938 … +0.2875 |
| 5000 | −0.3213 | −0.4071 … +0.3186 |

![The speed at the top of the ladder, Re = 5000, with streamlines: the primary vortex with a small eddy in
each bottom corner.](cavity_high_reynolds.png)

## Is the equal-order answer right?

P1/P1 violates the inf-sup condition and works only because PSPG compensates, so the check is
Taylor–Hood P2/P1 — the stable pair — on the same mesh, at Re = 1000:

| | max deviation | as % of profile range |
|---|---|---|
| `u_x` along x = 0.5 | 0.0045 | **0.3 %** |
| `u_y` along y = 0.5 | 0.0046 | **0.4 %** |

for **3.0× fewer DOFs** (12,675 vs 37,507). In 3-D that ratio grows — a P2 tet carries 10 nodes to
P1's 4. (On the 48×48 mesh this tutorial used to run the deviations were 0.7 % for 2.9× fewer DOFs.)

!!! warning "This is not a Ghia comparison"
    Ghia, Ghia & Shin (*J. Comput. Phys.* **48** (1982) 387) tabulate the cavity with a **constant**
    lid. The regularisation changes the driving profile, so these numbers are not comparable to that
    table, and they are not presented as validation against it. This is an *internal*
    cross-validation: the new pair against the established one, same mesh, same problem.

## Scope

- Re = 5000 is where this run stopped, not a proven ceiling — nothing was tried above it.
- Steady solutions only, and what that means depends on the dimension. In **2-D** the steady branch
  is reported stable up to Re ≈ 8000 (the first Hopf bifurcation), so these *are* legitimate steady
  solutions of the 2-D equations. A real, **three-dimensional** cavity is a different story — it
  develops spanwise (Taylor–Görtler) instabilities from Re ~ 10³ — so the Re = 5000 panel should not
  be read as a picture of a physical flow.
- The mesh is fixed at 64×64 and no mesh-convergence study was run, so the *values* are resolution-
  dependent even where the two discretisations agree with each other: on 48×48 the Re = 5000 row read
  −0.3312 and −0.4176 … +0.3277.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/cavity_high_reynolds.py:code"
    ```
