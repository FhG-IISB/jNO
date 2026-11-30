# The lid-driven cavity up to Re = 5000

<span class="tutorial-tag">FEM</span> [:material-download: `cavity_high_reynolds.py`](cavity_high_reynolds.py){ .tutorial-download download="cavity_high_reynolds.py" }

The lid-driven cavity again, now pushed from $\mathrm{Re}=100$ to $5000$. As the Reynolds number grows, the main
vortex strengthens and moves towards the centre of the box, and the eddies in the bottom corners grow. Stabilised
P1/P1 elements carry the whole range, and the inf-sup stable pair checks them.

![The cavity across the whole Reynolds ladder, 100 to 5000: the primary vortex centre migrates toward the
geometric centre while the corner eddies grow; the speed is in colour, from dark (still) to light (the
moving lid), with white streamlines.](cavity_high_reynolds.gif)

Each frame is one step of the continuation: the speed of the computed velocity, with streamlines from the same
start points in every frame.

![The speed at the top of the ladder, Re = 5000, with streamlines: the primary vortex with a small eddy in
each bottom corner.](cavity_high_reynolds.png)

## The problem

Steady incompressible Navier–Stokes in the unit square, no slip on the walls and a regularised lid:

$$(\mathbf u\!\cdot\!\nabla)\mathbf u - \nu\Delta\mathbf u + \nabla p = 0,\qquad \nabla\!\cdot\mathbf u = 0,\qquad u_x^\text{lid}=16\,x^2(1-x)^2 .$$

The lid profile removes the pressure singularities a constant lid puts in the top corners.

## The jNO code

$\nu$ is a `jno.np.parameter` in the form, so the climb in Reynolds number is a solver slot rather than a loop:
one `fem.solve`, compiled once, with $\nu$ arriving as a runtime value on each of the 87 steps.

```python
nu = jno.np.parameter((1,), name="nu")          # in the form
...
newton, lu = jno.solve.newton(direct=True, rtol=1e-9, atol=1e-9), jno.solve.lu(backend="host")
continuation = jno.solve.continuation(nu=[1 / re for re in ladder], keep=keep)  # raises on a rung that fails
fem.solve(nonlinear=newton, linear=lu, continuation=continuation)
```

`continuation` raises on the first step that does not converge, so arriving at $\mathrm{Re}=5000$ means every step
converged.

## Result

On a $64\times64$ mesh (12,675 unknowns) the main vortex strengthens monotonically:

| Re | min $u_x$ on $x=0.5$ | $u_y$ range on $y=0.5$ |
|---|---|---|
| 100 | −0.1635 | −0.1954 … +0.1394 |
| 400 | −0.2341 | −0.3278 … +0.2113 |
| 1000 | −0.2763 | −0.3759 … +0.2609 |
| 2000 | −0.2971 | −0.3938 … +0.2875 |
| 5000 | −0.3213 | −0.4071 … +0.3186 |

At $\mathrm{Re}=1000$ Taylor–Hood P2/P1 on the same mesh (37,507 unknowns) agrees to 0.3 % ($u_x$) and 0.4 %
($u_y$) of the profile range.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/cavity_high_reynolds.py:code"
    ```
