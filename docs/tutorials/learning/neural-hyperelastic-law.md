# A neural hyperelastic law inside a finite-strain solve

<span class="tutorial-tag">FEM</span> [:material-download: `neural_hyperelastic_law.py`](neural_hyperelastic_law.py){ .tutorial-download download="neural_hyperelastic_law.py" }

A rubber plate with a hole is pulled until the material at the hole is stretched to more than twice its length. The rubber's law is not given to the solver: a small **input-convex network** is the strain energy $W$ inside the finite-element form, and it is trained on the displacement field of **one stretched plate**. The trained law is then used in two new solves, the plate on a finer mesh and a block that is pulled and sheared, and each is compared with the same solve using the true law.

![Three plates with a hole seen as the load ramps up, the quarter model mirrored into a whole plate and drawn deformed, coloured by the larger principal stretch in the green-blue sequential map PuBuGn. Left: the true law; middle: the learned law; right: the difference of the two displacement fields in purple. The hole opens into a tall ellipse and the stretch concentrates at its sides, up to about 2.5; the two plates look the same and the difference stays below 0.06 on a plate that has grown by 60 percent.](neural_hyperelastic_law.gif)

Plane strain, a quarter of the plate by symmetry, the load a uniform pull on the top edge that ramps from 0 to 1.2. The colour is the larger principal stretch of each triangle, computed from the displacement and averaged to the vertices; the right panel is the length of the difference of the two displacement vectors.

## The route: why the network sits in the weak form

Two ways to learn a law were considered. Fitting the network to $(F, P)$ pairs needs the stress $P=\partial W/\partial F$ in an ordinary `jno.core` loss; `jno.np.diff` is only evaluated inside `jno.fem` (git-bug `53e0cc5`), so that route cannot be written in jNO yet. The other is the unsupervised setting of NN-EUCLID (see [inverse problems](../../methods/fem/inverse.md)): put the network in the weak form, solve, and match **full-field displacements**. That is the route taken here. It needs no stress data, and a single inhomogeneous test already contains every deformation state from the compressed sides of the plate to the stretched edge of the hole. The only loads that have to be known are the applied ones, which is also what makes the overall stiffness identifiable: with displacement-controlled loading, scaling $W$ would change nothing.

The "measurements" are the displacement fields of a solve with the true law, a compressible Mooney-Rivlin material with one Yeoh term,

$$W = c_{10}(\bar I_1-3)+c_{01}(\bar I_2-3)+c_{20}(\bar I_1-3)^2+\tfrac{\kappa}{2}(J-1)^2,$$

with $c_{10}=0.3$, $c_{01}=0.2$, $c_{20}=0.05$ and $\kappa=10$, where $\bar I_1=J^{-2/3}\operatorname{tr}C$ and $\bar I_2=J^{-4/3}\operatorname{tr}\operatorname{cof}C$ are the isochoric invariants. The bulk term is treated as known (a bulk modulus is measured separately); the network learns the isochoric part.

## What is built into the network

The network $N(i_1, i_2)$ takes $i_1=\bar I_1-3$ and $i_2=\bar I_2-3$, and the energy is $W=N(i_1,i_2)-N(0,0)+\tfrac{\kappa}{2}(J-1)^2$. Every weight of the network goes through a softplus, so $N$ is **convex and non-decreasing** in both invariants:

```python
--8<-- "tutorials/learning/neural_hyperelastic_law.py:icnn"
```

What holds by construction, for any weights:

- **Objective.** $W$ depends on $F$ only through invariants of $C=F^\top F$, so $W(QF)=W(F)$ for every rotation $Q$ and $P(QF)=QP(F)$.
- **Zero energy and zero stress at the identity.** $N(0,0)$ is subtracted, and $\bar I_1$, $\bar I_2$ have their minimum $3$ at $F=I$, so their gradients vanish there whatever $N$ is.
- **Polyconvex.** $\bar I_1$ and $\bar I_2$ are convex functions of $(F,\operatorname{cof}F,\det F)$ and $N$ is convex and non-decreasing, so $N(\bar I_1-3,\bar I_2-3)$ is polyconvex, and so is the known bulk term.

What does **not** hold: nothing makes $W\to\infty$ as $J\to0$ (the known bulk term does not blow up either), and growth conditions at large stretch are not imposed. Nothing guarantees the network is right outside the deformations it saw; the checks below measure that.

## The weak form

`solid` writes the plane-strain form once for any law: $F$ from the four components of the gradient of the P2 displacement ($F_{zz}=1$), the invariants, $W$, and the stress as `jno.np.diff(W, F_ij)`. The form is the virtual work $\int P:\nabla v$, and jNO derives the tangent for Newton itself.

```python
--8<-- "tutorials/learning/neural_hyperelastic_law.py:solid"
```

## The plate, and the training

`plate(h, law, load)` builds the quarter of the plate (a square cut by a disk, symmetric on the left and bottom edges) with a traction on the top edge. The true-law solve provides the observed fields on a mesh of size 0.15. The network is trained on **two load levels, 0.6 and 1.2**, by the mean-squared misfit between the displacement of the solve with the network and the observed one; each epoch is two nonlinear solves, warm-started from the observed field, and the gradient goes through them (the network has 228 weights).

```python
--8<-- "tutorials/learning/neural_hyperelastic_law.py:plate"
```

```python
--8<-- "tutorials/learning/neural_hyperelastic_law.py:train"
```

The ramp is solved with the load as a runtime parameter and `jno.solve.continuation(keep="all", ...)`. Training through a continuation is not possible, which is why two fixed levels are used (git-bug `8c525e9`).

## Checks on the law itself

The law is evaluated in jNO on a unit cell: a homogeneous deformation gradient is a linear displacement, and `fem.eval` of $W$ and $\partial W/\partial F_{ij}$ integrates to their values over unit area. The same cell is built for the true law.

```python
--8<-- "tutorials/learning/neural_hyperelastic_law.py:checks"
```

![Stress against stretch for the true law (dashed) and the learned law (orange) in planar tension, equibiaxial tension and simple shear. The range of stretches seen in training is shaded. The two curves coincide in planar tension and in equibiaxial tension even far beyond the shaded range; in simple shear the learned stress lies above the true one from a shear of about 1.](neural_hyperelastic_law_curves.png)

| check | result |
|---|---|
| energy and stress at the identity | $W=0$, $\lvert P\rvert=1.7\times10^{-16}$ (exact) |
| rotation by 0.7 rad | $\Delta W=3.3\times10^{-16}$ and $P(QF)=QP(F)$ to $10^{-12}$ (exact) |
| 80 held-out $F$ (random rotations, principal stretches in the trained range 0.56 to 2.35) | stress error relative to the true stress: mean 1.2 %, worst 16 % |
| planar tension, equibiaxial | 0.2 % and 0.0 % of the peak stress inside the trained range; 1.5 % and 0.1 % outside (to $\lambda=3.2$) |
| simple shear | 13.8 % inside the trained range, 16.3 % beyond it |

**Where it is wrong.** The plate sees tension and compression along its axes much more than shear with a large rotation, and the shear panel shows the consequence: the stress is overestimated above a shear of about 1. The dependence on the second invariant is identified weakly from one test, and the worst held-out deformation has a 16 % stress error. The two tension curves stay on the true ones beyond the shaded range, but nothing in the construction forces that: it is a property of this true law, and with another one the same network could extrapolate badly.

## The learned law in new solves

The plate is solved again on a mesh of size 0.04 (22 994 degrees of freedom, about four times finer than the mesh of the training data: the law is a function of the strain, not of the mesh), with the true law and the learned law, over 61 load steps. Then a block that was never part of the training, clamped on the left and pulled on the right end by $(0.6\,g,-g)$, tension and shear together, with $g$ from 0 to 1:

```python
--8<-- "tutorials/learning/neural_hyperelastic_law.py:solves"
```

![The block pulled to the lower right and sheared, three panels in the same style as the plate: stretch with the true law, with the learned law, and the difference of the displacement fields, below 0.007. The stretch peaks at the clamped upper-left corner and the loaded lower-right corner.](neural_hyperelastic_law_strip.png)

```
plate, 22994 dofs: displacement difference 2.78 % of the largest displacement at full load,
and at most 3.81 % of it anywhere on the ramp; 12.0 % of the displacement at load 0.02
block pulled to (0.6, -1): displacement difference 0.47 %, end force (0.936, -0.428) vs (0.957, -0.434): 2.1 %
```

At full load the learned law's plate differs from the true one by 2.8 % of the largest displacement (the asserted tolerance is 8 % of it everywhere on the ramp). The largest relative difference is at the **start of the ramp**: at load 0.02 the displacement is 12 % off, which is the learned small-strain stiffness, the same weakly identified shear and coupling behaviour as above, since a small load tells nothing about large strain. The block, where the strains are large but of another kind, is within 0.5 % in displacement and 2.1 % in the end force (tolerances: 10 % and 15 %).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/neural_hyperelastic_law.py:code"
    ```
