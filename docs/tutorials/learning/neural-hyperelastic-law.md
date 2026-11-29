# A neural hyperelastic law inside a finite-strain solve

<span class="tutorial-tag">FEM</span> [:material-download: `neural_hyperelastic_law.py`](neural_hyperelastic_law.py){ .tutorial-download download="neural_hyperelastic_law.py" }

A rubber plate with a hole is pulled until the material at the hole is stretched to more than twice its length. The
rubber's law is not given to the solver: a small input-convex network is the strain energy inside the
finite-element form, trained on the displacement field of one stretched plate. The trained law then runs in new
solves and is compared with the true one.

![Three plates with a hole seen as the load ramps up, the quarter model mirrored into a whole plate and drawn deformed, coloured by the larger principal stretch in the green-blue sequential map PuBuGn. Left: the true law; middle: the learned law; right: the difference of the two displacement fields in purple. The hole opens into a tall ellipse and the stretch concentrates at its sides, up to about 2.5; the two plates look the same and the difference stays below 0.06 on a plate that has grown by 60 percent.](neural_hyperelastic_law.gif)

The plate under a ramped pull, coloured by the larger principal stretch: the true law (left), the learned law
(middle), and the difference of the two displacement fields (right).

## The problem

Plane-strain finite elasticity, $\nabla\cdot P=0$ with $P=\partial W/\partial F$. The "measurements" come from a
compressible Mooney–Rivlin law with one Yeoh term,

$$W = c_{10}(\bar I_1-3)+c_{01}(\bar I_2-3)+c_{20}(\bar I_1-3)^2+\tfrac{\kappa}{2}(J-1)^2,$$

with the isochoric invariants $\bar I_1=J^{-2/3}\operatorname{tr}C$ and $\bar I_2=J^{-4/3}\operatorname{tr}\operatorname{cof}C$. The
learned law keeps the known bulk term and replaces the rest by a network:

$$W_\theta = N_\theta(\bar I_1-3,\ \bar I_2-3) - N_\theta(0,0) + \tfrac{\kappa}{2}(J-1)^2 .$$

$N_\theta$ is convex and non-decreasing in both inputs, so $W_\theta$ is objective, polyconvex, and has zero energy and
stress at $F=I$ for any weights. It is trained on full-field displacements, as in NN-EUCLID
(see [inverse problems](../../methods/fem/inverse.md)):

$$\min_\theta\ \sum_{\text{loads}}\lVert u(\theta) - u^\text{obs}\rVert^2 .$$

## The jNO code

**The network.** Every weight goes through a softplus, which makes $N$ convex and non-decreasing:

```python
--8<-- "tutorials/learning/neural_hyperelastic_law.py:icnn"
```

**The weak form**, written once for any law: $F$ from the gradient of the P2 displacement, the invariants, $W$, and the
stress as `jno.np.diff(W, F_ij)`. jNO derives the Newton tangent itself:

```python
--8<-- "tutorials/learning/neural_hyperelastic_law.py:solid"
```

**The training** is the misfit of two load levels; each epoch is two nonlinear solves, and the gradient goes through
them to the 228 weights:

```python
--8<-- "tutorials/learning/neural_hyperelastic_law.py:train"
```

## Result

![Stress against stretch for the true law (dashed) and the learned law (orange) in planar tension, equibiaxial tension and simple shear. The range of stretches seen in training is shaded. The two curves coincide in planar tension and in equibiaxial tension even far beyond the shaded range; in simple shear the learned stress lies above the true one from a shear of about 1.](neural_hyperelastic_law_curves.png)

**The law itself**, on homogeneous deformations:

| check | result |
|---|---|
| energy and stress at the identity | $W=0$, $\lvert P\rvert=1.7\times10^{-16}$ |
| rotation by 0.7 rad | $P(QF)=QP(F)$ to $10^{-12}$ |
| 80 held-out $F$ in the trained stretch range | stress error: mean 1.2 %, worst 16 % |
| planar tension / equibiaxial, inside the trained range | 0.2 % / 0.0 % of the peak stress |
| simple shear, inside the trained range | 13.8 % |

The plate sees mostly tension and compression along its axes, so shear with large rotation is identified weakly.

**New solves.** The plate on a mesh four times finer (22 994 unknowns), and a block pulled and sheared that was
never part of the training:

![The block pulled to the lower right and sheared, three panels in the same style as the plate: stretch with the true law, with the learned law, and the difference of the displacement fields, below 0.007. The stretch peaks at the clamped upper-left corner and the loaded lower-right corner.](neural_hyperelastic_law_strip.png)

| solve | learned against true law |
|---|---|
| plate at full load | 2.8 % of the largest displacement |
| block, displacement / end force | 0.47 % / 2.1 % |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/neural_hyperelastic_law.py:code"
    ```
