# The hydrogen atom: orbitals from a 3-D eigenproblem

<span class="tutorial-tag">FEM</span> [:material-download: `hydrogen_orbitals_3d.py`](hydrogen_orbitals_3d.py){ .tutorial-download download="hydrogen_orbitals_3d.py" }

The electron of a hydrogen atom, in atomic units (lengths in Bohr radii $a_0$, energies in hartree), satisfies the
time-independent Schrodinger equation

$$
-\tfrac12\,\Delta\psi-\frac{\psi}{r}=E\,\psi ,\qquad r=\sqrt{x^2+y^2+z^2},
$$

a three-dimensional eigenproblem with the Coulomb potential $-1/r$ of the nucleus. It is one of the few quantum
problems with an exact solution: the energies are $E=-1/(2n^2)$ for $n=1,2,3,\dots$, each level is $n^2$-fold
degenerate (the $s$, $p$, $d$ orbitals of the shell), and the ground state is $\psi_{1s}=e^{-r}/\sqrt\pi$. Here the
problem is solved on a ball of radius $R=30\,a_0$ with $\psi=0$ on its sphere, and the computed orbitals are
compared with those formulas.

![Animation of the 3d orbital with the z^2 shape, seen from a camera that circles it once. The orbital is cut open along a vertical plane through the nucleus. A blue ring-shaped lobe (negative sign of the wave function) lies around the middle, an orange lobe (positive) sits above it and another below it, each a rounded blob; the flat cut faces show the sections of the lobes.](hydrogen_orbitals_3d.gif)

The surfaces are the computed $\psi=+c$ (orange) and $\psi=-c$ (blue), with $c$ the level inside which the orbital holds
90 % of its probability; the orbital is cut open along the plane $y=0$ so that the sections show the inner structure.
The computed field is a piecewise quadratic (P2) function; for the picture its nodal values are interpolated linearly
onto a regular grid ($91\times46\times91$ points over the half $y\ge0$) and the surface is the level set of the grid
field, so the flat cut is a grid plane. The level $c$ is found on the P2 field cut into eight linear tetrahedra per
element. Blender lights the scene.

## The solve

`jno.shape.sphere(...).sized(h)` meshes the ball with a size field $h(r)=\min(h_0+g\,r,\;h_{\max})$: small at the
nucleus, where the wave function has a cusp, and coarse far away, where it varies slowly. Quadratic elements
(`d.unknown(order=2)`) carry the field. The Coulomb term is a plain reaction coefficient $-1/r$ in the bilinear form,
and the Dirichlet condition on the sphere is a term on the `"surface"` tag. `H.eigs` takes the form as the matrix and
a second form as the mass, and finds the 14 lowest states (the levels $n=1,2,3$ hold $1+4+9$) by shift-invert about
$E=-0.6$, below the ground state, so the search is centred on the part of the spectrum that is wanted:

```python
--8<-- "tutorials/waves-em/hydrogen_orbitals_3d.py:solve"
```

The returned eigenvectors are normalised in the mass inner product, $\psi^{\!\top}M\psi=1$; `jno.fem([ui * vi]).operator`
returns that mass matrix $M$ for the later steps.

## Check 1: the levels, on two meshes

The first check is the spectrum against $-1/(2n^2)$, and the same problem is solved on two meshes to see it converge:
a coarse one ($h_0=0.4$, $h=\min(0.4+0.4\,r,\,3.5)$) and a finer one ($h_0=0.15$, $h=\min(0.15+0.25\,r,\,3)$). Besides the
error of every level, the script checks that the $n^2$-fold levels stay together (each split is below a tenth of the
gap to the next level) and that the ground state follows $e^{-r}/\sqrt\pi$ at the unknowns nearest $r=0.5,1,2,4$
(the sign of an eigenvector is arbitrary and is fixed positive at the nucleus):

```python
--8<-- "tutorials/waves-em/hydrogen_orbitals_3d.py:study"
```

| mesh | vertices | unknowns | 1s | $n=2$, worst of 4 | $n=3$, worst of 9 |
|---|---|---|---|---|---|
| coarse | 2 538 | 18 148 | $4.7\times10^{-2}$ | $3.3\times10^{-2}$ | $3.0\times10^{-2}$ |
| fine | 4 705 | 35 038 | $1.0\times10^{-3}$ | $2.3\times10^{-3}$ | $4.0\times10^{-3}$ |

The table gives the relative error of the energy. Every level on the fine mesh is closer to $-1/(2n^2)$ than on the
coarse one, and the assertion requires it level by level; in the worst cases the error falls by a factor of 47 (ground state), 14 ($n=2$) and 7.5 ($n=3$). The ground state of the fine mesh is
$0.34408$, $0.20774$, $0.07655$ and $0.01025$ at $r\approx0.5,1,2,4$, against $0.34251$, $0.20754$, $0.07633$ and
$0.01033$ from the exact formula (the unknown's exact radius is used in the script). The outer shells are the least
accurate: the $n=3$ states reach out to about $20\,a_0$, where the elements are largest.

## Check 2: real orbitals inside the degenerate levels

Within a level, the solver returns an arbitrary mixture of the $n^2$ degenerate states: nothing in the eigenproblem
picks the shapes $2p_z$ or $3d_{z^2}$ that the pictures show. They are recovered by projecting the exact orbital
onto the level's computed states in the mass inner product, $c=V^{\!\top}M\,g$ and $\psi=Vc/|c|$, where $V$ holds the
level's states and $g$ is the exact orbital. The share $|c|^2/g^{\!\top}Mg$ says how much of $g$ lies in the computed
level; if the level were not the right one, or the mesh too coarse, it would be small:

```python
--8<-- "tutorials/waves-em/hydrogen_orbitals_3d.py:orbitals"
```

| orbital | $1s$ | $2s$ | $2p_z$ | $3p_z$ | $3d_{xz}$ | $3d_{z^2}$ |
|---|---|---|---|---|---|---|
| share of the exact orbital in the computed level | 0.99999 | 0.99999 | 0.99998 | 0.99904 | 0.99971 | 0.99971 |
| distance of the 90 % surface from the nucleus ($a_0$) | 2.8 | 9.4 | 9.5 | 20.7 | 18.5 | 19.4 |

The assertion requires a share above 0.99.

![Six orbitals, each drawn at its own size and cut open along a vertical plane: 1s, a sphere; 2s, a disc-shaped section of a large blue shell with a small orange core inside; 2p along z, two lobes one above the other; 3p along z, two large lobes with a small pair of opposite sign inside them; 3d in the xz plane, four lobes in a cross; 3d with the z-squared shape, two lobes with a ring around the waist. Orange is positive, blue negative. Each panel gives the orbital's name, the computed energy of its level and the largest distance of the surface from the nucleus.](hydrogen_orbitals_3d.png)

Each orbital is drawn at its own scale; the last number is the size in Bohr radii, which grows with the shell. The
three $n=3$ orbitals have the energy $-0.0554$ ($-1/18=-0.0556$ exactly), the two $n=2$ orbitals $-0.1249$
($-0.125$), and the $1s$ state $-0.5005$ ($-0.5$).

## What to notice

- The eigenproblem is a pair of forms, the Hamiltonian and the mass; the elements, the Coulomb term and the boundary
  condition are the same words as for any other FEM problem in jNO. Everything else is a check.
- Where the mesh is graded matters as much as how many cells there are: the coarse mesh has 2 538 vertices and the
  fine one 4 705, but the finer ground state error is smaller by a factor 50, because the fine mesh puts its small
  cells at the nucleus.
- The ball confines the electron: the exact levels are for unbounded space, so the radius $R=30\,a_0$ must leave
  the states that are asked for well inside; the 14 lowest are, and the error above includes this confinement.
- The degeneracy is only approximate on a mesh that does not have the spherical symmetry: the states of a level
  differ slightly, and the script checks that the spread inside a level stays below a tenth of the gap to the next.
- Honest scope: the real orbitals are picked by projecting the known shapes; the eigensolver alone does not choose
  them. The projection step is plain numpy on the matrices jNO returns.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/hydrogen_orbitals_3d.py:code"
    ```
