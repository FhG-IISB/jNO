# The hydrogen atom: orbitals from a 3-D eigenproblem

<span class="tutorial-tag">FEM</span> [:material-download: `hydrogen_orbitals_3d.py`](hydrogen_orbitals_3d.py){ .tutorial-download download="hydrogen_orbitals_3d.py" }

The orbitals of the hydrogen atom, the shapes every chemistry book draws, computed as a 3-D finite-element
eigenproblem and checked against the exact energies and wave functions.

![Animation of the 3d orbital with the z^2 shape, seen from a camera that circles it once. The orbital is cut open along a vertical plane through the nucleus. A blue ring-shaped lobe (negative sign of the wave function) lies around the middle, an orange lobe (positive) sits above it and another below it, each a rounded blob; the flat cut faces show the sections of the lobes.](hydrogen_orbitals_3d.gif)

The computed $3d_{z^2}$ orbital, cut open along $y=0$: the surfaces $\psi=+c$ (orange) and $\psi=-c$ (blue) inside
which the orbital holds 90 % of its probability.

## The problem

The time-independent Schrödinger equation of the electron in atomic units (lengths in $a_0$, energies in hartree):

$$-\tfrac12\,\Delta\psi-\frac{\psi}{r}=E\,\psi ,\qquad r=\sqrt{x^2+y^2+z^2},$$

on a ball of radius $30\,a_0$ with $\psi=0$ on its sphere. The exact energies are $E=-1/(2n^2)$, each $n^2$-fold
degenerate, and the ground state is $\psi_{1s}=e^{-r}/\sqrt\pi$.

## The jNO code

The ball is meshed with a size field that is small at the nucleus, where $\psi$ has a cusp, and coarse far away. The
Coulomb term is a plain coefficient, and `H.eigs` takes the Hamiltonian form and the mass form and finds the 14
lowest states ($1+4+9$) by shift-invert below the ground state:

```python
--8<-- "tutorials/waves-em/hydrogen_orbitals_3d.py:solve"
```

Within a degenerate level the solver returns an arbitrary mixture of states. The real orbitals ($2p_z$, $3d_{z^2}$, …)
are recovered by projecting the exact orbital $g$ onto the level's computed states $V$ in the mass inner product,
$c=V^{\!\top}M\,g$ and $\psi=Vc/|c|$:

```python
--8<-- "tutorials/waves-em/hydrogen_orbitals_3d.py:orbitals"
```

## Result

Relative energy error on two meshes (P2):

| mesh | unknowns | 1s | $n=2$, worst of 4 | $n=3$, worst of 9 |
|---|---|---|---|---|
| coarse | 18 148 | $4.7\times10^{-2}$ | $3.3\times10^{-2}$ | $3.0\times10^{-2}$ |
| fine | 35 038 | $1.0\times10^{-3}$ | $2.3\times10^{-3}$ | $4.0\times10^{-3}$ |

Every level of the fine mesh is closer to $-1/(2n^2)$, and the $n^2$-fold levels stay together.

![Six orbitals, each drawn at its own size and cut open along a vertical plane: 1s, a sphere; 2s, a disc-shaped section of a large blue shell with a small orange core inside; 2p along z, two lobes one above the other; 3p along z, two large lobes with a small pair of opposite sign inside them; 3d in the xz plane, four lobes in a cross; 3d with the z-squared shape, two lobes with a ring around the waist. Orange is positive, blue negative. Each panel gives the orbital's name, the computed energy of its level and the largest distance of the surface from the nucleus.](hydrogen_orbitals_3d.png)

| orbital | $1s$ | $2s$ | $2p_z$ | $3p_z$ | $3d_{xz}$ | $3d_{z^2}$ |
|---|---|---|---|---|---|---|
| share of the exact orbital in the computed level | 0.99999 | 0.99999 | 0.99998 | 0.99904 | 0.99971 | 0.99971 |
| size of the 90 % surface ($a_0$) | 2.8 | 9.4 | 9.5 | 20.7 | 18.5 | 19.4 |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/hydrogen_orbitals_3d.py:code"
    ```
