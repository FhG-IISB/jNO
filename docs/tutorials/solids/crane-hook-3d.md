# A crane hook in 3-D, checked against curved-beam theory

<span class="tutorial-tag">FEM</span> [:material-download: `crane_hook_3d.py`](crane_hook_3d.py){ .tutorial-download download="crane_hook_3d.py" }

A crane hook is a bar with a circular cross-section bent into a J: a straight shank, clamped at its top, a
half-circle bend, and a short tip. The load hangs in the bend, so the bend is bent open further: the inside of
the bend, next to the shank, is in tension and carries the highest stress. The geometry is one chain in jNO, a
disk **swept** along a path of a line, an arc and a line, and the elastic problem is the 3-D weak form

$$\int_\Omega \sigma(u):\varepsilon(v)\,dx = \int_{\Gamma_\text{load}} t\cdot v\,ds,\qquad
\sigma(u)=\lambda\,\mathrm{tr}\,\varepsilon(u)\,I+2\mu\,\varepsilon(u).$$

![A crane hook seen from the front and a little above, a lit 3-D surface coloured by the von Mises stress in plasma, from dark blue (low) to yellow (high): the shank on the left is clamped at its top, the bend is loaded at its bottom, and the stress is highest on the inside of the bend just below the shank (orange to yellow), low in the tip on the right.](crane_hook_3d.png)

The surface is the boundary of the tetrahedral mesh, drawn deformed with the displacement multiplied by 60
(the largest real displacement is 1.2 mm) and lit from the upper left. The colour is the **von Mises stress**, a
derived quantity: the exact gradient of the computed P2 displacement is evaluated at the vertices of every
tetrahedron and averaged over the tetrahedra around each vertex (weights: the volumes), then interpolated
linearly inside each surface triangle. Units are mm, N and MPa; the steel has $E=210$ GPa and $\nu=0.3$.

## The shape: a swept disk

The bar has radius $a=30$ mm; the centre line runs 150 mm down the shank, bends through a half circle of radius
$R=100$ mm and goes 80 mm up again. `jno.shape.disk(...).sweep(path)` makes the solid and meshes it:

```python
axis = (
    jno.Path(0, 0, 0)
    .line_to(0, 0, -shank)
    .arc_to(2 * R, 0, -shank, through=(R, 0, -shank - R))
    .line_to(2 * R, 0, -shank + tip)
)
d = jno.shape.disk(0, 0, a, size=h).sweep(axis).domain()
```

A sweep names only its `boundary`, so the two regions that carry conditions are picked with a predicate:
the clamp is the shank's top face, and the load is a pressure on a patch on the inside of the bend at the
bottom (where a sling or a pin rests), $\lvert x-R\rvert<0.3R$ and nearer the centre of the bend than $R-0.3a$:

```python
cx, cy, cz, _ = d.variable("clamp", where=lambda x, y, z: z > -1e-6, split=True)  # the shank's top face
inner = lambda x, y, z: (np.hypot(x - R, z + shank) < R - 0.3 * a) & (np.abs(x - R) < 0.3 * R) & (z < -shank)
px, py, pz, _ = d.variable("patch", where=inner, split=True)  # the sling rests on the inside of the bend
```

## The weak form, in 3-D

The weak form is the same as in 2-D, with a P2 vector field of three components and a three-component clamp;
the load is a downward pressure of 7 N/mm² on the patch. The load that results is not set but **read back**:
the reaction at the clamp is the residual of the stiffness term summed over the clamped $z$ degrees of freedom.

```python
u = d.unknown.vector(3, order=2)
v = u.test()
eps = lambda w: jno.np.symgrad(w, [x, y, z])
ddot, tr = lambda a, b: jno.np.inner(a, b, n_contract=2), jno.np.trace
stiffness = lam * tr(eps(u)) * tr(eps(v)) + 2 * mu * ddot(eps(u), eps(v))  # sigma(u) : eps(v)

traction = jno.np.inner(jno.np.vector(0.0, 0.0, -pressure), v.bind(x=px, y=py, z=pz))  # a downward pressure on the patch
fem = jno.fem([stiffness, u(cx, cy, cz) - (0.0, 0.0, 0.0), traction])
sol = np.asarray(fem.solve(linear=jno.solve.lu()))
residual = np.asarray(fem.eval(stiffness, sol))
load = -float(residual[fem.region_dofs("clamp", component=2)].sum())  # the clamp reaction is the load F
```

## The check: Winkler-Bach curved-beam theory

For a curved bar of circular section (radius $a$, centre-line radius $R$) the stress is not linear across the
section: the neutral axis moves towards the centre of curvature, to $r_n=\tfrac12\bigl(R+\sqrt{R^2-a^2}\bigr)$,
and the inner fibre, at radius $R-a$, is the most stressed. The section $\varphi$ radians into the bend carries
the load $F$ with a normal force $F\cos\varphi$ and a bending moment $FR\cos\varphi$ (the load line is a distance
$R\cos\varphi$ from the section's centroid), so at its inner fibre

$$\sigma_i(\varphi)=\frac{F\cos\varphi}{A}\left(1+\frac{R\,(r_n-R+a)}{(R-r_n)(R-a)}\right),\qquad A=\pi a^2 .$$

It is largest at $\varphi=0$, the section through the centre of curvature where the shank meets the bend (the
critical section of a crane hook). The script compares it with the von Mises stress of the computed solution on
the inner fibre of the surface (on the plane $y=0$, where the stress is nearly uniaxial).

!!! note "The stress is computed outside jNO for now"
    jNO has no public way yet to evaluate a derived field of a vector solution, such as the von Mises stress,
    at the nodes: `fem.eval` returns weak-form rows or an integral (open issue: derived fields of a vector
    FEM solution). The script therefore forms the P2 displacement gradient at the vertices with numpy, from
    the element Jacobians. The solve, the clamp reaction and everything else are jNO.

The comparison:

```python
A = np.pi * a**2
rn = (R + np.sqrt(R**2 - a**2)) / 2  # radius of the neutral axis
winkler = lambda phi: load * np.cos(phi) / A * (1 + R * (rn - (R - a)) / ((R - rn) * (R - a)))
```

## Result

The mesh has 15 412 vertices and 73 714 tetrahedra ($h=4.5$ mm, 6.7 elements across the bar radius) and
332 304 degrees of freedom; the solve takes about 8 minutes on the CPU (14 GB).

```
load F=29116 N; Winkler-Bach inner fibre at phi=0: 187.2 MPa
  phi  0-15 deg: FE 184.2  theory 185.6
  phi 15-30 deg: FE 180.6  theory 173.0
  phi 30-45 deg: FE 160.5  theory 148.5
  phi 45-60 deg: FE 130.6  theory 114.0
  phi 60-75 deg: FE  95.1  theory  71.6
  phi 75-90 deg: FE  48.7  theory  24.4
  FE inner-fibre peak 184.2 MPa vs Winkler-Bach 187.2 MPa (-1.6 %)
  largest surface value away from the clamp 184.2 MPa at phi=15 deg, y=0.0 mm
```

The peak agrees: 184.2 MPa from the finite elements against 187.2 MPa from theory, 1.6 % lower, and it sits
where the theory puts it, on the inner fibre at the start of the bend (the largest surface value away from the
clamp is the same point). The agreement is **not** uniform along the bend. The table compares the finite-element
maximum in a 15-degree band with the theory at the middle of the band, and the finite elements are 4 to 15 %
above it from 15 to 60 degrees and well above it near the load (the theory's stress is small there): the
von Mises stress also contains the shear $F\sin\varphi$ that grows towards the saddle, and the pressure patch
itself is outside Winkler-Bach, which is a beam theory and compares only a normal stress.
So the check is the peak at the critical section, and that agrees to under 2 %.

!!! note "Other meshes"
    The same script at $h=6$ mm gave a peak 2.1 % below theory and at $h=14$ mm 1.5 % below, so the number
    moves by a fraction of a percent with the mesh. The load does move: the patch is the set of surface
    triangles the predicate selects, so its area (and with it $F$, read back from the reaction) changes with
    the mesh, from 20.3 kN at $h=14$ to 28.4 kN at $h=6$ and 29.1 kN at $h=4.5$; the theory is evaluated with the
    $F$ of each run.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/crane_hook_3d.py:code"
    ```
