# A ringing bridge: a gmsh mesh, modes and elastodynamics

<span class="tutorial-tag">FEM</span> [:material-download: `ringing_bridge.py`](ringing_bridge.py){ .tutorial-download download="ringing_bridge.py" }

A concrete arch bridge, 20 m long and 8.5 m high: a deck on an arch ring, carried by columns with open
spandrels between them, and two end walls, all clamped to the ground. Its outline is **not** made with
`jno.shape`: it is drawn in a few lines of gmsh, written to a `.msh` file next to the script and **imported
into jNO** with `jno.domain("ringing_bridge.msh")`, the route for any mesh made elsewhere (gmsh, a CAD
package). The physical groups of the file, `feet` and `deck`, come through as region names. On this bridge we
compute the first modes ($K\varphi=\omega^2 M\varphi$) and the **ringing** after a release, which must happen
at the first eigenfrequency.

$$\rho\,u_{tt} = \nabla\!\cdot\sigma(u),\qquad \sigma(u)=\lambda(\nabla\!\cdot u)\,I + 2\mu\,\varepsilon(u).$$

![An arch bridge outline: a deck on top of an arch ring with columns and open spandrels, clamped at the abutments, drawn deformed in its ringing and coloured by the displacement magnitude in viridis. The animation shows the first three periods of the ringing at 18 Hz, slowed down: the deck slides to and fro along its length while the columns and end walls bend.](ringing_bridge.gif)

The animation shows the first three periods (0.17 s of the 0.7 s march, every second step), slowed
down so that one period lasts about two seconds. The bridge is drawn
deformed with the displacement **multiplied by 2500** (the largest real displacement is 0.2 mm, so the drawing
shows up to 0.5 m); the colour is the displacement magnitude $|u|$, and the thin grey line is the undeformed
outline. The units are kN, m and s (so the density is in t/m³); the material is concrete ($E=30$ GPa,
$\nu=0.2$, $\rho=2.4$ t/m³) in plane stress.

## The outline, in gmsh, and into jNO

The deck, the arch ring (a disk of radius 8.6 m, the opening a disk of radius 7.4 m), the columns and the end
walls are fused, cut to the box $[0,20]\times[0,8.5]$, and the opening under the arch is removed. Two physical
groups name the feet (the curves on the ground) and the deck's road surface; the mesh is written to disk:

```python
gmsh.initialize()
gmsh.model.add("bridge")
occ = gmsh.model.occ
box = lambda x0, y0, x1, y1: (2, occ.addRectangle(x0, y0, 0, x1 - x0, y1 - y0))
disk = lambda r: (2, occ.addDisk(10, -2.4, 0, r, r))
columns = [box(10 + s * c - 0.4, 0, 10 + s * c + 0.4, 8) for c in (0, 3.8, 7.0) for s in (-1, 1)]
parts = [box(0, 7.5, 20, 8.5), disk(8.6), box(0, 0, 0.8, 8.5), box(19.2, 0, 20, 8.5)] + columns
body, _ = occ.fuse(parts[:1], parts[1:])
inside, _ = occ.intersect(body, [box(0, 0, 20, 8.5)])
bridge, _ = occ.cut(inside, [disk(7.4)])
occ.synchronize()
bbox = lambda c: gmsh.model.getBoundingBox(1, c)  # xmin, ymin, zmin, xmax, ymax, zmax
curves = gmsh.model.getEntities(1)
gmsh.model.addPhysicalGroup(2, [b for _, b in bridge], name="bridge")
gmsh.model.addPhysicalGroup(1, [c for _, c in curves if bbox(c)[4] < 1e-6], name="feet")  # on the ground y = 0
gmsh.model.addPhysicalGroup(1, [c for _, c in curves if bbox(c)[1] > 8.5 - 1e-6], name="deck")  # the road, y = 8.5
gmsh.option.setNumber("Mesh.MeshSizeMax", 0.25)
gmsh.model.mesh.generate(2)
mesh_file = Path(__file__).with_name("ringing_bridge.msh")
gmsh.write(str(mesh_file))
gmsh.finalize()

d = jno.domain(str(mesh_file), time=(0.0, T, N))  # the file's physical groups are the tags
```

The file, [`ringing_bridge.msh`](ringing_bridge.msh) (1718 vertices, 2880 triangles, 123 kB), is what jNO
reads; the script writes it again on every run, so the geometry lives in the script. Everything after
`jno.domain` is as for a `jno.shape` domain: `d.variable("feet")` and `d.variable("deck")` select the groups,
and `interior` and `initial` are derived by jNO because the file does not define them.

## Modes, then the ringing

The stiffness is written once as the equation and reused for the modal problem; the mass is a second form.
The mesh is too large for the dense reduction that `eigs` uses by default (several minutes for 12 000 DOFs on
a loaded machine), so the four lowest modes are asked by shift-invert about zero (`sigma=0.0`):

```python
K = jno.fem([stiffness, u(xf, yf) - (0.0, 0.0)])
M = jno.fem([mass])
w2, modes = K.eigs(mass=[mass], k=4, sigma=0.0)
freq = np.sqrt(np.asarray(w2).ravel()) / (2 * np.pi)
```

![The four lowest vibration modes of the bridge, each drawn deformed (largest displacement 1.2 m) on the undeformed outline and coloured by the displacement magnitude in viridis: mode 1 at 18.0 Hz slides the deck along its length, mode 2 at 35.4 Hz bends the arch symmetrically, mode 3 at 35.7 Hz is the antisymmetric counterpart, and mode 4 at 39.1 Hz bends the two end walls.](ringing_bridge.png)

The first mode (18.0 Hz) is the soft one: the whole deck slides along the span while the columns and end walls
bend. The arch bends in modes 2 and 3 (35.4 and 35.7 Hz, symmetric and antisymmetric), and the two end walls
alone bend in mode 4 (39.1 Hz).

The bridge is then loaded by a braking force, a traction $(10, 0)$ kN/m² on the road surface, solved
statically, and **released** from that state at rest: the march starts from $[u_\text{static};0]$ in place of
the initial conditions, with the trapezoidal rule and a sparse-direct solver at each of the 700 steps:

```python
brake_load = dot(jno.np.vector(brake, 0.0), v.bind(x=xd, y=yd))
u_static = np.asarray(jno.fem([stiffness, u(xf, yf) - (0.0, 0.0), brake_load]).solve(linear=jno.solve.lu()))

# rho u_tt = div sigma(u): the second time derivative is reduced to [u, u_t] and marched by the trapezoidal rule
fem = jno.fem(
    [
        rho * dot(u.bind(x=x, y=y, t=t).tt, v) + stiffness,
        u(xf, yf) - (0.0, 0.0),
        u(x0, y0) - (0.0, 0.0),
        u.bind(x=x0, y=y0, t=t0).t - (0.0, 0.0),
    ]
)
n = fem.offsets[1]
traj = np.asarray(fem.solve(x0=np.concatenate([u_static, np.zeros(n)]), linear=jno.solve.lu()).eval())
```

The braking state looks like the first mode (the softest shape the structure has), so the bridge rings
mostly at 18 Hz, with the higher modes riding on it.

## Two checks

The trapezoidal rule conserves energy for any linear system, even one with the wrong frequency, so the check
that matters is the frequency: the mid-deck motion is Fourier transformed (zero-padded, Hann-windowed) and its
peak compared with the first eigenfrequency of the modal analysis; the discrete energy (kinetic plus strain)
and the clamped feet are checked too:

```python
assert abs(f_ring / freq[0] - 1) < 0.03 and drift < 1e-3 and clamp < 1e-8
```

!!! warning "Soft modes need float64"
    The soft first mode is a small difference of large numbers: the script enables `jax_enable_x64`, and
    `jno.fem` warns when a second-order-time form is assembled without it.

## Result

The mesh has 1718 vertices and 2880 triangles (12 638 degrees of freedom for $u$ with P2 elements, 25 276 in the state $[u;u_t]$); the whole
run takes about four minutes.

```
ringing bridge: dofs=25276  first modes [17.97 35.37 35.7  39.13] Hz  mid-deck |u| released from 1.49e-04 m
  ringing at 17.97 Hz vs first eigenfrequency 17.97 Hz   energy drift = 2.2e-10   clamped max |u| = 4.9e-19
```

The bridge rings at 17.97 Hz, the first eigenfrequency of the imported mesh, to the resolution of the
spectrum (about 0.05 Hz after zero padding; the 0.7 s window holds 12.6 periods); the energy is conserved to
$2\times10^{-10}$ and the clamped feet stay fixed.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/ringing_bridge.py:code"
    ```
