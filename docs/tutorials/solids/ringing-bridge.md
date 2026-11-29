# A ringing bridge: a gmsh mesh, modes and elastodynamics

<span class="tutorial-tag">FEM</span> [:material-download: `ringing_bridge.py`](ringing_bridge.py){ .tutorial-download download="ringing_bridge.py" }

A concrete arch bridge, 20 m long, brakes a heavy truck and is then let go. It rings, and it must ring at its first
natural frequency. The outline is drawn in gmsh and imported into jNO as a mesh file, the route for any mesh made
elsewhere.

![An arch bridge outline: a deck on top of an arch ring with columns and open spandrels, clamped at the abutments, drawn deformed in its ringing and coloured by the displacement magnitude in viridis. The animation shows the first three periods of the ringing at 18 Hz, slowed down: the deck slides to and fro along its length while the columns and end walls bend.](ringing_bridge.gif)

The first three periods of the ringing, slowed down, with the displacement magnified 2500 times and coloured by its
magnitude. Concrete, $E=30$ GPa, $\nu=0.2$, $\rho=2.4$ t/m³, plane stress.

## The problem

Linear elastodynamics, clamped at the feet:

$$\rho\,u_{tt} = \nabla\!\cdot\sigma(u),\qquad \sigma(u)=\lambda(\nabla\!\cdot u)\,I + 2\mu\,\varepsilon(u),$$

with the modes $K\varphi=\omega^2M\varphi$. The bridge is first loaded by a braking traction on the road surface,
solved statically, and released from that state at rest.

## The jNO code

**The mesh** is drawn with gmsh and written to a file; its physical groups become region names in jNO:

```python
gmsh.model.addPhysicalGroup(2, [b for _, b in bridge], name="bridge")
gmsh.model.addPhysicalGroup(1, [c for _, c in curves if bbox(c)[4] < 1e-6], name="feet")  # on the ground y = 0
gmsh.model.addPhysicalGroup(1, [c for _, c in curves if bbox(c)[1] > 8.5 - 1e-6], name="deck")  # the road, y = 8.5
...
d = jno.domain(str(mesh_file), time=(0.0, T, N))  # the file's physical groups are the tags
```

**The modes** use the same stiffness term, with shift-invert about zero:

```python
K = jno.fem([stiffness, u(xf, yf) - (0.0, 0.0)])
M = jno.fem([mass])
w2, modes = K.eigs(mass=[mass], k=4, sigma=0.0)
freq = np.sqrt(np.asarray(w2).ravel()) / (2 * np.pi)
```

**The ringing**: `u.tt` makes the form second order in time, reduced to $[u,u_t]$ and marched by the trapezoidal rule.
The march starts from the static braking state through `x0`:

```python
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

## Result

![The four lowest vibration modes of the bridge, each drawn deformed (largest displacement 1.2 m) on the undeformed outline and coloured by the displacement magnitude in viridis: mode 1 at 18.0 Hz slides the deck along its length, mode 2 at 35.4 Hz bends the arch symmetrically, mode 3 at 35.7 Hz is the antisymmetric counterpart, and mode 4 at 39.1 Hz bends the two end walls.](ringing_bridge.png)

12 638 unknowns for $u$ (P2). The first mode slides the deck along the span; the arch bends in modes 2 and 3.

| check | result |
|---|---|
| ringing frequency (peak of the mid-deck spectrum) | 17.97 Hz |
| first eigenfrequency | 17.97 Hz |
| energy drift over the march | $2.2\times10^{-10}$ |
| largest displacement at the clamped feet | $4.9\times10^{-19}$ |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/ringing_bridge.py:code"
    ```
