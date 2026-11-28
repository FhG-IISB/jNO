# A channel at a prescribed flow rate

<span class="tutorial-tag">FEM</span> [:material-download: `channel_flow_rate.py`](channel_flow_rate.py){ .tutorial-download download="channel_flow_rate.py" }

Stokes flow through a channel is usually driven by a pressure you choose. Here the **flow rate** `Q` is
prescribed instead, and the inlet pressure that delivers it is solved for. That pressure is a single
number, so it is a **constant unknown**: `P = d.unknown.scalar(constant=True)`.

![The speed in a channel, darkest on the axis, with the velocity profile u_x(y) drawn at three stations
as a curve whose horizontal extent is u_x; the three profiles are the same parabola.](channel_flow_rate.png)

The shading is the speed of the computed velocity; the curves are the computed profile $u_x(y)$ at three
stations along the channel, each a parabola that peaks at $1.5\,Q/H$.

## The unknowns and their test functions

```python
u = d.unknown.vector(2, order=2)                   # Taylor-Hood velocity
p = d.unknown.scalar(name="p")                     # and pressure
P = d.unknown.scalar(constant=True, name="P_in")   # the inlet pressure: one value
v, q, W = u.test(), p.test(), P.test()
```

Each test function is derived from its unknown, so space, shape and order always match.

## The term list

```python
fem = jno.fem(
    [
        ddot(grad(u), grad(v)) - p * div(v),  # momentum
        -q * div(u),  # continuity
        P * (-v.bind(x=xi, y=yi)[0]),  # inlet traction -P n, with n = (-1, 0)
        (u.bind(x=xi, y=yi)[0] - Q / H) * W,  # the flow rate through the inlet: an integral row
        u(xw, yw) - 0.0,  # no slip
        u(xi, yi)[1] - 0.0,  # inflow normal to the inlet
    ]
)
```

`P` multiplies the inlet traction like any coefficient. Its test function `W` is one everywhere, so the
term `(u.bind(x=xi, y=yi)[0] - Q/H) * W` integrated over the inlet is the equation `∫ u_x dy = Q`. Nothing else is
needed: the constant is assembled as one extra DOF after the fields.

## What to notice

- The answer is the Poiseuille value `P = 12 Q L / H³ = 7.2` to round-off, on a 32 × 32 mesh (9,540 DOFs) as
  on a 6 × 6 one; the velocity is the parabola and the pressure the linear profile, both in the Taylor-Hood
  space, so they are exact too.
- `P` has no diagonal entry of its own — its only equation is the `W` row — so this is a bordered saddle
  system and is solved directly (`linear=jno.solve.lu()`).
- The same constant can instead be **tied** to a field on a region, `u(region) - U`, which makes the
  field uniform there with a solved-for value. See [Boundary conditions](../../methods/fem/boundary-conditions.md#tying-a-region-to-a-constant-uregion-u).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/channel_flow_rate.py:code"
    ```
