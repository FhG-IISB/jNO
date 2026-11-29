# A channel at a prescribed flow rate

<span class="tutorial-tag">FEM</span> [:material-download: `channel_flow_rate.py`](channel_flow_rate.py){ .tutorial-download download="channel_flow_rate.py" }

A pump delivers a fixed flow rate through a channel. What inlet pressure does it take? Stokes flow is usually
driven by a pressure you choose; here the flow rate $Q$ is fixed instead, and the inlet pressure that delivers it
is one more unknown, a single number.

![The speed in a channel, darkest on the axis, with the velocity profile u_x(y) drawn at three stations
as a curve whose horizontal extent is u_x; the three profiles are the same parabola.](channel_flow_rate.png)

The speed of the computed velocity, with the profile $u_x(y)$ at three stations, each a parabola peaking at
$1.5\,Q/H$.

## The problem

Stokes flow in a channel of length $L$ and height $H$, no slip on the walls, a traction $-P\,\mathbf n$ at the inlet
with $P$ unknown, and one extra equation for it:

$$-\Delta\mathbf u + \nabla p = 0,\qquad \nabla\!\cdot\mathbf u = 0,\qquad \int_\text{inlet} u_x\,dy = Q .$$

The exact answer is the Poiseuille value $P=12\,Q\,L/H^3$.

## The jNO code

The inlet pressure is a **constant unknown**, and each test function comes from its own unknown:

```python
u = d.unknown.vector(2, order=2)                   # Taylor-Hood velocity
p = d.unknown.scalar(name="p")                     # and pressure
P = d.unknown.scalar(constant=True, name="P_in")   # the inlet pressure: one value
v, q, W = u.test(), p.test(), P.test()
```

`P` multiplies the inlet traction like any coefficient. Its test function `W` is one everywhere, so the flow-rate
term integrated over the inlet is the equation $\int u_x\,dy=Q$:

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

## Result

$P=7.2$, the Poiseuille value, to round-off, on a $6\times6$ mesh as on a $32\times32$ one: the parabola and the
linear pressure lie in the Taylor–Hood space, so they are exact.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/channel_flow_rate.py:code"
    ```
