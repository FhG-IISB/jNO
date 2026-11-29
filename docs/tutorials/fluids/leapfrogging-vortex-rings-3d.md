# Leapfrogging vortex rings

<span class="tutorial-tag">spectral</span> [:material-download: `leapfrogging_vortex_rings_3d.py`](leapfrogging_vortex_rings_3d.py){ .tutorial-download download="leapfrogging_vortex_rings_3d.py" }

Two coaxial vortex rings of the same circulation, one behind the other, in a triply periodic box: the incompressible Navier-Stokes equations in velocity-pressure form, with the pressure from its Poisson equation, solved with `jno.spectral` and `jno.solve.etdrk4()`.

![Two vortex rings drawn as iso-surfaces of the vorticity magnitude (orange inside, translucent blue outside) from t = 0 to t = 12: the rear ring contracts and slips through the front ring, then the roles swap and it happens again, before the two rings merge into one.](leapfrogging_vortex_rings_3d.gif)

The rings have circulation $\Gamma = 2$, radius $R = 1$, a Gaussian core of size $0.15$ and start $1.5$ apart; the viscosity is $5\times10^{-4}$. Each ring induces a flow that contracts the one behind it and widens the one ahead: the rear ring speeds up and passes through the front one, which slows, and the roles swap. The animation shows the two level sets of the vorticity magnitude $|\omega|$ (a fixed fraction of its initial peak), computed spectrally from the saved velocity, in a window that moves with the rings. It is a derived quantity, rendered with Blender.

## Equations

With $\omega = \nabla\times u$ and $P = p + |u|^2/2$,

$$
u_t + \omega\times u + \nabla P = \nu\,\Delta u, \qquad \Delta P = -\nabla\cdot(\omega\times u),
$$

so $\nabla\cdot u = 0$ is carried by the pressure equation instead of being imposed. The box is $5\times5\times7.5$ with $85\times85\times121$ Fourier modes (odd, see below), 3/2 dealiasing and $600$ steps up to $t = 12$ in six segments of $20$ saved states.

## Checks

- **Single ring against Saffman.** Saffman's thin-ring speed $U = \frac{\Gamma}{4\pi R}\bigl(\ln\frac{8R}{a} - 0.558\bigr)$ for a Gaussian (Lamb-Oseen) core of size $a$ (formula (1.1) of Kaplanski et al., *A generalised vortex ring model*). The speed of a ring is that of its vorticity centroid, the mean of $u_z$ with weights $|\omega|/\rho$. In a box twice as wide as the working one (images far away) the initial field gives $0.5403$ against $0.5441$ ($-0.7\,\%$). The periodic images of the working box slow the ring (initial speed $0.5052$ there), so the march in the working box is checked against itself: the centroid travels $2.8745$ over $6$ time units, the integral of its speed from the computed velocity is $2.8706$ (the formula is not applied at later times, the ring sheds a tail).
- **Energy budget.** $E(t_1) - E(t_0) + \nu\int\!\!\int|\omega|^2\,dV\,dt$ against the energy lost: $1.2\times10^{-4}$ relative ($E$ falls from $8.1469$ to $6.7630$).
- **Divergence.** $\max|\nabla\cdot u| = 3.4\times10^{-13}$ at every saved state.
- **Passes.** The two maxima of the azimuthal mean of $|\omega|$ are followed; the rear ring overtakes the front one twice, at about $t = 4$ and $t = 8.7$, with radii between $0.53$ and $1.29$. Then the cores overlap and the pair merges into one ring; the page and the animation stop there.

An even number of Fourier modes in any direction makes $\nabla\cdot u$ grow from round-off to order one in this formulation, which is why the modes are odd; the issue is filed (even order, Nyquist planes) and the tutorial keeps the odd orders.

## The script

```python
--8<-- "tutorials/fluids/leapfrogging_vortex_rings_3d.py:code"
```

## What to notice

- The three velocity components and the pressure are four Fourier unknowns; the pressure equation is written as `lap(P) + f1.x + f2.y + f3.z`, the divergence of $\omega\times u$ written out by hand, because `.div()` of a vector expression has shape `(n,)` here.
- `P.mean` fixes the arbitrary constant of the pressure.
- The viscous term is linear with constant coefficients, so `etdrk4()` integrates it exactly; only $\omega\times u$ is stepped.

See [Spectral methods](../../methods/spectral.md) for the formulation.
