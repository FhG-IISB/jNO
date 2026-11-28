# A ringing cantilever: elastodynamics and modal analysis

<span class="tutorial-tag">FEM</span> [:material-download: `elastodynamics_cantilever_2d.py`](elastodynamics_cantilever_2d.py){ .tutorial-download download="elastodynamics_cantilever_2d.py" }

The **vector** sibling of the [vibrating membrane](../waves-em/wave-membrane-2d.md): a plane-stress beam clamped
at the root, obeying Newton's second law for a continuum,

$$\rho\,u_{tt} = \nabla\!\cdot\sigma(u),\qquad \sigma(u)=\lambda(\nabla\!\cdot u)\,I + 2\mu\,\varepsilon(u).$$

The displacement $u=(u_x,u_y)$ carries a *second* time derivative `.tt`, so `jno.fem` reduces the
problem to the first-order system in $y=[u,\,v{=}u_t]$ and integrates it with the
energy-conserving trapezoidal rule ($\theta=\tfrac12$).

![A cantilever beam, clamped on the left, vibrating in its fundamental bending mode. The beam is drawn deformed at true scale and coloured by its vertical displacement in viridis; the animation shows one full period, the tip swinging between about +1 and -1 beam heights.](elastodynamics_cantilever_2d.gif)

The animation is one period of the computed vibration (every second time step of the march, so it loops).
The beam is drawn at **displacement scale 1**: the mode is normalised to unit maximum displacement, which is
one beam height, so nothing is exaggerated. The colour is the vertical displacement $u_y$; the thin grey
rectangle is the undeformed beam.

## The weak form is the whole problem

The strain and the double contraction are aliased once, so the stiffness reads as the equation; the inertia
is the term with `.tt`, and the initial displacement and velocity are two more terms:

```python
eps = lambda w: jno.np.symgrad(w, [x, y])
dot, ddot, tr = jno.np.inner, lambda a, b: jno.np.inner(a, b, n_contract=2), jno.np.trace
stiffness = lam * tr(eps(u)) * tr(eps(v)) + 2 * mu * ddot(eps(u), eps(v))  # sigma(u) : eps(v)

# rho u_tt = div sigma(u); the second time derivative is reduced to [u, u_t] and marched by the trapezoidal rule
fem = jno.fem(
    [
        rho * dot(u.bind(x=x, y=y, t=t).tt, v) + stiffness,
        u(xl, yl) - (0.0, 0.0),
        u(x0, y0) - (0.0, 0.0),
        u.bind(x=x0, y=y0, t=t0).t - (0.0, 0.0),
    ]
)
```

`.tt` triggers the second-order route; the vector value shape `(2,)` makes it elastodynamics. The
state is $y=[u;v]$ of size $2N$, split with `fem.offsets` (`[0, N, 2N]`).

## Proving the *dynamics*, not just conservation

The trapezoidal rule conserves a quadratic invariant of **any** linear block, even a
frequency-wrong one, so energy conservation alone says nothing about the physics. To check the
*frequency* we do a small modal analysis: the generalized eigenproblem
$K\varphi=\omega^2 M\varphi$ gives the fundamental bending mode $(\omega_1,\varphi_1)$. Released from
that mode at rest, the exact solution is $u(t)=\varphi_1\cos(\omega_1 t)$, so the tip must trace a
clean cosine: a direct check that the augmented $[u,v]$ block reproduces $M\ddot u + Ku = 0$ at the
right speed. As a bonus $\omega_1$ matches Euler–Bernoulli beam theory
$\omega_1\approx(1.875/L)^2\sqrt{EI/\rho A}$.

That eigenproblem is stated the way every other problem here is: a term list, plus the mass form on
`mass=`. `fem.eigs` needs a **steady, source-less** bilinear form, so the stiffness is reused on its own
(without the $\rho\,u_{tt}$ term) with the same clamped root:

```python
K = jno.fem([stiffness, u(xl, yl) - (0.0, 0.0)])
mass = rho * dot(u.bind(x=x, y=y), v.bind(x=x, y=y))
M = jno.fem([mass])
w2, modes = K.eigs(mass=[mass], k=1)
omega1 = float(np.sqrt(np.asarray(w2).ravel()[0]))
phi1 = np.asarray(modes)[:, 0]
phi1 = phi1 / np.abs(phi1).max()  # unit maximum displacement
```

The clamped DOFs are eliminated by the solver, so $\varphi_1$ comes back already satisfying the
essential BC on the same DOF layout as the transient state, with no free/constrained index bookkeeping.
The eigenvalues are **differentiable**, so $\omega_1$ can itself be an objective: tune a thickness to hit
a target frequency, or invert for a stiffness from a measured spectrum. Pass `precond=` for preconditioned
LOBPCG on meshes too large to densify, or `sigma=` to target interior modes.

The vibration itself is one call, starting the march from $[\varphi_1;0]$ in place of the initial
conditions; the per-step solves use the sparse-direct `lu` slot (the default matrix-free Krylov solve is
far too slow on the soft bending system at this mesh size):

```python
traj = np.asarray(fem.solve(x0=np.concatenate([phi1, np.zeros(N)]), linear=jno.solve.lu()).eval())
```

!!! warning "Soft modes need float64"
    The fundamental bending mode of a slender beam is *soft*: its modal stiffness is orders of
    magnitude below $\lVert K\rVert$, so float32 assembly round-off shifts $\omega_1$ by a few
    percent (the beam rings at the wrong speed while energy is still conserved: a silent error). The
    script enables `jax_enable_x64` up front; `jno.fem` also **warns** when a second-order-time form
    is assembled without it.

## Result

The mesh has size $0.1$ (16 100 degrees of freedom in the state $[u;v]$); the run takes about two
minutes, most of it the eigenproblem.

```
ringing cantilever: dofs=16100  omega1=0.4962  Euler-Bernoulli=0.5015  ratio=0.989
  tip vs phi1 cos(omega1 t): rel L2 = 0.0024   energy drift = 0.0000   clamped-root max |u| = 1.46e-10
```

The tip rings as the exact modal cosine $\varphi_1\cos(\omega_1 t)$ to rel-$L^2\approx2\times10^{-3}$
over two periods, the discrete energy (kinetic plus strain) is conserved to the printed digits, the clamped
root stays fixed to $10^{-10}$, and the FEM fundamental frequency matches beam theory to about 1%.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/elastodynamics_cantilever_2d.py:code"
    ```
