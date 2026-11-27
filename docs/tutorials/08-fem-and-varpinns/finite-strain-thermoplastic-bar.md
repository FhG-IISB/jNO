# Finite-Strain Thermo-Viscoplastic Bar (plasticity, heat and damage in one term list)

<div class="hero-actions" markdown>
<a class="md-button md-button--primary" href="/jNO/tutorial_examples/08_fem_and_varpinns/finite_strain_thermoplastic_bar.py" download>Download .py</a>
<a class="md-button" href="/jNO/#tutorials">All tutorials</a>
</div>

A notched bar pulled to a 20 % elongation. The metal flows plastically at large strain, its plastic work heats
it, the heat softens it, and a damage field grows where the flow concentrates. The whole model is formulas in
one `jno.fem([...])`, marched over a pseudo-time grid by `fem.solve()`. The only solver settings are a line
search for the per-step Newton and a sparse LU for its linear solves.

## The model

- **Force balance** in the reference configuration, $\int P : \nabla\varphi = 0$ with $P = \tau F^{-T}$.
- **Multiplicative split** $F = F_e F_p$, stored as the inverse plastic metric $C_p^{-1}$. It starts at the
  identity (`cpi.initialize(I)`). The elastic trial is $b_e = F C_p^{-1} F^T$ and
  $\varepsilon_e = \tfrac12 \log b_e$.
- **Return map** in logarithmic strain (Simo 1992), with Voce isotropic hardening, an Armstrong–Frederick back
  stress and Perzyna rate dependence. The plastic multiplier has no closed form, so it is `jno.np.root` of the
  Perzyna residual, solved at every quadrature point. The step it needs is `tau - tau.i(-1)`.
- **Heat** with plastic dissipation, backward Euler on the march.
- **Gradient damage**: a smoothed plastic strain $\bar\alpha - \ell^2\Delta\bar\alpha = \alpha$ drives an
  irreversible damage $D$, which degrades the stress.

```python
dg = root(lambda g: g - gdot0 * dtau * maximum(f(g) / sy0, 0.0) ** m, x0=0.0)   # the multiplier, per point
nd = xi(dg) / nrm(xi(dg))
tau_s = tau_tr - 2 * mu * dg * nd
fem = jno.fem([
    ddot(P, jac(phi, X)),                                                        # force balance
    rho_c * (th - th.i(-1)) / dtau * q + k_th * inner(grad(th, X), grad(q, X), 1)
        - beta * ddot(tau_s, dg * nd) / dtau * q,                                # heat + plastic heating
    ell**2 * inner(grad(ab, X), grad(eta, X), 1) + (ab - al_n) * eta,            # damage smoothing
    cpi.evolves(mm(mm(Fi, expm(2 * eps_e)), tp(Fi))),                            # state updates
    al.evolves(al_n), Xb.evolves(...), D.evolves(D_n),
    ...,                                                                         # grips
])
traj = fem.solve(nonlinear=jno.solve.newton(line_search=True, direct=True), linear=jno.solve.lu())
```

Each load step starts from the linearised response to the grip's increment, which spreads it over the bar;
`fem.solve()` does this for every march with a prescribed value. Newton then needs a line search: a full step
can let far more of the bar yield than the solution does, and Newton wanders from there. At this mesh size a
sparse LU solves each Newton step faster than the default iterative solver.

## What to notice

- Three library pieces carry the model; everything else is algebra on the trace.
  - `jno.np.root` solves the multiplier and gives its implicit derivative, so Newton's tangent is exact.
  - `tau - tau.i(-1)` is the step actually taken, also under an adaptive or explicit schedule.
  - `.initialize` puts $C_p^{-1}$ at the identity.
- The return map is verified separately on a homogeneous cube, against an independent recurrence in principal
  log strains (`tests/test_fem_finite_plasticity.py`). That covers Voce, Armstrong–Frederick, Perzyna on a
  non-uniform schedule, adiabatic heating and the gradient to $\sigma_{y0}$.
- This script checks that plastic flow keeps volume ($\det C_p^{-1} = 1$ at every step), and the march refuses
  any step that does not converge.
- Scope: P2 displacement against volumetric locking (no F-bar); no inertia, no contact; the mesh is coarse, so
  read the fields as qualitative.

## Code

```python
--8<-- "docs/tutorial_examples/08_fem_and_varpinns/finite_strain_thermoplastic_bar.py:code"
```
