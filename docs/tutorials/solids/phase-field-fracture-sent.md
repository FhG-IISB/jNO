# Phase-field fracture of a notched specimen (SENT)

<span class="tutorial-tag">FEM</span> [:material-download: `phase_field_fracture_sent.py`](phase_field_fracture_sent.py){ .tutorial-download download="phase_field_fracture_sent.py" }

A notched specimen is pulled until it breaks. Damage grows at the notch tip while the load rises, then a crack runs
across the specimen and cuts it through. Everything is part of one `jno.fem` problem: the coupled system, the
irreversible history, the bound on the damage, the alternating solver and the adaptive load path are each a term in
the list or a slot on `fem.solve`.

![The damage field of a notched square specimen pulled at its top edge, in bone from white (intact) to black (broken), on the deformed shape (displacement times 20, undeformed outline in grey). The slit opens, damage grows from its tip, and at the end of the load path a band runs across the specimen to the right edge and the specimen is cut through.](phase_field_fracture_sent.gif)

The damage at each step of a uniform load path, on the deformed shape (displacement ×20).

## The problem

The second-order AT2 phase field with the volumetric/deviatoric split of Amor, Marigo & Maurini (*JMPS* 57, 2009), so
that only the tensile part drives damage and a closed crack still carries compression:

$$\psi^+ = \tfrac12 K \langle \operatorname{tr}\varepsilon\rangle_+^2 + \mu\, \varepsilon_{\text{dev}}\!:\!\varepsilon_{\text{dev}},
\qquad \sigma = \frac{\partial}{\partial\varepsilon}\Big[ g(d)\,\psi^+ + \psi^- \Big],\qquad g(d)=(1-d)^2+\eta,$$

$$\frac{G_c}{\ell}\,d - G_c\ell\,\Delta d = 2(1-d)H,\qquad H=\max_\tau\psi^+,\qquad 0\le d\le1 .$$

The history $H$ (Miehe, Welschinger & Hofacker, *IJNME* 83, 2010) keeps the crack from healing. The grip
displacement is prescribed, because under load control a brittle specimen snaps at the peak.

## The jNO code

The stress is the derivative of the energy, written literally:

```python
e = eps(u)  # bound once: the stress differentiates with respect to this object
dev = e - tr(e) / 2 * jno.np.identity(2)
psi_p = 0.5 * K * pos(tr(e)) ** 2 + mu * ddot(dev, dev)  # tensile: drives damage
psi_m = 0.5 * K * neg(tr(e)) ** 2  # compressive: never degraded
g = (1 - dm) ** 2 + eta  # AT2 degradation
sigma = jno.np.diff(g * psi_p + psi_m, e)  # the stress is the energy derivative
```

The notch is cut out of the geometry, and the mesh is graded towards the crack plane:

```python
plate = jno.shape.rect(0, 0, 1, 1)
slit = jno.shape.rect(-0.01, 0.5 - w_slit, 0.5, 0.5 + w_slit)  # the notch is cut, not painted on
size = lambda x, y, z: np.minimum(h_max, h_min + 0.1 * np.abs(y - 0.5))  # fine along the crack plane
d = (plate - slit).sized(size).domain(tau=(0.0, 1.0, NOUT))  # tau: the load path
```

The rest are terms and slots:

| what | how |
|---|---|
| irreversible history $H=\max_\tau \psi^+$ | `Hs.evolves(maximum(Hs.i(-1), psi_p))` |
| damage is a fraction | `dm.bounds(0.0, 1.0)`, an inequality in the term list |
| the energy is non-convex in $(u,d)$ jointly | `nonlinear=jno.solve.staggered([u, dm])` |
| the load path adapts to the damage | `tau=jno.solve.adaptive(limit=[(dm, 0.5)])` |
| the reaction force | `fem.eval(momentum, u_k)[grip]` |

## Result

3287 nodes, 9861 unknowns, $h_{\min}/\ell=0.17$. The adaptive controller grows the step by 1.5 while the damage changes
by less than its limit: 10 load steps. The damage stays in $[0,1]$, grows monotonically and peaks at the notch tip;
the reaction rises to 0.8936 and softens to 0.5430. Asked for a tighter limit, the controller stops and names the
unstable branch, where the crack runs through, instead of returning a path that never happened. On the uniform path
of the animation the crack has crossed the ligament by step 43 of 61.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/phase_field_fracture_sent.py:code"
    ```
