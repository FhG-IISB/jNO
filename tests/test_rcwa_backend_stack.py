"""Tests for ``jno._rcwa.stack``: chunked layers, the S-matrix sweep and the
plane-wave solve, plus readouts.

Anchors (always run): analytic Fresnel/Airy slabs (normal + oblique TE/TM),
energy conservation, chunk-invariance, uniform-collapse exactness, jit reuse,
native-JVP gradients vs finite differences, re-solve across wavelength, order
indexing and the loud interior-fields failure. Independent libraries enter only
through tests/test_rcwa_reference.py (stored torcwa/fmmax numbers).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jno._rcwa import fields
from jno._rcwa.stack import StateStack

# -----------------------------------------------------------------------------
# Shared helpers and fixtures.
# -----------------------------------------------------------------------------


def _airy_oblique(n1, n2, n3, d, k0, kt, te=True):
    """Exact oblique Airy transmission (power) through a uniform slab."""
    kz1 = np.sqrt(n1**2 * k0**2 - kt**2 + 0j)
    kz2 = np.sqrt(n2**2 * k0**2 - kt**2 + 0j)
    kz3 = np.sqrt(n3**2 * k0**2 - kt**2 + 0j)

    def yfunc(n, kz, te_):
        return kz / k0 if te_ else n**2 * k0 / kz

    y1, y2, y3 = yfunc(n1, kz1, te), yfunc(n2, kz2, te), yfunc(n3, kz3, te)
    r12 = (y1 - y2) / (y1 + y2)
    r23 = (y2 - y3) / (y2 + y3)
    t12 = (2 * y1) / (y1 + y2)
    t23 = (2 * y2) / (y2 + y3)
    r21 = -r12
    ph = np.exp(1j * kz2 * d)
    t = t12 * t23 * ph / (1 - r21 * r23 * ph**2)
    power_ratio = float(np.real(kz3) / np.real(kz1)) if (np.real(kz1) > 0 and np.real(kz3) > 0) else 0.0
    return float(np.real(t * np.conj(t))) * max(power_ratio, 0.0)


def _airy_normal(n1, n2, n3, d, k0):
    """Exact normal-incidence Airy (power) for three media."""
    kz = n2 * k0
    r12 = (n1 - n2) / (n1 + n2)
    r23 = (n2 - n3) / (n2 + n3)
    ph = np.exp(2j * kz * d)
    t12 = 2 * n1 / (n1 + n2)
    t23 = 2 * n2 / (n2 + n3)
    t = t12 * t23 * np.exp(1j * kz * d) / (1 + r12 * r23 * ph)
    return float(np.real(t * np.conj(t)) * n3 / n1)


def _disk_grid(grid=64, eps=11.0, r=0.3, period=0.6):
    x = (np.arange(grid) + 0.5) / grid
    xx, yy = np.meshgrid(x, x, indexing="ij")
    inside = (xx - 0.5) ** 2 + (yy - 0.5) ** 2 < r**2
    return np.where(inside, eps, 1.0).astype(np.float32)


PERIOD = (0.55, 0.55)
SLAB = [(0.5, 4.0)]


@pytest.fixture(scope="module")
def slab_stack():
    return StateStack(1.0, PERIOD, 1.0, 1.0, [(0.5, jnp.asarray([[4.0]]))], orders=60)


# -----------------------------------------------------------------------------
# Anchors: analytic slabs.
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("h", [0.2, 0.5])
def test_slab_matches_airy_normal(h, slab_stack):
    st = StateStack(1.0, PERIOD, 1.0, 1.0, [(h, jnp.asarray([[4.0]]))], orders=60)
    res = st.solve(validate=False)
    expected = _airy_normal(1.0, 2.0, 1.0, h, 2 * np.pi)
    assert abs(float(res.T) - expected) / expected < 2e-5


@pytest.mark.parametrize("te", [True, False])
def test_slab_matches_airy_oblique(te):
    kin = (1.0, 0.5)
    if te:
        pol = (-kin[1], kin[0])  # TE (s-pol): E perpendicular to k_t
    else:
        pol = (kin[0], kin[1])  # TM (p-pol): E in the plane of incidence
    st = StateStack(
        1.0,
        PERIOD,
        1.0,
        1.0,
        [(0.4, jnp.asarray([[4.0]]))],
        orders=60,
        k_in=kin,
    )
    res = st.solve(polarization=pol, validate=False)
    expected = _airy_oblique(1.0, 2.0, 1.0, 0.4, 2 * np.pi, np.hypot(*kin), te=te)
    assert abs(float(res.T) - expected) / expected < 2e-5


def test_fresnel_half_space_reflection():
    """Air | eps_sub half-space (thin-slab Airy limit) gives the Fresnel R."""
    n_sub = np.sqrt(6.0)
    k0 = 2 * np.pi
    # Airy of a vanishingly thin eps=6 slab between air and the eps=6 substrate
    # collapses to the single-interface Fresnel reflection at the air|6 step.
    expected_r = abs((1 - n_sub) / (1 + n_sub)) ** 2
    st = StateStack(1.0, PERIOD, 1.0, 6.0, [(1e-9, jnp.asarray([[6.0]]))], orders=60)
    res = st.solve(validate=False)
    assert abs(float(res.R) - expected_r) < 2e-5
    # cross-check against the general Airy power formula at that thinness
    expected = _airy_normal(1.0, n_sub, n_sub, 1e-9, k0)
    assert abs(float(res.T) - expected) < 2e-5


def test_energy_conservation_lossless_slab(slab_stack):
    res = slab_stack.solve(validate=False)
    assert float(res.T + res.R) <= 1.0 + 5e-3
    assert float(res.T) == pytest.approx(1.0, abs=2e-5)  # quarter-wave peak


def test_energy_conservation_lossless_disk():
    dg = _disk_grid(40)
    st = StateStack(
        1.0,
        (0.6, 0.6),
        1.0,
        1.0,
        [(0.35, jnp.asarray(dg))],
        orders=80,
        formulation="JONES_DIRECT_FOURIER",
    )
    res = st.solve(validate=False)
    assert float(res.T + res.R) <= 1.0 + 5e-3


_VECTOR_SCHEMES = (
    "JONES_DIRECT",
    "JONES",
    "NORMAL",
    "POL",
    "JONES_DIRECT_FOURIER",
    "JONES_FOURIER",
    "NORMAL_FOURIER",
    "POL_FOURIER",
)


@pytest.mark.parametrize("formulation", _VECTOR_SCHEMES)
def test_every_vector_formulation_conserves_energy_on_a_lossless_layer(formulation):
    """A lossless patterned layer conserves energy to roundoff at a low truncation, for every vector rule
    (issue 32bd7f2: the product ``Delta [[P]]`` of the normal-vector rule is not Hermitian; at 49 orders an
    off-centre eps-4 disk at oblique incidence missed T + R = 1 by up to 3e-3, an eps-12 disk by 3e-2)."""
    x = (np.arange(64) + 0.5) / 64 - 0.5
    gx, gy = np.meshgrid(x, x, indexing="ij")
    grid = np.where((gx - 0.12) ** 2 + (gy + 0.07) ** 2 < 0.22**2, 4.0, 1.0) + 0j
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        st = StateStack(1.3, (1.0, 1.0), 1.0, 2.25, [(0.5, jnp.asarray(grid))], orders=49, k_in=(0.9, 0.4),
                        formulation=formulation, dtype=jnp.complex128)
        res = st.solve(polarization="x", validate=False)
        assert abs(float(res.T + res.R) - 1.0) < 1e-12
    finally:
        jax.config.update("jax_enable_x64", prev)


# -----------------------------------------------------------------------------
# Anchors: chunk invariance and uniform collapse.
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("chunks", [1, 8, 64])
def test_chunk_invariance_uniform_slab(chunks):
    """Same-material sub-slabs: the chunk count is numerically inert. In complex128 to
    roundoff; in complex64 every count stays within 3e-5 of the complex128 answer (the
    measured floor of the doubled S-matrix is 7e-6 at 64 chunks, 1e-6 at 8)."""

    def T(dtype, chunks):
        st = StateStack(1.0, PERIOD, 1.0, 1.0, [(0.5, jnp.asarray([[4.0]]))], orders=60, chunk_override=chunks, dtype=dtype)
        return float(st.solve(validate=False).T)

    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        exact = T(jnp.complex128, None)
        assert abs(T(jnp.complex128, [chunks]) - exact) < 1e-12
    finally:
        jax.config.update("jax_enable_x64", prev)
    assert abs(T(jnp.complex64, [chunks]) - exact) < 3e-5


@pytest.mark.parametrize(
    "layers, orders, bound",
    [
        ([(3.07, [[4.0]])], 60, 1e-5),
        ([(0.2, [[2.1]]), (1.0, "disk"), (2.0, [[3.5]])], 121, 4e-5),
    ],
    ids=["thick-slab", "mixed-stack"],
)
def test_complex64_thick_layers_stay_near_float32_roundoff(layers, orders, bound):
    """Thick films are built from up to hundreds of doubled chunks. The doublings carry ``t - I``, so a
    chunk's small transmission correction keeps its relative precision and the complex64 error stays near
    float32 roundoff of the films' total phase (issue f6c73bf). Measured |T(c64) - T(c128)|: 2.7e-5 and
    1.1e-4 while the doublings carried ``t``; 5.5e-7 and 2.7e-6 now."""
    dg = _disk_grid(64)
    stack = [(d, jnp.asarray(dg if e == "disk" else e)) for d, e in layers]

    def T(dtype):
        st = StateStack(1.0, (0.6, 0.6), 1.0, 2.25, stack, orders=orders, k_in=(0.2, 0.1), formulation="FFT", dtype=dtype)
        return float(st.solve(validate=False).T)

    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        assert abs(T(jnp.complex64) - T(jnp.complex128)) < bound
    finally:
        jax.config.update("jax_enable_x64", prev)


@pytest.mark.parametrize("chunks", [8, 64])
def test_chunk_invariance_thick_lossy_slab(chunks):
    """2.4 lambda of lossy material stays chunk-invariant (the recursion's point)."""
    st = StateStack(
        1.0,
        (0.6, 0.6),
        1.0,
        1.0,
        [(2.4, jnp.asarray([[2.0 + 0.5j]]))],
        orders=60,
        chunk_override=[chunks],
    )
    ref = StateStack(1.0, (0.6, 0.6), 1.0, 1.0, [(2.4, jnp.asarray([[2.0 + 0.5j]]))], orders=60)
    assert abs(float(st.solve(validate=False).T) - float(ref.solve(validate=False).T)) < 1e-6


def test_uniform_collapse_exactness():
    """scalar == (1,1) grid == (64,64) constant grid (all three solve paths)."""
    base = StateStack(1.0, PERIOD, 1.0, 1.0, [(0.4, 4.0)], orders=60)
    scalar_res = base.solve(validate=False)
    grid11 = StateStack(1.0, PERIOD, 1.0, 1.0, [(0.4, jnp.asarray([[4.0]]))], orders=60)
    grid64 = StateStack(
        1.0,
        PERIOD,
        1.0,
        1.0,
        [(0.4, jnp.full((64, 64), 4.0, jnp.complex64))],
        orders=60,
    )
    t11 = float(grid11.solve(validate=False).T)
    t64 = float(grid64.solve(validate=False).T)
    t0 = float(scalar_res.T)
    assert abs(t11 - t0) < 1e-5
    assert abs(t64 - t0) < 1e-5


def test_fft_and_jones_formulations_agree_on_uniform():
    """On a uniform layer the analytic shortcut is formulation-independent."""
    res_fft = StateStack(
        1.0,
        PERIOD,
        1.0,
        1.0,
        [(0.4, jnp.asarray([[4.0]]))],
        orders=60,
        formulation="FFT",
    ).solve(validate=False)
    res_jones = StateStack(
        1.0,
        PERIOD,
        1.0,
        1.0,
        [(0.4, jnp.asarray([[4.0]]))],
        orders=60,
        formulation="JONES_DIRECT_FOURIER",
    ).solve(validate=False)
    assert abs(float(res_fft.T) - float(res_jones.T)) < 1e-7


def test_mixed_stack_uniform_patterned_uniform():
    """A stack of uniform+patterned+uniform layers solves (guard bookkeeping
    is indexed by layer position; regression for the T13 audit fix)."""
    dg = jnp.asarray(_disk_grid(32))
    st = StateStack(
        1.0,
        (0.6, 0.6),
        1.0,
        1.0,
        [(0.2, jnp.asarray([[2.5]])), (0.3, dg), (0.1, jnp.asarray([[1.5]]))],
        orders=40,
    )
    res = st.solve(validate=False)
    assert jnp.isfinite(res.T)
    assert jnp.isfinite(res.R)
    # Lossless stack: energy conserved within the house tolerance.
    assert float(res.T + res.R) <= 1.0 + 5e-3
    # Re-solve across wavelength also works on a mixed stack.
    r2 = st.solve(wavelength=1.3, validate=False)
    assert jnp.isfinite(r2.T)
    assert abs(float(r2.T) - float(res.T)) > 1e-4


# -----------------------------------------------------------------------------
# Anchors: jit, gradients, re-solve, guards.
# -----------------------------------------------------------------------------


def test_jit_compiles_and_reuses(slab_stack):
    """The compiled core is reused: two solves run the same executable (bit-equal)."""
    jax.clear_caches()
    st = StateStack(1.0, PERIOD, 1.0, 1.0, [(0.5, jnp.asarray([[4.0]]))], orders=60)
    r1 = st.solve(validate=False)  # compiles the jitted core on first call
    r2 = st.solve(validate=False)  # cached executable
    # Bit-equal: the same jitted core produced both results (CPU deterministic).
    assert float(r1.T) == float(r2.T)


def test_grad_uniform_slab_matches_fd(slab_stack):
    """Native JVP of T w.r.t. eps vs central finite differences (rel ~1e-2)."""
    st = StateStack(1.0, PERIOD, 1.0, 1.0, [(0.2, jnp.asarray([[4.0]]))], orders=60)

    def T(e):
        return st.solve(eps_grids=[jnp.asarray([[e]])], validate=False).T

    eps0 = jnp.asarray(3.7 + 0.0j)
    grad = jax.grad(lambda e: T(e).real)(eps0)
    h = 1e-3
    fd = (float(T(3.7 + h).real) - float(T(3.7 - h).real)) / (2 * h)
    assert abs(float(grad.real) - fd) / abs(fd) < 5e-2


def test_grad_patterned_jones_matches_fd():
    """JVP flows through Toeplitz + tangent field + recursion for a disk cell."""
    dg = _disk_grid(32)
    st = StateStack(
        1.0,
        (0.6, 0.6),
        1.0,
        1.0,
        [(0.35, jnp.asarray(dg))],
        orders=40,
        formulation="JONES_DIRECT_FOURIER",
    )
    e0 = jnp.asarray(dg, jnp.float32)

    def T(e):
        return st.solve(eps_grids=[e], validate=False).T.real

    grad = jax.grad(T)(e0)
    # pick a cell on the disk edge where the gradient is representative
    mask = (dg > 5.0).astype(int)
    edge = np.argwhere(np.abs(mask - np.roll(mask, 1, axis=0)) > 0)
    i, j = tuple(int(v) for v in edge[len(edge) // 2])
    h = 0.25
    fd = (float(T(e0.at[i, j].add(h))) - float(T(e0.at[i, j].subtract(h)))) / (2 * h)
    denom = max(abs(fd), 1e-8)
    assert abs(float(grad[i, j]) - fd) / denom < 0.2


def test_resolve_across_wavelength():
    st = StateStack(1.0, PERIOD, 1.0, 1.0, [(0.5, jnp.asarray([[4.0]]))], orders=60)
    r1 = st.solve(validate=False)
    r2 = st.solve(wavelength=1.3, validate=False)
    assert jnp.isfinite(r2.T)
    assert abs(float(r1.T) - float(r2.T)) > 1e-4  # genuinely different answers


def test_order_index(slab_stack):
    i0 = slab_stack.order_index(0, 0)
    assert slab_stack.expansion.basis_coefficients[i0].tolist() == [0, 0]
    with pytest.raises(ValueError, match="outside"):
        slab_stack.order_index(10**4, 0)
    # order readout: only the (0,0) order carries flux at this period
    res = slab_stack.solve(validate=False)
    assert res.flux_trn[i0] == pytest.approx(sum(res.flux_trn), rel=1e-5)


def test_interior_fields_reconstruct_boundary_state(slab_stack):
    """Stage-2d interior reconstruction: per-plane amplitudes recover the boundary
    state, and the tangential fields are continuous across the interfaces (the last
    superstrate plane and the first film plane share z, so their (ex, ey) must agree;
    the film top is the interface state u_inc + u_ref exactly, since A(0) = I)."""
    st = slab_stack
    st.solve(validate=False)
    znums, _z = fields.layer_z_sampling([1.0, 0.5, 1.0], 40.0)
    planes = fields.field_planes([1.0, 0.5, 1.0], znums, ["sup", 0, "sub"])
    ex, ey, ez, hx, hy, hz = fields.interior_field_amplitudes(
        st, planes, st._prototype, 1.0, (0.0, 0.0), (1.0, 0.0), 1.0, 1.0
    )
    n = st.num_terms
    assert ex.shape == (len(planes), n)
    assert ey.shape == (len(planes), n)
    assert ez.shape == (len(planes), n)
    # tangential E continuity at the superstrate/film interface: the superstrate's end
    # plane (offset 0) is the same z as the film's first plane (zeta 0), and both
    # evaluate the interface state u_inc + u_ref -- (ex, ey) must agree.
    sup_end, film_start = znums[0] - 1, znums[0]
    assert float(jnp.max(jnp.abs(ex[film_start] - ex[sup_end]))) < 1e-5
    assert float(jnp.max(jnp.abs(ey[film_start] - ey[sup_end]))) < 1e-5
    # and at the substrate interface: film end == substrate start
    sub_start, film_end = znums[0] + znums[1], znums[0] + znums[1] - 1
    assert float(jnp.max(jnp.abs(ex[sub_start] - ex[film_end]))) < 1e-5
    assert float(jnp.max(jnp.abs(ey[sub_start] - ey[film_end]))) < 1e-5
    # the interior probe is finite everywhere (stable propagation, no standalone growth)
    assert bool(jnp.all(jnp.isfinite(ex)) and jnp.all(jnp.isfinite(ez)))


def test_shape_and_polarization_guards():
    st = StateStack(1.0, PERIOD, 1.0, 1.0, [(0.5, jnp.asarray([[4.0]]))], orders=60)
    with pytest.raises(ValueError, match="does not match"):
        st.solve(eps_grids=[jnp.ones((8, 8), jnp.complex64)], validate=False)
    with pytest.raises(ValueError, match="polarization"):
        st.solve(polarization="z", validate=False)
    with pytest.raises(ValueError, match="positive"):
        StateStack(1.0, PERIOD, 1.0, 1.0, [(-0.5, jnp.asarray([[4.0]]))], orders=60)


# -----------------------------------------------------------------------------
# G1 review-gate guards: never-silent (NaN/inf, chunk cliff, lengths, counting).
# -----------------------------------------------------------------------------


def test_energy_guard_raises_on_nonfinite(monkeypatch):
    """A NaN/inf efficiency must raise loudly, not pass the T+R/T<0 comparisons
    (``nan > 1 + tol`` and ``nan < 0`` are both False, so a c64 blowup that
    overflows to nan would otherwise slip straight through)."""
    from jno._rcwa import stack as smod

    st = smod.StateStack(1.0, PERIOD, 1.0, 1.0, [(0.5, jnp.asarray([[4.0]]))], orders=60)
    real_cls = smod._Result

    class _NanResult(real_cls):
        @classmethod
        def from_tuple(cls, vals):
            r = real_cls.from_tuple(vals)
            r.T = jnp.asarray(float("nan"))
            r.R = jnp.asarray(float("nan"))
            return r

    monkeypatch.setattr(smod, "_Result", _NanResult)
    with pytest.raises(ValueError, match="non-finite"):
        st.solve(validate=True)


def test_chunk_cliff_c64_chunks_one_raises_loudly():
    """Prototype task O4 port: a THICK patterned disk forced into ONE sub-slab is the
    conditioning cliff (the chunk transfer grows like exp(rho d)). At complex64 its
    S-matrix is garbage and T+R > 1+5e-3, which the energy guard must reject loudly.

    The layer is 4 thick, where the one-chunk complex64 transfer overflows to NaN on
    every core layout tried, so the guard's verdict is deterministic. Thinner, the
    garbage is chaotic: at 0.35 and 0.7 T+R landed above 1 in one process and below 1
    in another (thread layout changes the rounding), and the T+R > 1 guard cannot see
    a loss (git-bug 27c02c4); chunking at build is what keeps real solves away."""
    from jno._rcwa import stack as smod

    dg = _disk_grid(64)
    st = smod.StateStack(
        1.0,
        (0.6, 0.6),
        1.0,
        1.0,
        [(4.0, jnp.asarray(dg))],
        orders=80,
        chunk_override=[1],
    )
    auto_chunks = smod.StateStack(1.0, (0.6, 0.6), 1.0, 1.0, [(4.0, jnp.asarray(dg))], orders=80)._chunks[0]
    assert auto_chunks > 1, "the auto chunking must actually chunk this thick layer"
    with pytest.raises(ValueError, match="energy guard|non-finite|negative"):
        st.solve(validate=True)


def test_chunk_cliff_c128_chunks_one_matches_auto():
    """Prototype task O4 port: at complex128 the same-material chunk split is exact
    -- chunks=1 must equal the auto chunk count (the recursion stays conditioned;
    the formulas never need the guard)."""
    dg = _disk_grid(64)

    def T_at(chunks):
        jax.config.update("jax_enable_x64", True)
        try:
            st = StateStack(
                1.0,
                (0.6, 0.6),
                1.0,
                1.0,
                [(0.35, jnp.asarray(dg))],
                orders=80,
                chunk_override=chunks,
                dtype=jnp.complex128,
            )
            return float(st.solve(validate=False).T)
        finally:
            jax.config.update("jax_enable_x64", False)

    t_auto = T_at(None)
    t_one = T_at([1])
    assert abs(t_one - t_auto) <= 1e-6 * max(1.0, abs(t_auto))


def test_solve_eps_grids_length_guard():
    """A short eps_grids list silently truncates the stack (missing bottom layers,
    wrong T/R); a long list crashed with an unhelpful IndexError -- both must raise
    loudly, mirroring the chunk_override length guard."""
    st = StateStack(1.0, PERIOD, 1.0, 1.0, [(0.5, jnp.asarray([[4.0]]))], orders=60)
    with pytest.raises(ValueError, match="eps_grids has 0 entries"):
        st.solve(eps_grids=[], validate=False)
    with pytest.raises(ValueError, match="eps_grids has 3 entries"):
        st.solve(
            eps_grids=[jnp.asarray([[4.0]]), jnp.asarray([[4.0]]), jnp.asarray([[4.0]])],
            validate=False,
        )


def test_patterned_solve_count_counts_traces_only():
    """count_patterned_solves counts *traces* (one per patterned layer per trace):
    the eager validate pre-run must not double-count a cold solve (2x), and a warm
    repeat solve must re-trace nothing."""
    from jno._rcwa.stack import count_patterned_solves

    dg = jnp.asarray(_disk_grid(24))
    st = StateStack(1.0, (0.6, 0.6), 1.0, 1.0, [(0.3, dg)], orders=40)
    _, n1 = count_patterned_solves(lambda: st.solve())  # default validate=True
    assert n1 == 1, f"one patterned layer -> exactly one traced solve, got {n1}"
    _, n2 = count_patterned_solves(lambda: st.solve())  # warm: compiled core reused
    assert n2 == 0, f"a warm repeat solve must re-trace nothing, got {n2}"


def test_bad_formulation_name_raises_loud():
    """A bogus formulation name is a user error: loud ValueError listing the valid
    names, never a bare KeyError."""
    with pytest.raises(ValueError, match="unknown formulation"):
        StateStack(
            1.0,
            PERIOD,
            1.0,
            1.0,
            [(0.5, jnp.asarray([[4.0]]))],
            orders=60,
            formulation="NOT_A_REAL_SCHEME",
        )


# -----------------------------------------------------------------------------
# Stage 2a: anisotropic (5-/10-component) layers and the uniform fast path.
# -----------------------------------------------------------------------------


def test_uniform_aniso_fast_path_is_not_a_patterned_solve():
    """Uniform-aniso layers take the analytic per-order fast path, never the
    patterned expm -- the counting oracle must stay frozen (these are the
    fmmax-uniform-analog solves, not patterned eigensolves)."""
    from jno._rcwa.stack import count_patterned_solves

    st = StateStack(1.0, PERIOD, 1.0, 1.0, [(0.3, (8.0, 0.0, 0.0, 4.0, 6.0))], orders=41, formulation="FFT")
    _, n = count_patterned_solves(lambda: st.solve())
    assert n == 0


def test_uniform_aniso_mu_one_reduces_to_iso_fast_path():
    """A 10-comp layer with mu=I reduces EXACTLY to the 5-comp anisotropic one."""
    comps5 = (6.0, 0.0, 0.0, 4.0, 5.0)
    comps10 = comps5 + (1.0, 0.0, 0.0, 1.0, 1.0)
    st5 = StateStack(1.0, PERIOD, 1.0, 1.0, [(0.3, comps5)], orders=41, formulation="FFT")
    st10 = StateStack(1.0, PERIOD, 1.0, 1.0, [(0.3, comps10)], orders=41, formulation="FFT")
    r5, r10 = st5.solve(validate=False), st10.solve(validate=False)
    assert abs(float(r5.T) - float(r10.T)) < 1e-9
    assert abs(float(r5.R) - float(r10.R)) < 1e-9


def test_uniform_aniso_conserves_energy_lossless():
    """A lossless anisotropic slab conserves energy (T + R == 1): to roundoff in complex128,
    and within the complex64 floor (measured 3e-7 to 7e-6 on this and similar slabs, on every
    S-matrix path tried) in complex64."""
    layers = [(0.3, (8.0, 0.0, 0.0, 4.0, 6.0))]
    res = StateStack(1.0, PERIOD, 1.0, 1.0, layers, orders=41, formulation="FFT").solve(validate=False)
    assert abs(float(res.T) + float(res.R) - 1.0) < 1e-5
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        res = StateStack(1.0, PERIOD, 1.0, 1.0, layers, orders=41, formulation="FFT", dtype=jnp.complex128).solve(
            validate=False
        )
        assert abs(float(res.T) + float(res.R) - 1.0) < 1e-12
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_uniform_aniso_is_differentiable_in_eps():
    """The fast path is differentiable in traced tensor components: jit+grad
    through the per-order transfer (native JVP, no eig)."""
    st = StateStack(1.0, PERIOD, 1.0, 1.0, [(0.3, (8.0, 0.0, 0.0, 4.0, 6.0))], orders=41, formulation="FFT")

    def T(epsxx):
        # Per-solve traced constant grid -- the backend's per-solve uniform
        # dispatch sees (1,1) and takes the analytic path, which must carry
        # the derivative through the traced components.
        return st.solve(eps_grids=[(epsxx, 0.0, 0.0, 4.0, 6.0)], validate=False).T

    fn = jax.jit(T)
    g0 = float(fn(8.0))
    grad = float(jax.grad(lambda e: jnp.real(fn(e)))(8.0))
    h = 1e-3
    fd = (float(fn(8.0 + h)) - float(fn(8.0 - h))) / (2 * h)
    assert jnp.isfinite(grad) and abs(grad) > 1e-6
    assert jnp.isfinite(g0)
    assert abs(grad - fd) / max(abs(fd), 1e-30) < 5e-2


def test_uniform_aniso_mismatched_components_raise_loudly():
    """A tuple material of the wrong length is rejected loudly at build."""
    with pytest.raises(ValueError, match="5.*eps|10.*eps"):
        StateStack(1.0, PERIOD, 1.0, 1.0, [(0.3, (1.0, 2.0, 3.0))], orders=41)
    with pytest.raises(ValueError, match="5.*eps|10.*eps"):
        StateStack(1.0, PERIOD, 1.0, 1.0, [(0.3, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0))], orders=41)


def test_uniform_aniso_singular_tensor_raises_loudly():
    """A zero-zz / singular transverse tensor is a loud guard at build, never a
    silent inf/NaN shot through the solve (never-silent house rule)."""
    with pytest.raises(ValueError, match="zero ε_zz|inverse-rule"):
        StateStack(1.0, PERIOD, 1.0, 1.0, [(0.3, (6.0, 0.0, 0.0, 4.0, 0.0))], orders=41)
    # singular transverse 2x2: eps_xx*eps_yy - eps_xy*eps_yx == 0
    with pytest.raises(ValueError, match="singular transverse"):
        StateStack(1.0, PERIOD, 1.0, 1.0, [(0.3, (4.0, 8.0, 2.0, 4.0, 6.0))], orders=41)
    # negative-definite diagonal (unphysical gain medium)
    with pytest.raises(ValueError, match="non-positive-definite"):
        StateStack(1.0, PERIOD, 1.0, 1.0, [(0.3, (-4.0, 0.0, 0.0, -4.0, 6.0))], orders=41)


def test_aniso_doublings_indexed_per_layer_position():
    """``_uniform_doublings`` holds one entry per LAYER POSITION (0 for a non-aniso
    layer), so the traced consumer's absolute-layer read is safe. Regression for
    the gate-2 blocker (iss_mwwg9iydi654q6): appending only per-aniso-layer
    crashed iso-above-aniso stacks with IndexError (and, with two aniso films,
    silently handed the first the SECOND's static count)."""
    comps_a = (8.0, 0.0, 0.0, 4.0, 6.0)
    comps_b = (14.0, 0.0, 0.0, 9.0, 0.5)  # a small eps_zz: a larger per-order block norm, so a larger count
    st = StateStack(
        1.0,
        PERIOD,
        1.0,
        1.0,
        [(0.2, jnp.asarray([[4.0]])), (0.3, comps_a), (0.4, comps_b)],
        orders=41,
        formulation="FFT",
    )
    assert len(st._uniform_doublings) == 3  # one per layer position
    assert st._uniform_doublings[0] == 0  # the iso film carries None/zero
    # Each aniso film receives ITS OWN build-time count (= its single-layer count):
    # pre-fix, position 1 silently held comps_b's count (0) under the same layout.
    single_a = StateStack(1.0, PERIOD, 1.0, 1.0, [(0.3, comps_a)], orders=41, formulation="FFT")
    single_b = StateStack(1.0, PERIOD, 1.0, 1.0, [(0.4, comps_b)], orders=41, formulation="FFT")
    assert st._uniform_doublings[1] == single_a._uniform_doublings[0]
    assert st._uniform_doublings[2] == single_b._uniform_doublings[0]
    assert st._uniform_doublings[1] != st._uniform_doublings[2]  # genuinely different counts


def test_iso_film_above_aniso_films_solves_and_conserves():
    """iso-above-aniso (the bread-and-butter multilayer) and iso-above-TWO-aniso
    stacks solve without the pre-fix IndexError and stay chunk-invariant --
    a silently-swapped squaring count would break the invariance for the
    high-norm film. Regression for iss_mwwg9iydi654q6."""
    comps_a = (8.0, 0.0, 0.0, 4.0, 6.0)
    comps_b = (14.0, 0.0, 0.0, 9.0, 5.0)

    def solve(layers, chunks=None):
        st = StateStack(
            1.0,
            PERIOD,
            1.0,
            1.0,
            layers,
            orders=41,
            formulation="FFT",
            chunk_override=chunks,
        )
        return st.solve(validate=False)

    base = [(0.2, jnp.asarray([[4.0]])), (0.3, comps_a)]
    res = solve(base)
    # lossless mixed stack conserves energy (the uniform-aniso path is exact; c64 floor)
    assert abs(float(res.T + res.R) - 1.0) < 1e-5
    assert jnp.isfinite(res.T) and jnp.isfinite(res.R)
    # chunk-invariance across the mixed stack (uniform layers: inert chunk count)
    res2 = solve(base, chunks=[2, 3])
    assert abs(float(res2.T) - float(res.T)) < 1e-5
    # iso above TWO aniso films
    res3 = solve(base + [(0.05, comps_b)])
    assert jnp.isfinite(res3.T)
    assert abs(float(res3.T + res3.R) - 1.0) < 1e-5
    res4 = solve(base + [(0.05, comps_b)], chunks=[2, 3, 2])
    assert abs(float(res4.T) - float(res3.T)) < 1e-5


def test_a_complex64_stack_under_x64_keeps_its_precision():
    """complex128 component grids in a complex64 stack with jax_enable_x64 on: the grids are cast to the stack's
    dtype and everything downstream, the tangent field included, stays complex64 (the old tangent field was
    promoted to complex128 by the float64 lattice vectors, which a precision guard then had to reject). The
    result agrees with the complex128 stack to the complex64 floor."""
    from jno._rcwa import basis, matrices

    _x64_prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        rng = np.random.default_rng(0)
        n = 8
        comps = tuple((1.0 + rng.uniform(0, 0.5, (n, n))).astype(np.complex128) for _ in range(5))
        lv = basis.LatticeVectors(u=jnp.asarray([PERIOD[0], 0.0]), v=jnp.asarray([0.0, PERIOD[1]]))
        ex = basis.generate_expansion(lv, 9)
        tx, ty = matrices.tangent_field_for(
            matrices.Formulation.JONES_DIRECT_FOURIER, jnp.asarray(comps[0], jnp.complex64), ex, lv
        )
        assert tx.dtype == ty.dtype == jnp.complex64
        t = {}
        for dt in (jnp.complex64, jnp.complex128):
            st = StateStack(1.0, PERIOD, 1.0, 1.0, [(0.3, comps)], orders=9, formulation="JONES_DIRECT_FOURIER", dtype=dt)
            t[dt] = float(st.solve(validate=False).T)
        assert abs(t[jnp.complex64] - t[jnp.complex128]) < 1e-5
    finally:
        jax.config.update("jax_enable_x64", _x64_prev)
