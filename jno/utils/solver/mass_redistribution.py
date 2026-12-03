"""A mass matrix with no inertia in the normal direction on a contact surface (``inertia.redistribute(tag)``).

Why. With mass on the contact nodes, the semi-discrete impact problem is ill-posed (Khenous, Laborde &
Renard, *Eur. J. Mech. A/Solids* 27, 2008, §3: a node stopped by the obstacle loses its kinetic energy for
good, so an energy-conserving scheme makes it oscillate instead). Nitsche contact makes the semi-discrete
problem well-posed, but a Crank-Nicolson march -- jNO's `u.tt` trapezoidal rule -- still oscillates in the
contact stress and gains energy at impacts; zeroing the contact-node mass removes most of that (Chouly,
Hild & Renard, *ESAIM M2AN* 49, 2015, part 2, §4.1.2.4).

What. KLR §4.1 ask for a modified mass ``M_r`` with (7) zero rows and columns for the contact-normal DOFs,
and (8) the total mass, centre of gravity and inertia moments of ``M``. They build it as the Frobenius-
closest matrix with M's pattern; that matrix is not positive semidefinite in general (with the affine
moments as the constraints it had two negative eigenvalues on a P1 disk), and a negative mass makes the
march unstable. Here instead

    M_r = T^T M T,

a velocity discretised differently from the displacement, the frame of Renard's singular dynamic method
(*J. Comput. Appl. Math.* 234, 2010). ``T`` is the identity except at the contact nodes, where it replaces
the normal component of the velocity by an extrapolation from nearby non-contact nodes that is exact for
affine fields. Hence, by construction:

* ``M_r`` is symmetric positive semidefinite (a congruence of ``M``), with kernel = the contact-normal DOFs;
* every affine velocity field (translations, rotations, stretches) keeps its kinetic energy exactly, so the
  total mass, centre of gravity and inertia tensor are conserved per component -- stronger than KLR's (8),
  whose test vectors only move along the diagonal direction ``(1, ..., 1)``;
* the change is confined to the cells within reach of the extrapolation, and vanishes with h.

The extrapolation weights are the minimum-norm ones reproducing ``1`` and ``x`` from the non-contact
nodes of the contact node's 1-ring, widened ring by ring until those span an affine frame (a P1 corner node
whose 1-ring is all contact nodes reads its 2-ring). Nearest neighbours first, because moving the mass
further degrades the solution (Dabaghi, Krejci, Petrov, Pousin & Renard, arXiv:1601.00778, §4).

How. ``T`` is fixed (it depends on the mesh only), so ``M_r`` is LINEAR in the values of ``M``: the plan
(:func:`redistribution_plan`) is one sparse map, built once on the host, from the assembled mass values to
the redistributed ones, applied on the device. A density that is a runtime or trainable parameter is
re-assembled each step and mapped again, differentiably; a coupled form maps the marked field's block.

Scope: ``T`` is built on the host from the reference mesh, so the mass is not differentiable in the mesh
coordinates (a ``u.tt`` form refuses coordinate parameters anyway). Lagrange elements; the marked field is a
displacement vector with one component per space direction.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import scipy.sparse as sp


def _node_adjacency(cells: np.ndarray, n_nodes: int) -> sp.csr_matrix:
    """Nodes sharing a cell (pattern only)."""
    cells = np.asarray(cells, dtype=np.int64)
    rows = np.repeat(np.arange(cells.shape[0]), cells.shape[1])
    C = sp.csr_matrix((np.ones(rows.size), (rows, cells.reshape(-1))), shape=(cells.shape[0], n_nodes))
    A = (C.T @ C).tocsr()
    A.data[:] = 1.0
    return A


def contact_normal_extrapolation(points, cells, normals: Dict[int, np.ndarray], *, vec: int, max_rings: int = 8):
    """``T`` (scipy CSR, ``n vec x n vec``, node-major DOFs) with ``M_r = T^T M T`` as described above.

    ``normals``: contact node -> unit outward normal (the keys ARE the contact nodes). Raises when a contact
    node's neighbourhood holds no affine frame of non-contact nodes within ``max_rings`` rings -- a body
    that is all contact surface has nothing to extrapolate from.
    """
    points = np.asarray(points, dtype=float)
    n_nodes, dim = points.shape
    vec = int(vec)
    if vec != dim:
        raise ValueError(
            f"inertia.redistribute(...): the field has {vec} components per node on a {dim}-D mesh; a contact "
            "normal acts on a displacement VECTOR with one component per space direction."
        )
    contact = np.fromiter(normals.keys(), dtype=np.int64)
    is_c = np.zeros(n_nodes, dtype=bool)
    is_c[contact] = True
    A = _node_adjacency(cells, n_nodes)

    rows, cols, vals = [np.arange(n_nodes * vec)], [np.arange(n_nodes * vec)], [np.ones(n_nodes * vec)]
    for i in contact:
        n_ = np.asarray(normals[int(i)], dtype=float)
        n_ = n_ / np.linalg.norm(n_)
        ring = np.zeros(n_nodes)
        ring[i] = 1.0
        for _ in range(max_rings):
            ring = A @ ring
            nb = np.flatnonzero((ring > 0) & ~is_c)
            V = np.vstack([np.ones(nb.size), points[nb].T])  # (dim + 1, m): reproduce 1 and x
            if nb.size >= dim + 1 and np.linalg.matrix_rank(V) == dim + 1:
                break
        else:
            raise ValueError(
                f"inertia.redistribute(...): contact node {int(i)} at {points[i].tolist()} has no affine frame of "
                f"non-contact nodes within {max_rings} rings, so its normal velocity cannot be extrapolated. "
                "The tagged contact face covers (nearly) the whole body; tag only the part that can touch."
            )
        w = V.T @ np.linalg.solve(V @ V.T, np.concatenate([[1.0], points[i]]))
        nn = np.outer(n_, n_)
        # v_i <- (I - n n^T) v_i + n n^T sum_k w_k v_k   (tangential part kept, normal part extrapolated)
        a, b = np.meshgrid(np.arange(vec), np.arange(vec), indexing="ij")
        rows.append((i * vec + a).ravel())
        cols.append((i * vec + b).ravel())
        vals.append(-nn.ravel())
        for wk, k in zip(w, nb):
            rows.append((i * vec + a).ravel())
            cols.append((k * vec + b).ravel())
            vals.append(wk * nn.ravel())
    T = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_nodes * vec, n_nodes * vec)
    )
    T.eliminate_zeros()
    return T


def redistribution_tags(expr) -> list:
    """The tags of every ``.redistribute(tag)`` marker inside ``expr`` (in walk order, repeats kept)."""
    from ...trace import FunctionCall, _mass_redistribution
    from .solver_helper import iter_children

    out, seen = [], set()

    def walk(n):
        if id(n) in seen:
            return
        seen.add(id(n))
        if isinstance(n, FunctionCall) and n.fn is _mass_redistribution:
            out.append(n.kwargs["tag"])
        for ch in iter_children(n) or ():
            walk(ch)

    walk(expr)
    return out


def check_markers(terms) -> None:
    """Refuse a ``.redistribute(tag)`` that would be silently ignored: on a term without ``u.tt``."""
    from ...trace import FunctionCall, _mass_redistribution
    from .solver_helper import iter_children
    from .solver_helper import max_temporal_derivative_order as _mto

    def walk(n, seen):
        if id(n) in seen:
            return
        seen.add(id(n))
        if isinstance(n, FunctionCall) and n.fn is _mass_redistribution:
            if _mto(n.args[0]) < 2:
                raise ValueError(
                    f".redistribute({n.kwargs['tag']!r}) on a term with no second time derivative: it modifies "
                    "the mass of an INERTIA term, `rho * inner(u.tt, v)`, and a steady, first-order or spatial "
                    "term has none. Put it on the inertia term of a `u.tt` form."
                )
        for ch in iter_children(n) or ():
            walk(ch, seen)

    seen: set = set()
    for t in terms:
        walk(t, seen)


def _embed(T_f: sp.csr_matrix, lo: int, n: int) -> sp.csr_matrix:
    """``T_f`` (one field's ``m x m`` block) placed at DOFs ``lo:lo+m`` of an ``n x n`` identity."""
    m = T_f.shape[0]
    C = T_f.tocoo()
    keep = np.r_[0:lo, lo + m : n]
    rows = np.concatenate([C.row + lo, keep])
    cols = np.concatenate([C.col + lo, keep])
    vals = np.concatenate([C.data, np.ones(keep.size)])
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))


def _congruence_entries(idx: np.ndarray, T: sp.csr_matrix):
    """``(a, b, k, w)``: entry ``k = (i, j)`` of a matrix with pattern ``idx`` contributes ``w M_k`` to
    ``(T^T M T)_{ab}``, ``w = T_ia T_jb``, split in two halves on ``(a, b)`` and ``(b, a)`` so the result is
    exactly symmetric (the two triple products differ in summation order only)."""
    i, j = idx[:, 0].astype(np.int64), idx[:, 1].astype(np.int64)
    ptr, ind, dat = T.indptr, T.indices, T.data
    ci, cj = ptr[i + 1] - ptr[i], ptr[j + 1] - ptr[j]
    # expand every entry over the row of T at i, then over the row of T at j
    k1 = np.repeat(np.arange(idx.shape[0]), ci)
    p1 = ptr[i[k1]] + (np.arange(k1.size) - np.repeat(np.cumsum(ci) - ci, ci))
    c2 = cj[k1]
    k2 = np.repeat(np.arange(k1.size), c2)
    p2 = ptr[j[k1[k2]]] + (np.arange(k2.size) - np.repeat(np.cumsum(c2) - c2, c2))
    a, b, k = ind[p1[k2]], ind[p2], k1[k2]
    w = 0.5 * dat[p1[k2]] * dat[p2]
    return np.concatenate([a, b]), np.concatenate([b, a]), np.concatenate([k, k]), np.concatenate([w, w])


class RedistributionPlan:
    """``M = M_all - sum_t M_t + sum_t T_t^T M_t T_t`` from the assembled ``M_all`` and ``M_t``, on the device.

    Built once on the host from the inputs' sparsity (their index arrays, positionally); applied as one fixed
    sparse matrix to their concatenated values, so it is differentiable in them and costs one SpMV. ``M_by_tag``
    maps each redistributed contact tag ``t`` to its assembled boundary-element mass ``M_t`` (BCOO), ``T_by_tag``
    maps each tag to its host congruence operator ``T_t`` (scipy CSC), and ``N`` (scipy CSC, ``n x m``) holds one
    column per contact node, its unit normal on that node's DOFs -- the directions that now carry no inertia."""

    def __init__(self, M_all, M_by_tag: dict, T_by_tag: dict, N):
        import jax.numpy as jnp
        from jax.experimental import sparse as jsparse

        n = int(M_all.shape[0])
        self.shape, self.N, self.tags = (n, n), N, list(M_by_tag)
        self._idx = [np.asarray(M_all.indices)] + [np.asarray(M_by_tag[t].indices) for t in self.tags]
        rows, cols, ks, ws = (
            [self._idx[0][:, 0]],
            [self._idx[0][:, 1]],
            [np.arange(len(self._idx[0]))],
            [np.ones(len(self._idx[0]))],
        )
        off = len(self._idx[0])
        for t, idx in zip(self.tags, self._idx[1:]):
            a, b, k, w = _congruence_entries(idx, T_by_tag[t])
            rows += [idx[:, 0], a]
            cols += [idx[:, 1], b]
            ks += [off + np.arange(len(idx)), off + k]
            ws += [-np.ones(len(idx)), w]
            off += len(idx)
        rows, cols = np.concatenate(rows).astype(np.int64), np.concatenate(cols).astype(np.int64)
        key, out = np.unique(rows * n + cols, return_inverse=True)
        S = sp.csr_matrix((np.concatenate(ws), (out, np.concatenate(ks))), shape=(key.size, off))
        S.sum_duplicates()
        S.eliminate_zeros()  # where T is the identity, -M_t + T^T M_t T cancels exactly
        live = np.flatnonzero(np.diff(S.indptr))  # output entries that some input reaches
        S = S[live]
        key = key[live]
        So = S.tocoo()
        self._S = jsparse.BCOO(
            (jnp.asarray(So.data), jnp.asarray(np.stack([So.row, So.col], 1).astype(np.int32))), shape=S.shape
        )
        self._out_idx = jnp.asarray(np.stack([key // n, key % n], 1).astype(np.int32))
        self._checked = False

    def __call__(self, M_all, M_by_tag: dict):
        import jax
        import jax.numpy as jnp
        from jax.experimental import sparse as jsparse

        mats = [M_all] + [M_by_tag[t] for t in self.tags]
        if not self._checked:
            # The map is positional in each input's values: an input assembled with another entry order would be
            # mapped wrongly without any error, so the order is checked, once, wherever it is concrete.
            for X, ref in zip(mats, self._idx):
                if not isinstance(X.indices, jax.core.Tracer) and not np.array_equal(np.asarray(X.indices), ref):
                    raise RuntimeError(
                        "inertia.redistribute(...): the mass was re-assembled with a different sparsity layout than "
                        "the one its redistribution was built for."
                    )
            self._checked = True
        data = jnp.concatenate([jnp.asarray(X.data).reshape(-1) for X in mats])
        dtype = mats[0].data.dtype
        return jsparse.BCOO(((self._S @ data).astype(dtype), self._out_idx), shape=self.shape)


def redistribution_plan(domain, M_all, M_by_tag: dict, field_of_tag: dict) -> RedistributionPlan:
    """The :class:`RedistributionPlan` of a ``u.tt`` form. ``field_of_tag`` maps each tag to the marked
    inertia terms' field: ``(field index, first DOF, DOF stop)`` in the (possibly coupled) system."""
    from ..._fem import _region_node_normals

    pts_all = getattr(domain, "_fem_native_dof_points_all", None)
    cells_all = getattr(domain, "_fem_native_assembly_cells_all", None)
    orders = getattr(domain, "_fem_native_field_orders", None) or [1]
    if pts_all is None or cells_all is None:
        raise RuntimeError("inertia.redistribute(...): the assembly mesh of the field is not available.")
    n = int(M_all.shape[0])
    T_by_tag, cols = {}, []
    for tag in M_by_tag:
        fi, lo, hi = field_of_tag[tag]
        pts, cells, order = np.asarray(pts_all[fi]), np.asarray(cells_all[fi]), int(orders[fi])
        vec = (hi - lo) // pts.shape[0]
        normals = _region_node_normals(domain, pts, cells, order, tag)
        if not normals:
            raise ValueError(
                f"inertia.redistribute({tag!r}): the tag matched no boundary facets on the assembly mesh, so "
                "there is no contact surface to take the inertia off. Check the name and that it tags a boundary."
            )
        T_by_tag[tag] = _embed(contact_normal_extrapolation(pts[:, :vec], cells, normals, vec=vec), lo, n)
        cols += [
            (lo + int(i) * vec + np.arange(vec), np.asarray(nv, float)[:vec] / np.linalg.norm(nv))
            for i, nv in sorted(normals.items())
        ]
    r = np.concatenate([d for d, _ in cols])
    c = np.repeat(np.arange(len(cols)), [len(d) for d, _ in cols])
    N = sp.csc_matrix((np.concatenate([nv for _, nv in cols]), (r, c)), shape=(n, len(cols)))
    return RedistributionPlan(M_all, M_by_tag, T_by_tag, N)


def check_consistent_start(N, r_dyn, scale: float) -> None:
    """Raise when the massless contact-normal rows of the equation of motion do not hold at t0.

    Without inertia those rows are algebraic (``K u + C v - F = 0`` there), and the trapezoidal rule
    enforces them only as the average over a step: a start that violates them by ``e`` is followed by
    ``-e, +e, ...`` at every later step, a contact-normal displacement that flips sign each step."""
    res = np.asarray(N.T @ np.asarray(r_dyn).reshape(-1))
    if res.size and np.abs(res).max() > 1e-9 * max(float(scale), 1e-300):
        raise ValueError(
            "inertia.redistribute(...): the contact-normal DOFs carry no inertia, so their rows of the equation "
            f"of motion are algebraic, and at t0 they are violated by up to {np.abs(res).max():.3e} (load scale "
            f"{scale:.3e}). The trapezoidal rule would then flip that error's sign every step. Start from a state "
            "in equilibrium on the contact face: no body or surface load acting on the contact nodes at t0, or "
            "an initial displacement that balances it there."
        )
