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

Scope: host-side, built once from the reference mesh (structure AND values), so it is not differentiable
in the mesh coordinates or the density. Lagrange elements, one vector field.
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


def redistribute_mass(M, T: sp.csr_matrix):
    """``T^T M T`` for a BCOO (or dense) ``M``, returned as BCOO in M's dtype. Host-side, once."""
    import jax.numpy as jnp
    from jax.experimental import sparse as jsparse

    if hasattr(M, "indices"):
        idx = np.asarray(M.indices)
        Ms = sp.csr_matrix((np.asarray(M.data), (idx[:, 0], idx[:, 1])), shape=M.shape)
    else:
        Ms = sp.csr_matrix(np.asarray(M))
    Mr = (T.T @ Ms @ T).tocoo()
    Mr.sum_duplicates()
    Mr = 0.5 * (Mr + Mr.T)  # exact symmetry (the products above are symmetric only to round-off)
    Mr = Mr.tocoo()
    dtype = M.dtype
    ind = jnp.asarray(np.stack([Mr.row, Mr.col], axis=1).astype(np.int32))
    return jsparse.BCOO((jnp.asarray(Mr.data, dtype=dtype), ind), shape=tuple(M.shape))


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


def redistributed_mass(domain, M_all, M_by_tag, vec: int):
    """``(M, N)``: ``M = M_all - sum_t M_t + sum_t T_t^T M_t T_t`` as BCOO, the equation-of-motion mass,
    where ``M_by_tag`` maps each tag to the mass of the inertia terms marked with it; ``N`` (scipy CSC,
    ``n x m``) holds one column per contact node, its unit normal on that node's DOFs -- the directions
    that now carry no inertia. Host-side, once."""
    from ..._fem import _region_node_normals

    pts = np.asarray((getattr(domain, "_fem_native_dof_points_all", None) or [None])[0])
    cells = np.asarray((getattr(domain, "_fem_native_assembly_cells_all", None) or [None])[0])
    order = int((getattr(domain, "_fem_native_field_orders", None) or [1])[0])
    if pts.ndim != 2 or cells.ndim != 2:
        raise RuntimeError("inertia.redistribute(...): the assembly mesh of the field is not available.")
    dim = int(vec)  # DOF points of a 2-D mesh may carry a zero z column
    total = M_all
    cols = []
    for tag, Mt in M_by_tag.items():
        normals = _region_node_normals(domain, pts, cells, order, tag)
        if not normals:
            raise ValueError(
                f"inertia.redistribute({tag!r}): the tag matched no boundary facets on the assembly mesh, so "
                "there is no contact surface to take the inertia off. Check the name and that it tags a boundary."
            )
        T = contact_normal_extrapolation(pts[:, :dim], cells, normals, vec=vec)
        total = _bcoo_add(_bcoo_add(total, Mt, -1.0), redistribute_mass(Mt, T), 1.0)
        cols += [(int(i), np.asarray(nv, float) / np.linalg.norm(nv)) for i, nv in sorted(normals.items())]
    n = int(M_all.shape[0])
    r = np.concatenate([i * dim + np.arange(dim) for i, _ in cols])
    c = np.repeat(np.arange(len(cols)), dim)
    N = sp.csc_matrix((np.concatenate([nv for _, nv in cols]), (r, c)), shape=(n, len(cols)))
    return total, N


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


def _bcoo_add(A, B, s: float):
    """``A + s B`` for two BCOO matrices of one shape (host-side, once)."""
    import jax.numpy as jnp
    from jax.experimental import sparse as jsparse

    def to_sp(X):
        i = np.asarray(X.indices)
        return sp.coo_matrix((np.asarray(X.data), (i[:, 0], i[:, 1])), shape=X.shape)

    C = (to_sp(A) + s * to_sp(B)).tocoo()
    C.sum_duplicates()
    ind = jnp.asarray(np.stack([C.row, C.col], axis=1).astype(np.int32))
    return jsparse.BCOO((jnp.asarray(C.data, dtype=A.dtype), ind), shape=tuple(A.shape))
