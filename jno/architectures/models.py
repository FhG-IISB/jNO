"""
Neural Network Wrapping Module
==============================

Provides ``nn.wrap()`` for integrating arbitrary Equinox / Flax modules into the
jno training pipeline, plus helpers ``parameter()`` and ``set_default_rng_seed()``.

Architecture factories (``mlp``, ``fno2d``, ``deeponet``, …) have moved to the
``foundax`` package.  Use ``jno.nn.wrap(foundax.mlp(...))`` instead of the former
``jno.nn.mlp(...)`` shorthand.
"""

from typing import Any, Union, overload

import equinox as eqx
import jax
import jax.numpy as jnp

from ..trace import Model, ModelCall, TunableModule
from ..tuner import ArchSpace
from ..utils.config import get_seed
from .common import _default_float_dtype
from .linear import Linear

_DEFAULT_NN_KEY: jax.Array | None = None


def set_default_rng_seed(seed: int | None) -> None:
    """Set (or clear) the default PRNG seed used by jno.nn factories."""
    global _DEFAULT_NN_KEY
    if seed is None:
        _DEFAULT_NN_KEY = None
    else:
        _DEFAULT_NN_KEY = jax.random.PRNGKey(int(seed))


def _resolve_key(key: jax.Array | None):
    """Resolve optional key; fall back to seeded global default if available."""
    global _DEFAULT_NN_KEY
    if key is not None:
        return key

    if _DEFAULT_NN_KEY is None:
        seed = get_seed()
        if seed is None:
            seed = 21  # make this consistent with jno.core
        _DEFAULT_NN_KEY = jax.random.PRNGKey(int(seed))

    if _DEFAULT_NN_KEY is None:
        raise ValueError(
            "No PRNG key provided. Pass key=... explicitly, or set [jno].seed "
            "and call jno.setup(...) before creating models."
        )

    _DEFAULT_NN_KEY, key_out = jax.random.split(_DEFAULT_NN_KEY)
    return key_out


def _space_family(sym):
    """The element family of a FEM symbol, as the non-nodal assembler names it."""
    sp = str(getattr(sym, "space", "") or "Lagrange")
    return {"P0": "DG", "LAGRANGE": "Lagrange", "DG": "DG"}.get(sp.upper(), sp.upper())


def _space_field_dofs(sym):
    """``(n_dofs, per-DOF shape)`` of a symbol whose field parameter lives on its own element space (anything
    but P0 and P1 Lagrange, which keep their cell / vertex layouts), else ``None``."""
    fam, k = _space_family(sym), int(getattr(sym, "order", 1))
    if str(getattr(sym, "space", "")).upper() == "P0" or (fam == "Lagrange" and k == 1):
        return None
    import numpy as _np

    from ..utils.solver.fem_dofmap import build_dofmap

    dom = sym._domain
    cd = dom.mesh.cells_dict
    kind = "tetra" if "tetra" in cd else "triangle" if "triangle" in cd else None
    if kind is None:
        raise NotImplementedError(
            f"jno.np.parameter(<{fam} symbol, order={k}>): a field on the {fam} space needs a simplex (triangle / "
            "tetrahedron) mesh; on a line, quadrilateral or hexahedral mesh use a P1 (order=1) or P0 symbol."
        )
    cells = _np.asarray(cd[kind])
    n = int(build_dofmap(cells, fam, k, n_verts=int(dom.mesh.points.shape[0])).n_dofs)
    vs = tuple(int(s) for s in (getattr(sym, "value_shape", ()) or ()))
    return n, (vs if fam in ("Lagrange", "DG") else ())


def parameter(shape: tuple, *, key: jax.Array | None = None, name: str | None = None) -> ModelCall:
    """
    Create a trainable parameter tensor.

    Useful for learning scalar or tensor constants during optimization,
    such as PDE coefficients or normalization factors.

    Given a FEM symbol instead of a shape, the parameter is a FIELD on that symbol's space: a P0 symbol gives
    one value per cell, a P1 Lagrange symbol one per mesh vertex (times its value_shape), and any other element
    space (N1E / N2E / RT of any degree, Lagrange P_k with k >= 2, DG) one value per DOF of that space, in jNO's
    global DOF order -- for N1E degree 1 the circulation along each edge from its lower to its higher vertex
    id. The assembler evaluates such a field with its space's own basis and Piola map, so
    ``jno.np.parameter(e)`` with ``e`` an N1E symbol is a vector field with a tangential trace, as a solved
    N1E field would be.

    Args:
        shape: Shape of the parameter tensor, or a FEM symbol (a field parameter, see above).
        key: Optional JAX PRNG key used as default when calling
            ``.initialize(<jax initializer>)`` later.
        name: Optional readable label. Omit it and each parameter gets a unique id-based
            name automatically (so several unnamed parameters never collide); set it here or
            via ``.name("k1")`` only when you want a readable label in logs / the FEM solver.

    Returns:
        ModelCall: A scalar/tensor parameter expression that can be optimized by jno.

    Example:
        >>> key = jax.random.PRNGKey(0)
        >>> # Learnable diffusion coefficient
        >>> D = parameter((1,), key=key).initialize(jax.nn.initializers.ones)

        >>> # Learnable 2D tensor
        >>> K = parameter((3, 3), key=key)
    """

    # Field parameter: pass a FEM symbol (``u`` from ``d.unknown()``, ``phi = u.test()``)
    # instead of a shape tuple to get a **P1 nodal coefficient field** sized to that
    # symbol's FE space (one trainable value per mesh node). The symbol carries its
    # owning domain (see ``variational_symbols``), so the size is known up front.
    fem_field = None
    fem_field_key = None
    fem_field_domain = None
    # A first-order `d.unknown()` field is a valued nodal field that stands for its trial symbol: size the
    # parameter by that symbol, as for any other field.
    unknown_symbol = getattr(getattr(shape, "model", None), "__dict__", {}).get("_unknown_symbol")
    if unknown_symbol is not None:
        shape = unknown_symbol
    if hasattr(shape, "field_key") and getattr(shape, "_domain", None) is not None:
        sym = shape
        mesh = getattr(sym._domain, "built_mesh", None)
        if mesh is None:
            raise ValueError("jno.np.parameter(<symbol>): the symbol's domain has no mesh yet.")
        if str(getattr(sym, "space", "") or "").upper() == "P0":
            # A **P0 symbol gives one value per ELEMENT**, not per node. This is the density
            # variable of density-based topology optimisation (Bendsoe & Sigmund, *Topology
            # Optimization*, Springer 2004; Jung, Yun & Kim, *Computers & Structures* **331**
            # (2026) 108403, eq. 12), where the design lives on elements and a nodal field would
            # both mis-size the parameter and smear the design across element boundaries.
            # `sym.order` does NOT distinguish it -- a P0 symbol reports order 1 -- so the space
            # is the discriminator, and without this branch a P0 symbol silently produced a
            # node-sized parameter.
            # `_cells_topo`, not `_cells_p1`: a P0 design lives on the mesh's volume cells whatever
            # their shape, and a quadrilateral or hexahedral mesh has no simplex block to count.
            shape = (int(sym._domain._cells_topo()[0].shape[0]),)
            fem_field = "cell"
        elif _space_field_dofs(sym) is not None:
            # Any OTHER finite-element space (N1E / N2E / RT of any degree, Lagrange P_k with k >= 2, DG):
            # one value per DOF of that space, in jNO's global DOF order (for degree-1 N1E: the circulation
            # along each edge from its lower to its higher vertex id, the edges in `build_edge_topology`
            # order). The assembler evaluates it with the space's own basis and Piola map. A Lagrange vector
            # symbol carries value_shape values per DOF; an H(curl)/H(div) one carries one (the basis is the
            # vector). Before this branch an N1E symbol fell through to the P1 one and was silently sized
            # (and evaluated) as a per-vertex vector field.
            n_dofs, per_dof = _space_field_dofs(sym)
            shape = (n_dofs,) + per_dof
            fem_field = "space"
        else:
            # A vector/tensor symbol (``domain.unknown(value_shape=(2,))``) carries that many values per
            # node; it used to be sized as a scalar field, silently, whatever value_shape it was given.
            shape = (int(mesh.points.shape[0]),) + tuple(int(s) for s in (getattr(sym, "value_shape", ()) or ()))
            fem_field = "node"
        fem_field_key = getattr(sym, "field_key", None)
        fem_field_domain = sym._domain  # so the regularizer can recover the FE space

    class _Parameter(eqx.Module):
        value: jnp.ndarray

        def __call__(self):
            return self.value

    # dtype follows JAX's own x64 flag -- jNO must not leak float32 into an x64 run. A hardcoded
    # float32 here silently ROUNDED the unknown on every residual evaluation of a strong-form
    # solve (``jno.fdm`` injects the DOF vector into this module and casts to its dtype), which
    # made the operator non-linear at the 6e-8 level: the forward Krylov solve stalled near 1e-5
    # while its recursive residual claimed 1e-10, and the ADJOINT BiCGStab broke down outright
    # (measured 5.5e26 relative residual, a gradient wrong by 20 orders). Per-model precision
    # stays the ``.dtype()`` control; the data default belongs to JAX.
    model = nn.wrap(_Parameter(value=jnp.zeros(shape, dtype=_default_float_dtype())), name=name or "")
    # Metadata used by the FEM-time lowering route to distinguish trainable
    # physical coefficients from ordinary neural-network ModelCall nodes.
    model._is_parameter = True
    # Naming is optional: when no name is given, fall back to a unique id-based name so that
    # several unnamed parameters never collide on a shared default (the FEM assembler keys runtime
    # parameters by this name). Pass name=... or call .name(...) for a readable label.
    model._parameter_name = str(name) if name is not None else f"parameter_{model.layer_id}"
    # A nodal field coefficient is re-assembled (parameter inside the integrand,
    # interpolated to quad points), not factored into a constant basis.
    model._fem_field = fem_field
    # ("space" fields) the element the values belong to: (family, degree, value_shape)
    model._fem_space = (
        (_space_family(sym), int(getattr(sym, "order", 1)), tuple(getattr(sym, "value_shape", ()) or ()))
        if fem_field == "space"
        else None
    )
    model._fem_field_key = fem_field_key
    model._fem_field_domain = fem_field_domain

    model._initializer_key = _resolve_key(key)
    # Mark this Model so .posterior_samples unwraps the single-leaf wrapper
    # into the plain array a user expects from `.parameter()` semantics.
    model._is_jno_scalar_parameter = True
    return model()


class nn:
    """
    Neural network wrapping class for integrating modules into the jno pipeline.

    Use ``nn.wrap(module)`` (or the shorthand ``nn(module)``) to wrap an
    Equinox, Flax Linen, or Flax NNX module into a ``Model`` that works with
    ``jno.core``.

    Architecture factories have moved to the ``foundax`` package::

        import foundax
        model = jno.nn.wrap(foundax.mlp(2, hidden_dims=64, key=key))
    """

    # docstring-from: jno.architectures.models.nn.wrap
    def __new__(cls, module=None, space=None, name: str = "", weight_path: str = None):
        """Wrap a module for use in the jno pipeline.

        This is the primary method for integrating custom architectures into
        the jno framework. It handles both standard wrapping and architecture
        search scenarios.

        Args:
            module: An ``eqx.Module`` instance (for standard use), a legacy
                Flax ``nn.Module``, or a class (for architecture search).
            space: Optional ``ArchSpace`` for hyperparameter tuning. When
                provided, ``module`` must be a class, not an instance.
            name: Optional display name.
            weight_path: Optional path to pretrained weights.

        Returns:
            Model: Standard wrapped module (when space=None).
            TunableModule: Tunable module for architecture search (when space provided).

        Raises:
            ValueError: If ``space`` is provided but ``module`` is an instance.

        Example:
            >>> # Wrap a custom equinox module
            >>> import foundax
            >>> model = nn.wrap(foundax.mlp(2, output_dim=1, key=jax.random.PRNGKey(0)))
        """
        # ``jno.nn(module, ...)`` is ``jno.nn.wrap(module, ...)``; ``jno.nn()`` with nothing still makes an instance.
        if module is None and space is None and not name and weight_path is None:
            return super().__new__(cls)
        return cls.wrap(module, space=space, name=name, weight_path=weight_path)

    @staticmethod
    def linear(in_features: int, out_features: int, use_bias: bool = True, *, key: Any = None):
        """A batched linear layer, :class:`jno.architectures.linear.Linear` (``(..., in) -> (..., out)``).

        Args:
            in_features: input size.
            out_features: output size.
            use_bias: add a learned bias.
            key: PRNG key; ``None`` draws one from jNO's global seed.

        Returns:
            Linear: the layer (wrap it with ``jno.nn(...)`` to use it in a trace).
        """
        return Linear(in_features, out_features, use_bias, key=_resolve_key(key))

    @staticmethod
    def _resolve_key(key):
        return _resolve_key(key)

    # =========================================================================
    # Core Wrapping Methods
    # =========================================================================

    @overload
    @classmethod
    def wrap(cls, module, space: None = ..., name: str = ..., weight_path: str = ...) -> "Model": ...
    @overload
    @classmethod
    def wrap(cls, module, space: "ArchSpace", name: str = ..., weight_path: str = ...) -> "TunableModule": ...

    @classmethod
    def wrap(
        cls, module: Any, space: "ArchSpace" = None, name: str = "", weight_path: str = None
    ) -> Union["Model", "TunableModule"]:
        """
        Wrap a module for use in the jno pipeline.

        This is the primary method for integrating custom architectures into
        the jno framework. It handles both standard wrapping and architecture
        search scenarios.

        Args:
            module: An ``eqx.Module`` instance (for standard use), a legacy
                Flax ``nn.Module``, or a class (for architecture search).
            space: Optional ``ArchSpace`` for hyperparameter tuning. When
                provided, ``module`` must be a class, not an instance.
            name: Optional display name.
            weight_path: Optional path to pretrained weights.

        Returns:
            Model: Standard wrapped module (when space=None).
            TunableModule: Tunable module for architecture search (when space provided).

        Raises:
            ValueError: If ``space`` is provided but ``module`` is an instance.

        Example:
            >>> # Wrap a custom equinox module
            >>> import foundax
            >>> model = nn.wrap(foundax.mlp(2, output_dim=1, key=jax.random.PRNGKey(0)))
        """
        if space is not None:
            if isinstance(module, type):
                return TunableModule(module_cls=module, space=space)
            else:
                raise ValueError(
                    "When space= is provided, module must be a CLASS (not instance). "
                    "Use: pnp.nn.wrap(MLP, space=space) not pnp.nn.wrap(MLP(), space=space)"
                )
        else:
            if not isinstance(module, eqx.Module):
                raise TypeError(
                    f"nn.wrap() expects an eqx.Module instance, got {type(module).__name__}. "
                    f"Flax modules are no longer supported at runtime. "
                    f"Use the Equinox version of your model (e.g. foundax provides *_eqx variants)."
                )
            return Model(module, name, weight_path)
