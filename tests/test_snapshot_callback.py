"""``jno.callbacks.snapshot`` keeps chosen parameters during training; ``jno.callbacks.Callback`` is the public base.

The commonest reason to write a callback is to keep a design every few iterations for an animation. Without a
built-in one, a user had to import the base from an internal module and dig the parameter's leaves out of the
``trainable`` pytree by its layer id.
"""

import jax
import numpy as np
import optax
import pytest

import jno
from jno.utils.adaptive.callbacks import Callback


def _quadratic(n=3, lr=0.1):
    """``sum (x - 2)^2`` by gradient descent from ``x = 0``: after step k, ``x = 2 (1 - (1 - 2 lr)^k)``."""
    d = jno.domain.from_array({"_": np.zeros((1, 1))})
    x = jno.np.parameter((n,), name="x").initialize(jax.nn.initializers.constant(0.0))
    x.optimizer(optax.sgd(lr))
    y = jno.np.parameter((1,), name="y").initialize(jax.nn.initializers.constant(5.0))
    y.optimizer(optax.sgd(0.0))
    loss = jno.fn(lambda v, w: jax.numpy.sum((v - 2.0) ** 2) + 0.0 * w[0], [x, y], name="f")
    return jno.core([loss], domain=d), x, y


def test_the_base_class_is_public():
    assert jno.callbacks.Callback is Callback


def test_snapshot_keeps_each_parameter_every_few_epochs():
    crux, x, y = _quadratic()
    snap = jno.callbacks.snapshot([x, y], every=2)
    crux.solve(7, callbacks=[snap])

    assert snap.epochs == [0, 2, 4, 6]
    assert len(snap.frames) == 4 and all(len(f) == 2 for f in snap.frames)
    for epoch, (xs, ys) in zip(snap.epochs, snap.frames):
        assert xs.shape == (3,) and ys.shape == (1,)
        np.testing.assert_allclose(ys, 5.0)  # a parameter that does not move is still recorded
    # the last frame is the design the solve returns
    np.testing.assert_allclose(snap.frames[-1][0], np.asarray(crux.eval([x])).reshape(-1), rtol=1e-6)
    # and the frames move monotonically towards the optimum
    assert np.all(np.diff([f[0][0] for f in snap.frames]) > 0)


def test_snapshot_takes_one_parameter_alone():
    crux, x, _ = _quadratic()
    snap = jno.callbacks.snapshot(x, every=3)
    crux.solve(4, callbacks=[snap])
    assert snap.epochs == [0, 3] and all(len(f) == 1 for f in snap.frames)


def test_snapshot_refuses_what_is_not_a_parameter():
    with pytest.raises(TypeError, match="parameter"):
        jno.callbacks.snapshot([1.0], every=1)
