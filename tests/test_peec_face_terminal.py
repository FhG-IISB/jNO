"""A PEEC port written on a named face of a box conductor ("left", "right", ...).

The faces of a box domain carry their names everywhere else in jNO, so a port ``v(*a) - v(*b)`` written on
``d.variable("left")`` and ``d.variable("right")`` must select the outermost layer of lattice cells on those
faces: the same nodes, and the same resistance, as tags that pick that layer by coordinate.
"""

import jax
import numpy as np
import pytest

import jno

MM, P = 1e-3, 0.8e-3


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _busbar(names, tag=False):
    d = jno.shape.box(0, 0, 0, 24 * MM, 4 * MM, P, size=(P,) * 3).attach(sigma=5.8e7).name("bar").domain()
    if tag:
        d.tag("A", lambda x, y, z: x < 0.9 * MM)
        d.tag("B", lambda x, y, z: x > 23.1 * MM)
    _, v = d.peec_symbols()
    a, b = (d.variable(side, split=True, sample=(2, None))[:3] for side in names)
    return jno.peec([v(*a) - v(*b) - 1.0], freq=0.0)


def test_a_port_on_the_left_and_right_faces_matches_the_tagged_end_layers():
    faces, tagged = _busbar(("left", "right")), _busbar(("A", "B"), tag=True)
    R_faces, R_tagged = float(np.real(faces.solve().R)), float(np.real(tagged.solve().R))
    assert sorted(faces.nodes["left"]) == sorted(tagged.nodes["A"])
    assert sorted(faces.nodes["right"]) == sorted(tagged.nodes["B"])
    np.testing.assert_allclose(R_faces, R_tagged, rtol=1e-12)
    # 24 mm of copper, 4 x 0.8 mm^2, centre to centre of the end cells: 23.2 mm
    assert R_faces == pytest.approx(23.2e-3 / (5.8e7 * 4e-3 * 0.8e-3), rel=1e-6)


def test_a_face_name_selects_one_layer_of_nodes():
    em = _busbar(("front", "back"))
    nodes = np.asarray(em.fil.nodes)
    for name, axis, end in (("front", 1, min), ("back", 1, max)):
        hit = nodes[em.nodes[name], axis]
        assert hit.size > 0
        np.testing.assert_allclose(hit, end(nodes[:, axis]))  # only the outermost layer


def test_a_face_and_a_tag_together_and_an_unknown_name_still_refused():
    d = jno.shape.box(0, 0, 0, 24 * MM, 4 * MM, P, size=(P,) * 3).attach(sigma=5.8e7).name("bar").domain()
    d.tag("pad", lambda x, y, z: x < 0.9 * MM)
    _, v = d.peec_symbols()
    pad, right = (d.variable(t, split=True, sample=(2, None))[:3] for t in ("pad", "right"))
    np.testing.assert_allclose(
        float(np.real(jno.peec([v(*pad) - v(*right) - 1.0], freq=0.0).solve().R)),
        float(np.real(_busbar(("left", "right")).solve().R)),
        rtol=1e-12,
    )
    d.tag("gone", lambda x, y, z: x > 23.1 * MM)
    gone = d.variable("gone", split=True, sample=(2, None))[:3]
    d._tag_predicates.pop("gone")  # a name the domain does not know when the network is built
    with pytest.raises(ValueError, match="neither a region nor a tag"):
        jno.peec([v(*pad) - v(*gone) - 1.0], freq=0.0).solve()
