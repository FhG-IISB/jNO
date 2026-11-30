"""Closed level-set surfaces of tetrahedral fields, and PLY output for the Blender renders.

`level_surface(points, tets, values, level)` returns the surface of {values >= level} for a P1 field on a
tetrahedral mesh: the interior contour (marching tetrahedra), closed with the part of the mesh boundary
where the field is above the level. The surface is exactly the level set of the piecewise-linear field,
with vertices shared between neighbouring triangles (keyed by mesh edge or node), so smooth shading of
the render does not change the geometry. `cell_to_nodes` averages a per-cell field to the nodes.
`write_ply` and `blender_render` hand a coloured mesh to a Blender render script, named by the
environment variable `BLENDER_RENDER_SCRIPT`.
"""

import os
import subprocess
from pathlib import Path

import numpy as np

BLENDER = os.environ.get("BLENDER", str(Path.home() / ".local/bin/blender"))
RENDER_SCRIPT = Path(os.environ.get("BLENDER_RENDER_SCRIPT", "blender_render.py"))

_TET_FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])  # face i is opposite vertex i


def cell_to_nodes(points, tets, cell_values):
    """Volume-weighted average of a per-cell field at the nodes (a P1 field)."""
    a, b, c, d = (points[tets[:, i]] for i in range(4))
    vol = np.abs(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)) / 6.0
    num = np.bincount(tets.ravel(), np.repeat(vol * cell_values, 4), len(points))
    den = np.bincount(tets.ravel(), np.repeat(vol, 4), len(points))
    return num / np.maximum(den, 1e-300)


def _crossing_key(i, j, n):
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    return n + lo * n + hi  # keys >= n are edge crossings, keys < n are mesh nodes


def _contour_tets(points, tets, s):
    """Triangles (as vertex keys) of the zero contour of s inside each tetrahedron."""
    n = len(points)
    inside = s[tets] > 0
    k = inside.sum(1)
    tris = []
    for count in (1, 3):  # one vertex on its own side: a triangle cutting its three edges
        sel = np.flatnonzero(k == count)
        t, odd_in = tets[sel], inside[sel]
        lone = np.argmax(odd_in if count == 1 else ~odd_in, axis=1)
        others = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])[lone]
        a = t[np.arange(len(t)), lone]
        tris.append(np.stack([_crossing_key(a, t[np.arange(len(t)), others[:, m]], n) for m in range(3)], 1))
    sel = np.flatnonzero(k == 2)  # two and two: a quadrilateral, split into two triangles
    t, ins = tets[sel], inside[sel]
    order = np.argsort(~ins, axis=1, kind="stable")  # the two inside vertices first
    p0, p1, q0, q1 = (t[np.arange(len(t)), order[:, m]] for m in range(4))
    e00, e01, e11, e10 = (_crossing_key(p, q, n) for p, q in ((p0, q0), (p0, q1), (p1, q1), (p1, q0)))
    tris += [np.stack([e00, e01, e11], 1), np.stack([e00, e11, e10], 1)]
    owner = np.concatenate([sel_ for sel_ in (np.flatnonzero(k == 1), np.flatnonzero(k == 3))] + [sel, sel])
    return np.concatenate(tris), owner


def _boundary_faces(points, tets):
    """Faces that belong to one tetrahedron only, oriented away from it."""
    faces = tets[:, _TET_FACES].reshape(-1, 3)
    _, first, count = np.unique(np.sort(faces, 1), axis=0, return_index=True, return_counts=True)
    keep = first[count == 1]
    f, opposite = faces[keep], tets[keep // 4, keep % 4]
    p0 = points[f[:, 0]]
    normal = np.cross(points[f[:, 1]] - p0, points[f[:, 2]] - p0)
    inward = np.einsum("ij,ij->i", normal, points[opposite] - p0) > 0
    f[inward] = f[inward][:, ::-1]
    return f


def _cap(points, faces, s):
    """Pieces of the boundary faces where s >= 0 (marching triangles), as vertex keys."""
    n = len(points)
    inside = s[faces] >= 0
    k = inside.sum(1)
    out = [faces[k == 3]]
    sel = np.flatnonzero(k == 1)
    f, ins = faces[sel], inside[sel]
    i = np.argmax(ins, 1)
    a, b, c = (f[np.arange(len(f)), (i + m) % 3] for m in range(3))  # cyclic: keeps the orientation
    out.append(np.stack([a, _crossing_key(a, b, n), _crossing_key(a, c, n)], 1))
    sel = np.flatnonzero(k == 2)
    f, ins = faces[sel], inside[sel]
    o = np.argmin(ins, 1)  # the one outside vertex
    a, b, c = (f[np.arange(len(f)), (o + m) % 3] for m in range(3))
    ab, ca = _crossing_key(a, b, n), _crossing_key(c, a, n)
    out += [np.stack([ab, b, c], 1), np.stack([ab, c, ca], 1)]
    return np.concatenate(out)


def level_surface(points, tets, values, level=0.5):
    """Closed surface of {values >= level}: vertices (V, 3) and outward-oriented triangles (T, 3)."""
    points, tets, s = np.asarray(points, float), np.asarray(tets), np.asarray(values, float) - level
    s = np.where(s == 0, 1e-12, s)  # no vertex exactly on the level: every crossing is inside an edge
    n = len(points)
    tri_keys, owner = _contour_tets(points, tets, s)
    bfaces = _boundary_faces(points, tets)
    keys = np.concatenate([tri_keys, _cap(points, bfaces, s)])
    uniq, inv = np.unique(keys.ravel(), return_inverse=True)
    node = uniq < n
    i, j = np.divmod(uniq - n, n)
    i, j = np.where(node, uniq, i), np.where(node, uniq, j)
    w = np.where(node, 0.0, s[i] / np.where(node, 1.0, s[i] - s[j]))
    verts = points[i] + w[:, None] * (points[j] - points[i])
    faces = inv.reshape(-1, 3)
    # orient the contour triangles outward: against the gradient of the field in their tetrahedron
    nt = len(tri_keys)
    tt = tets[owner]
    x0 = points[tt[:, 0]]
    J = np.stack([points[tt[:, m]] - x0 for m in (1, 2, 3)], 1)
    ds = np.stack([s[tt[:, m]] - s[tt[:, 0]] for m in (1, 2, 3)], 1)
    grad = np.einsum("tij,tj->ti", np.linalg.pinv(J), ds)  # pinv: flat (degenerate) tetrahedra stay finite
    f = faces[:nt]
    normal = np.cross(verts[f[:, 1]] - verts[f[:, 0]], verts[f[:, 2]] - verts[f[:, 0]])
    flip = np.einsum("ij,ij->i", normal, grad) > 0
    faces[:nt][flip] = faces[:nt][flip][:, ::-1]
    area = np.linalg.norm(
        np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]), axis=1
    )
    return verts, faces[area > 1e-14]


def write_ply(path, verts, faces, colors):
    """Binary PLY with per-vertex RGBA (0-255), the input of the Blender render script."""
    colors = np.broadcast_to(np.asarray(colors, np.uint8), (len(verts), 4))
    head = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n"
        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    vdt = np.dtype([("p", "<f4", 3), ("c", "u1", 4)])
    v = np.empty(len(verts), vdt)
    v["p"], v["c"] = verts, colors
    fdt = np.dtype([("n", "u1"), ("i", "<i4", 3)])
    f = np.empty(len(faces), fdt)
    f["n"], f["i"] = 3, faces
    with open(path, "wb") as fh:
        fh.write(head.encode())
        fh.write(v.tobytes())
        fh.write(f.tobytes())


def blender_render(ply, png, *, cam, target, floor, mode="lit"):
    """Render a PLY (vertex colours) to an RGBA PNG on white with the Blender render script.
    cam, target: (x, y, z) of the camera and the point it looks at; floor: height of the shadow plane."""
    xyz = lambda p: ",".join(f"{float(c):g}" for c in p)
    args = [BLENDER, "-b", "-noaudio", "-P", str(RENDER_SCRIPT), "--", str(Path(ply).resolve()), str(Path(png).resolve())]
    args += [mode, f"cam={xyz(cam)}", f"target={xyz(target)}", f"floor={floor:g}"]
    subprocess.run(args, check=True, capture_output=True)
