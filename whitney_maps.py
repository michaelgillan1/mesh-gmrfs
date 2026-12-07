"""Observation operators for DEC GMRFs on k-cochains, y = A x + eps."""

from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

PAIRS = np.array([[0, 1], [0, 2], [1, 2]])  # local edges of a triangle


def geometry(sc):
    """Per-face quantities from a PyDEC triangle complex."""
    V = np.asarray(sc.vertices, float)
    E = np.asarray(sc[1].simplices, int)  # tail < head
    T = np.asarray(sc[2].simplices, int)

    edge_id = {(a, b): i for i, (a, b) in enumerate(E)}
    u, v = T[:, PAIRS[:, 0]], T[:, PAIRS[:, 1]]
    face_edges = np.vectorize(lambda a, b: edge_id[min(a, b), max(a, b)])(u, v)
    tail = np.where(u < v, PAIRS[:, 0], PAIRS[:, 1])
    head = np.where(u < v, PAIRS[:, 1], PAIRS[:, 0])

    # barycentric coordinates (lambda_1, lambda_2) = pinv @ (p - P0)
    P0 = V[T[:, 0]]
    D = np.stack([V[T[:, 1]] - P0, V[T[:, 2]] - P0], axis=2)
    G = np.einsum('fdi,fdj->fij', D, D)
    pinv = np.linalg.solve(G, D.transpose(0, 2, 1))
    grads = np.concatenate([-pinv.sum(1, keepdims=True), pinv], axis=1)

    geom = SimpleNamespace(V=V, E=E, T=T, n0=len(V), n1=len(E), n2=len(T),
                           face_edges=face_edges, tail=tail, head=head,
                           pinv=pinv, grads=grads,
                           area=0.5 * np.sqrt(np.linalg.det(G)),
                           centroid=V[T].mean(1),
                           tree=cKDTree(V[T].mean(1)))

    if V.shape[1] == 3:
        n = np.cross(D[:, :, 0], D[:, :, 1])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        n_plane = plane_normal(V)
        if n_plane is not None:
            # flat mesh: one consistent normal for every face
            geom.normal = np.tile(n_plane, (len(T), 1))
        else:
            # closed, star-shaped surfaces such as the sphere
            out = np.einsum('fd,fd->f', n, geom.centroid - V.mean(0))
            geom.normal = n * np.sign(out)[:, None]
    return geom


def locate(geom, P, k=16):
    """Containing face and barycentric coordinates of each point."""
    P = np.atleast_2d(P)
    cand = geom.tree.query(P, k=k)[1]
    l12 = np.einsum('mkid,mkd->mki', geom.pinv[cand],
                    P[:, None] - geom.V[geom.T[cand, 0]])
    lam = np.concatenate([1 - l12.sum(-1, keepdims=True), l12], -1)
    best = lam.min(-1).argmax(1)  # most-inside candidate
    m = np.arange(len(P))
    lam = np.clip(lam[m, best], 0, None)
    return cand[m, best], lam / lam.sum(1, keepdims=True)


def selection(idx, ncol, vals=1.0):
    """Mesh-aligned observations: row i observes simplex idx[i] (times vals)."""
    idx = np.atleast_1d(idx)
    vals = np.broadcast_to(vals, idx.shape).astype(float)
    return sp.csr_matrix((vals, (np.arange(len(idx)), idx)),
                         shape=(len(idx), ncol))


def whitney0(geom, P):
    """Point values of a 0-cochain: barycentric interpolation."""
    f, lam = locate(geom, P)
    rows = np.repeat(np.arange(len(f)), 3)
    return sp.csr_matrix((lam.ravel(), (rows, geom.T[f].ravel())),
                         shape=(len(f), geom.n0))


def whitney1(geom, P, frames=None, normals=None):
    """Point vectors of a 1-cochain, as 2 components per point.

    Components are taken in `frames` (M,2,d) if given, else in the plane
    normal to `normals` (M,3), else in the plane of the containing face.
    """
    f, lam = locate(geom, P)
    m = np.arange(len(f))[:, None]
    a, b, g = geom.tail[f], geom.head[f], geom.grads[f]
    w = lam[m, a, None] * g[m, b] - lam[m, b, None] * g[m, a]  # (M,3,d)

    if frames is None:
        if geom.V.shape[1] == 2:
            frames = np.eye(2)
        else:
            frames = tangent_frames(geom.normal[f] if normals is None
                                    else normals)
    frames = np.broadcast_to(frames, (len(f), 2, geom.V.shape[1]))
    vals = np.einsum('mcd,med->mce', frames, w)  # (M,2,3)

    rows = np.repeat(2 * m + np.arange(2), 3, axis=1)  # (M,6)
    cols = np.tile(geom.face_edges[f], 2)
    return sp.csr_matrix((vals.reshape(len(f), 6).ravel(),
                          (rows.ravel(), cols.ravel())),
                         shape=(2 * len(f), geom.n1))


def whitney2(geom, P):
    """Point values of a 2-cochain: the face density x_f / |f|."""
    f, _ = locate(geom, P)
    return selection(f, geom.n2, 1 / geom.area[f])


def sharp_operator(geom):
    """Discrete sharp B: whitney1 at every face barycentre, in face frames."""
    return whitney1(geom, geom.centroid)


def tangent_frames(normals):
    """(M,2,3) orthonormal frames (t1, t2) with t1 x t2 = n."""
    n = np.atleast_2d(normals)
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    ref = np.where(np.abs(n[:, :1]) > 0.9, [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    t1 = ref - np.einsum('md,md->m', ref, n)[:, None] * n
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    return np.stack([t1, np.cross(n, t1)], axis=1)


def plane_normal(V, tol=1e-8):
    """Unit normal of a planar point set in R^3, or None if not planar.

    Oriented so its largest-magnitude component is positive (e_z for a
    mesh in the z = 0 plane).
    """
    V = np.asarray(V, float)
    s, Vt = np.linalg.svd(V - V.mean(0), full_matrices=False)[1:]
    if s[2] > tol * s[0]:
        return None
    n = Vt[2]
    return n * np.sign(n[np.argmax(np.abs(n))])


def plane_frames(V):
    """(2,3) orthonormal in-plane frame (t1, t2), t1 x t2 = n, for a flat mesh.

    Uses the same reference-axis rule as tangent_frames, so a mesh in the
    z = 0 plane gets t1 = e_x, t2 = e_y.
    """
    n = plane_normal(V)
    if n is None:
        raise ValueError("mesh is not planar")
    return tangent_frames(n)[0]


def vertex_normals(geom, weighting="angle"):
    """(N0,3) unit vertex normals, "angle" or "area" weighted."""
    P = geom.V[geom.T]
    if weighting == "angle":
        a, b = P[:, [1, 2, 0]] - P, P[:, [2, 0, 1]] - P
        cos = np.einsum('fjd,fjd->fj', a, b) / (
                np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2))
        w = np.arccos(np.clip(cos, -1, 1))
    else:
        w = np.repeat(geom.area[:, None], 3, axis=1)
    n = np.zeros((geom.n0, 3))
    np.add.at(n, geom.T.ravel(), (w[..., None] * geom.normal[:, None]).reshape(-1, 3))
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def latlon_frames(P):
    """(M,2,3) east/north unit vectors at points on a sphere.

    At the poles east is undefined; the y-axis is used there instead.
    """
    r = P / np.linalg.norm(P, axis=1, keepdims=True)
    east = np.column_stack([-r[:, 1], r[:, 0], np.zeros(len(r))])
    norm = np.linalg.norm(east, axis=1, keepdims=True)
    east = np.where(norm > 1e-12, east / np.where(norm > 0, norm, 1), [0.0, 1.0, 0.0])
    return np.stack([east, np.cross(r, east)], axis=1)
