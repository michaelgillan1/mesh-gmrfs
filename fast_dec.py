import numpy as np


def _edge_index(edges_sorted, pairs, n_vertices):
    """Row indices into `edges_sorted` (sc[1].simplices) for vertex pairs."""
    pairs = np.sort(pairs, axis=1)
    codes = edges_sorted[:, 0].astype(np.int64) * n_vertices + edges_sorted[:, 1]
    order = np.argsort(codes)
    q = pairs[:, 0].astype(np.int64) * n_vertices + pairs[:, 1]
    pos = np.searchsorted(codes, q, sorter=order)
    idx = order[pos]
    assert np.array_equal(codes[idx], q), "edge lookup failed"
    return idx


def precompute_surface_geometry(sc):
    """Vectorised replacement for PyDEC's per-simplex geometry loops, for a
    triangle mesh (complex dimension 2). Fills the attributes PyDEC computes
    lazily (circumcenter, bary_circumcenter, primal_volume, dual_volume), so a
    following sc.construct_hodge() uses them instead of looping in Python.
    """
    assert sc.complex_dimension() == 2
    V = np.asarray(sc.vertices, dtype=float)
    nV = V.shape[0]
    E = sc[1].simplices
    T = sc[2].simplices  # rows sorted: T[:,0] < T[:,1] < T[:,2]

    # --- vertices -----------------------------------------------------------
    sc[0].circumcenter = V.copy()
    sc[0].bary_circumcenter = np.ones((nV, 1))
    sc[0].primal_volume = np.ones(nV)

    # --- edges --------------------------------------------------------------
    sc[1].circumcenter = 0.5 * (V[E[:, 0]] + V[E[:, 1]])
    sc[1].bary_circumcenter = np.full((len(E), 2), 0.5)
    sc[1].primal_volume = np.linalg.norm(V[E[:, 1]] - V[E[:, 0]], axis=1)

    # --- triangles ----------------------------------------------------------
    P = V[T]  # (nT, 3, 3)
    # squared length of the edge opposite each vertex
    l2 = np.stack([((P[:, 2] - P[:, 1]) ** 2).sum(1),
                   ((P[:, 0] - P[:, 2]) ** 2).sum(1),
                   ((P[:, 1] - P[:, 0]) ** 2).sum(1)], axis=1)
    w = l2 * (l2.sum(1, keepdims=True) - 2 * l2)  # a^2 (b^2 + c^2 - a^2)
    bary = w / w.sum(1, keepdims=True)
    cc_t = np.einsum("ti,tij->tj", bary, P)
    area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    sc[2].circumcenter = cc_t
    sc[2].bary_circumcenter = bary
    sc[2].primal_volume = area
    sc[2].dual_volume = np.ones(len(T))

    # --- dual volumes of edges and vertices -----------------------------------
    dual_e = np.zeros(len(E))
    dual_v = np.zeros(nV)
    for j in range(3):  # edge of each triangle opposite local vertex j
        a, b = [i for i in range(3) if i != j]
        e_idx = _edge_index(E, T[:, [a, b]], nV)
        sgn = np.sign(bary[:, j])  # same side of the edge as the opposite vertex?
        sgn[sgn == 0] = 1.0
        cc_e = sc[1].circumcenter[e_idx]
        np.add.at(dual_e, e_idx, sgn * np.linalg.norm(cc_t - cc_e, axis=1))
        for v in (a, b):  # sub-triangle (vertex, edge cc, triangle cc)
            pv = P[:, v]
            sub = 0.5 * np.linalg.norm(np.cross(cc_e - pv, cc_t - pv), axis=1)
            np.add.at(dual_v, T[:, v], sgn * sub)
    sc[1].dual_volume = dual_e
    sc[0].dual_volume = dual_v
    return sc
