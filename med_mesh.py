"""
High-detail, well-centred triangulation of the Mediterranean Sea on the sphere,
for circumcentric DEC with natural (no-flux) boundary conditions, plus 2D and
3D plotting of vector fields.

Mesh pipeline
-------------
1. Stereographic projection centred on the basin: conformal (angles preserved)
   and circle-preserving, so a planar Delaunay mesh is Delaunay on the sphere.
2. Water = (box closed at Gibraltar) - land, with light generalisation in km:
   simplification (~h/8), filling channels narrower than ~h/2 (closes the
   Dardanelles / Bosphorus, so the Black Sea and Marmara drop out), dropping
   islands smaller than ~h^2, minimum vertex spacing ~h/3 along the coast.
3. Triangle (Shewchuk): conforming Delaunay with minimum angle 30 deg and an
   area bound that gives spherical edge lengths ~h everywhere.
4. ODT smoothing (no new points, never moving a vertex into a boundary
   segment's diametral circle) and a targeted repair of small star_1 weights.
5. Map to the unit sphere.

Boundary edges are labelled COAST or OPEN (the Gibraltar cut). Both carry the
natural no-flux condition in a DEC model built on (mesh.V, mesh.F).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
import trimesh
import triangle as tr
from scipy.spatial import cKDTree
from shapely.geometry import MultiPolygon, Polygon

EARTH_RADIUS_KM = 6371.0
COAST, OPEN = 1, 2

#: lon/lat box of the basin; the western edge crosses the Strait of Gibraltar
MED_BOX = (-5.40, 37.0, 30.0, 46.0)  # lon_min, lon_max, lat_min, lat_max
MED_SEED = (18.0, 35.0)  # a point in the Ionian Sea (picks the basin)
MED_CENTER = (16.0, 38.0)  # projection centre


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def lonlat_to_xyz(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def xyz_to_lonlat(xyz):
    xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    return np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])), np.degrees(np.arcsin(np.clip(xyz[:, 2], -1, 1)))


class Stereographic:
    """
    Stereographic projection of the unit sphere onto the plane tangent at
    (lon0, lat0): x east, y north, km at the centre; local scale 1 + r^2 / 4R^2.
    """

    def __init__(self, lon0, lat0, radius_km=EARTH_RADIUS_KM):
        self.R = radius_km
        self.c = lonlat_to_xyz(lon0, lat0)[0]
        self.e1 = np.cross([0.0, 0.0, 1.0], self.c)
        self.e1 /= np.linalg.norm(self.e1)
        self.e2 = np.cross(self.c, self.e1)

    def fwd_xyz(self, p):
        p = np.atleast_2d(p)
        k = 2.0 / (1.0 + p @ self.c)
        return self.R * np.column_stack([k * (p @ self.e1), k * (p @ self.e2)])

    def inv_xyz(self, xy):
        u = np.atleast_2d(xy) / self.R
        r2 = (u ** 2).sum(axis=1)
        p = (4 - r2)[:, None] * self.c + 4 * (np.outer(u[:, 0], self.e1) + np.outer(u[:, 1], self.e2))
        return p / (4 + r2)[:, None]

    def fwd(self, lonlat):
        lonlat = np.atleast_2d(lonlat)
        return self.fwd_xyz(lonlat_to_xyz(lonlat[:, 0], lonlat[:, 1]))

    def scale(self, xy):
        return 1.0 + (np.atleast_2d(xy) ** 2).sum(axis=1) / (4 * self.R ** 2)

    def tangent_to_plane(self, p, v, eps=1e-7):
        """Map tangent vectors v at unit-sphere points p to plane vectors (directions exact)."""
        n = np.linalg.norm(v, axis=1, keepdims=True)
        d = np.where(n > 0, v / np.where(n > 0, n, 1), 0.0)
        q = p + eps * d
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        w = (self.fwd_xyz(q) - self.fwd_xyz(p)) / eps
        w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-300)
        return w * n  # direction in the plane, length = |v|


def _cross2(u, v):
    """z-component of the cross product of 2D vectors (np.cross no longer accepts 2D input)."""
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _polygons(geom):
    return [p for g in getattr(geom, "geoms", [geom]) for p in getattr(g, "geoms", [g])
            if p.geom_type == "Polygon" and not p.is_empty]


def _map(poly, f):
    return Polygon(f(np.asarray(poly.exterior.coords)[:, :2]),
                   [f(np.asarray(r.coords)[:, :2]) for r in poly.interiors])


def load_natural_earth_land(resolution="10m"):
    """Natural Earth land polygons (lon/lat degrees) via cartopy."""
    import cartopy.io.shapereader as shpreader

    path = shpreader.natural_earth(resolution=resolution, category="physical", name="land")
    return shapely.union_all(list(shpreader.Reader(path).geometries()))


# --------------------------------------------------------------------------- #
# Mesh
# --------------------------------------------------------------------------- #
@dataclass
class MedMesh:
    V: np.ndarray  # (n, 3) vertices on the unit sphere
    F: np.ndarray  # (m, 3) faces, counter-clockwise seen from outside
    xy: np.ndarray  # (n, 2) projected coordinates (km)
    boundary_edges: np.ndarray  # (b, 2) vertex pairs on the boundary
    boundary_kind: np.ndarray  # (b,) COAST or OPEN
    proj: Stereographic
    h_km: float
    land_xy: object = field(repr=False, default=None)  # generalised land in the plane
    map_land_xy: object = field(repr=False, default=None)  # display land, wider window
    map_window: tuple = (-12.0, 44.0, 26.0, 52.0)  # lon0, lon1, lat0, lat1 of map_land_xy

    @property
    def lonlat(self):
        return np.column_stack(xyz_to_lonlat(self.V))

    @property
    def face_centroids(self):
        c = self.V[self.F].mean(axis=1)
        return c / np.linalg.norm(c, axis=1, keepdims=True)

    def trimesh(self, radius=1.0) -> trimesh.Trimesh:
        return trimesh.Trimesh(radius * self.V, self.F, process=False)


def build_med_mesh(
        land,
        h_km: float = 10.0,
        min_angle: float = 30.0,
        coast_tol_km: float | None = None,
        fill_narrow_water_km: float | None = None,
        remove_narrow_land_km: float | None = None,
        min_island_km2: float | None = None,
        smooth_iters: int = 25,
        repair_min_weight: float = 0.1,
        max_coast_angle: float = 85.0,
        box=MED_BOX,
        seed=MED_SEED,
        center=MED_CENTER,
        map_window=(-12.0, 44.0, 26.0, 52.0),
) -> MedMesh:
    """
    land : shapely (Multi)Polygon of land in lon/lat degrees (Natural Earth 10m
        recommended, see load_natural_earth_land).
    h_km : target edge length (km). 10 km gives ~70k triangles, 6 km ~200k.
    min_angle : Triangle's minimum-angle bound (deg, <= ~33).
    coast_tol_km : coastline simplification tolerance (default h/8). Smaller
        keeps more coastline detail (and more small triangles).
    fill_narrow_water_km : fill channels / inlets narrower than ~this (default
        h/2; closes the Dardanelles and Bosphorus).
    remove_narrow_land_km : remove spits / peninsulas narrower than ~this
        (default h/4).
    min_island_km2 : drop islands smaller than this (default h^2).
    smooth_iters : ODT smoothing iterations.
    repair_min_weight : target minimum interior star_1 weight.
    max_coast_angle : maximum angle opposite any boundary edge (deg); the
        boundary star_1 weight is at least 0.5 cot of this (0.044 for 85).
    box, seed, center : domain box (lon/lat, west edge = Gibraltar cut), a point
        inside the basin, projection centre.
    map_window : lon/lat window of the background map used by the plots.
    """
    coast_tol_km = h_km / 8 if coast_tol_km is None else coast_tol_km
    fill_narrow_water_km = h_km / 2 if fill_narrow_water_km is None else fill_narrow_water_km
    remove_narrow_land_km = h_km / 4 if remove_narrow_land_km is None else remove_narrow_land_km
    min_island_km2 = h_km ** 2 if min_island_km2 is None else min_island_km2
    proj = Stereographic(*center)

    # --- region and land in the plane (densified so projected edges are faithful)
    x0, x1, y0, y1 = box
    region = shapely.segmentize(shapely.box(x0, y0, x1, y1), 0.05)
    region_xy = _map(region, proj.fwd)
    near = shapely.box(x0 - 3, y0 - 3, x1 + 3, y1 + 3)
    land_ll = shapely.segmentize(shapely.intersection(land, near), 0.01)
    land_xy = shapely.union_all([_map(p, proj.fwd).buffer(0) for p in _polygons(land_ll)])

    # --- light generalisation (km)
    if remove_narrow_land_km:
        r = remove_narrow_land_km / 2
        land_xy = land_xy.buffer(-r, quad_segs=4).buffer(r, quad_segs=4)
    if fill_narrow_water_km:
        r = fill_narrow_water_km / 2
        land_xy = land_xy.buffer(r, quad_segs=4).buffer(-r, quad_segs=4)
    land_plot = land_xy
    water = region_xy.difference(land_xy)
    seed_xy = shapely.Point(proj.fwd(np.array([seed]))[0])
    basin = [p for p in _polygons(water) if p.contains(seed_xy)]
    if not basin:
        raise ValueError("seed point is not in the water")
    basin = basin[0]
    basin = Polygon(basin.exterior, [r for r in basin.interiors if Polygon(r).area >= min_island_km2])
    if coast_tol_km:
        basin = basin.simplify(coast_tol_km, preserve_topology=True)
    basin = _min_spacing(basin, h_km / 3)

    # --- planar straight-line graph with COAST / OPEN markers
    gib = region_xy.exterior
    verts, segs, marks, holes = [], [], [], []
    off = 0
    for k, ring in enumerate([basin.exterior, *basin.interiors]):
        c = np.asarray(shapely.segmentize(ring, h_km).coords)[:-1, :2]
        n = len(c)
        nxt = np.roll(np.arange(n), -1)
        mid = 0.5 * (c + c[nxt])
        on_open = shapely.distance(gib, shapely.points(mid)) < max(coast_tol_km, 1e-3 * h_km)
        verts.append(c)
        segs.append(np.column_stack([np.arange(n), nxt]) + off)
        marks.append(np.where(on_open, OPEN, COAST))
        off += n
        if k > 0:
            holes.append(np.asarray(Polygon(ring).representative_point().coords)[0])
    pslg = dict(vertices=np.vstack(verts), segments=np.vstack(segs),
                segment_markers=np.concatenate(marks)[:, None])
    if holes:
        pslg["holes"] = np.array(holes)

    # --- quality conforming Delaunay; area bound compensates the projection scale
    area = 1.6 * np.sqrt(3) / 4 * h_km ** 2
    out = tr.triangulate(pslg, f"pq{min_angle}a{area:.6g}D")
    for _ in range(3):
        P, T = out["vertices"], out["triangles"]
        cen = P[T].mean(axis=1)
        target = area * proj.scale(cen) ** 2
        a = 0.5 * np.abs(_cross2(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]))
        if (a <= 1.05 * target).all():
            break
        out["triangle_max_area"] = target[:, None]
        out = tr.triangulate(out, f"prq{min_angle}D")

    out = _odt_smooth(out, pslg.get("holes"), smooth_iters)
    out = _repair_small_weights(out, pslg.get("holes"), w_min=repair_min_weight)
    out = _fix_boundary_angles(out, pslg.get("holes"), max_angle=max_coast_angle)

    # background map (display only): land over a wider window, lightly simplified
    mx0, mx1, my0, my1 = map_window
    win = shapely.segmentize(shapely.box(mx0, my0, mx1, my1), 0.05)
    map_ll = shapely.segmentize(shapely.intersection(land, win), 0.02)
    map_land = shapely.union_all([_map(p, proj.fwd).buffer(0) for p in _polygons(map_ll)])
    map_land = map_land.simplify(h_km / 4, preserve_topology=True)

    xy, F = out["vertices"], out["triangles"]
    return MedMesh(proj.inv_xyz(xy), F, xy, out["segments"], out["segment_markers"].ravel(),
                   proj, h_km, land_plot, map_land, tuple(map_window))


def _min_spacing(poly, min_sep):
    """Drop ring vertices closer than min_sep to the previously kept one (keeps validity)."""

    def ring(c):
        c = np.asarray(c)[:-1]
        keep = [0]
        for i in range(1, len(c)):
            if np.linalg.norm(c[i] - c[keep[-1]]) >= min_sep:
                keep.append(i)
        if len(keep) > 1 and np.linalg.norm(c[keep[-1]] - c[0]) < min_sep:
            keep.pop()
        return c[keep]

    ext = ring(poly.exterior.coords)
    holes = [h for h in (ring(r.coords) for r in poly.interiors) if len(h) >= 3]
    q = Polygon(ext, holes)
    return q if q.is_valid else poly


def _encroaching(P, seg, cand, margin=1.05):
    """Mask over cand: inside a (slightly enlarged) diametral circle of a boundary segment."""
    a, b = P[seg[:, 0]], P[seg[:, 1]]
    mid, rad = 0.5 * (a + b), 0.5 * np.linalg.norm(a - b, axis=1) * margin
    tree = cKDTree(P[cand])
    bad = np.zeros(len(cand), bool)
    for m, r in zip(mid, rad):
        for k in tree.query_ball_point(m, r):
            if np.linalg.norm(P[cand[k]] - m) < r:
                bad[k] = True
    return bad


def _retriangulate(P, out, holes, opts):
    inp = dict(vertices=P, segments=out["segments"], segment_markers=out["segment_markers"])
    if holes is not None:
        inp["holes"] = holes
    return tr.triangulate(inp, opts)


def _odt_smooth(out, holes, iters):
    """Interior vertices -> area-weighted mean of incident circumcentres; boundary fixed."""
    for _ in range(iters):
        P, T, seg = out["vertices"], out["triangles"], out["segments"]
        fixed = np.zeros(len(P), bool)
        fixed[seg.ravel()] = True
        a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        d = 2 * ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
        ba2, ca2 = ((b - a) ** 2).sum(1), ((c - a) ** 2).sum(1)
        cc = a + np.column_stack([(c - a)[:, 1] * ba2 - (b - a)[:, 1] * ca2,
                                  (b - a)[:, 0] * ca2 - (c - a)[:, 0] * ba2]) / d[:, None]
        w = 0.25 * np.abs(d)
        num, den = np.zeros_like(P), np.zeros(len(P))
        for k in range(3):
            np.add.at(num, T[:, k], w[:, None] * cc)
            np.add.at(den, T[:, k], w)
        newP = P.copy()
        free = np.flatnonzero(~fixed & (den > 0))
        newP[free] = num[free] / den[free, None]
        bad = _encroaching(newP, seg, free)
        newP[free[bad]] = P[free[bad]]
        new = _retriangulate(newP, out, holes, "p")
        if len(new["vertices"]) != len(newP):
            break
        out = new
    return _retriangulate(out["vertices"], out, holes, "pD")


def _planar_weights(P, T):
    """Planar cotangent weights per edge, interior mask and opposite vertices."""
    E, C, O = [], [], []
    for i in range(3):
        a, b, c = T[:, i], T[:, (i + 1) % 3], T[:, (i + 2) % 3]
        u, v = P[b] - P[a], P[c] - P[a]
        C.append((u * v).sum(1) / np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]))
        E.append(np.sort(np.column_stack([b, c]), axis=1))
        O.append(a)
    E, C, O = np.vstack(E), np.concatenate(C), np.concatenate(O)
    edges, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    w = np.bincount(inv, 0.5 * C)
    opp = np.full((len(edges), 2), -1)
    order = np.argsort(inv, kind="stable")
    first = np.r_[True, inv[order][1:] != inv[order][:-1]]
    opp[inv[order][first], 0] = O[order][first]
    opp[inv[order][~first], 1] = O[order][~first]
    return edges, w, cnt == 2, opp


def _repair_small_weights(out, holes, w_min=0.1, rounds=15, step=0.08):
    """Shorten edges with small interior weight and push their opposite vertices away."""
    seg = out["segments"]
    best = out

    def score(o):
        _, w, inner, _ = _planar_weights(o["vertices"], o["triangles"])
        wi = w[inner]
        return (wi < w_min).sum(), np.clip(w_min - wi, 0, None).sum()

    cur = score(best)
    for _ in range(rounds):
        P, T = best["vertices"], best["triangles"]
        edges, w, inner, opp = _planar_weights(P, T)
        bad = np.flatnonzero(inner & (w < w_min))
        if not len(bad):
            break
        fixed = np.zeros(len(P), bool)
        fixed[seg.ravel()] = True
        delta = np.zeros_like(P)
        for k in bad:
            a, b = edges[k]
            m = 0.5 * (P[a] + P[b])
            L = np.linalg.norm(P[a] - P[b])
            for v in (a, b):
                delta[v] += step * (m - P[v])
            for v in opp[k]:
                dv = P[v] - m
                delta[v] += step * L * dv / np.linalg.norm(dv)
        delta[fixed] = 0
        newP = P + delta
        moved = np.flatnonzero(np.abs(delta).sum(1) > 0)
        enc = _encroaching(newP, seg, moved)
        newP[moved[enc]] = P[moved[enc]]
        cand = _retriangulate(newP, best, holes, "p")
        if len(cand["vertices"]) != len(newP):
            break
        new = score(cand)
        if new >= cur:
            step *= 0.5
            continue
        best, cur = cand, new
    return _retriangulate(best["vertices"], best, holes, "pD")


def _fix_boundary_angles(out, holes, max_angle=85.0, rounds=20, push=0.15):
    """
    Guarantee every angle opposite a boundary edge is <= max_angle (boundary
    star_1 weight >= 0.5 cot(max_angle)). A free apex is pushed away from the
    edge; a boundary apex causes the boundary edge to be split at its midpoint.
    """
    cos_max = np.cos(np.radians(max_angle))
    for _ in range(rounds):
        P, T, seg, mk = out["vertices"], out["triangles"], out["segments"], out["segment_markers"].ravel()
        on_b = np.zeros(len(P), bool)
        on_b[seg.ravel()] = True
        skey = {tuple(sorted(e)): i for i, e in enumerate(seg.tolist())}
        bad_free, bad_seg = {}, set()
        for i in range(3):
            a, b, c = T[:, i], T[:, (i + 1) % 3], T[:, (i + 2) % 3]
            u, v = P[b] - P[a], P[c] - P[a]
            cosang = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
            for f in np.flatnonzero(cosang < cos_max):
                si = skey.get(tuple(sorted((int(b[f]), int(c[f])))))
                if si is None:
                    continue
                if on_b[a[f]]:
                    bad_seg.add(si)
                else:
                    bad_free[int(a[f])] = si
        if not bad_free and not bad_seg:
            break
        P = P.copy()
        for v, si in bad_free.items():
            m = 0.5 * (P[seg[si, 0]] + P[seg[si, 1]])
            L = np.linalg.norm(P[seg[si, 0]] - P[seg[si, 1]])
            d = P[v] - m
            P[v] = P[v] + push * L * d / np.linalg.norm(d)
        new_P, new_seg, new_mk = [P], [], []
        n = len(P)
        for i, (e, m_) in enumerate(zip(seg, mk)):
            if i in bad_seg:
                new_P.append(0.5 * (P[e[0]] + P[e[1]])[None])
                new_seg += [[e[0], n], [n, e[1]]]
                new_mk += [m_, m_]
                n += 1
            else:
                new_seg.append(list(e))
                new_mk.append(m_)
        inp = dict(vertices=np.vstack(new_P), segments=np.array(new_seg),
                   segment_markers=np.array(new_mk)[:, None])
        if holes is not None:
            inp["holes"] = holes
        out = tr.triangulate(inp, "pD")
    return out


# --------------------------------------------------------------------------- #
# Diagnostics and fields
# --------------------------------------------------------------------------- #
def hodge_weights(V, F):
    """Circumcentric star_1 weights on chordal triangles; (edges, weights, is_boundary)."""
    E, C = [], []
    for i in range(3):
        a, b, c = F[:, i], F[:, (i + 1) % 3], F[:, (i + 2) % 3]
        u, v = V[b] - V[a], V[c] - V[a]
        C.append(np.einsum("ij,ij->i", u, v) / np.linalg.norm(np.cross(u, v), axis=1))
        E.append(np.sort(np.column_stack([b, c]), axis=1))
    edges, inv, cnt = np.unique(np.vstack(E), axis=0, return_inverse=True, return_counts=True)
    return edges, np.bincount(inv.ravel(), 0.5 * np.concatenate(C)), cnt == 1


def report(mesh: MedMesh):
    """Mesh size and quality: edge lengths (km), angles, star_1 weights."""
    V, F = mesh.V, mesh.F
    e, w, b = hodge_weights(V, F)
    L = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1) * EARTH_RADIUS_KM
    ang = []
    for i in range(3):
        u = V[F[:, (i + 1) % 3]] - V[F[:, i]]
        v = V[F[:, (i + 2) % 3]] - V[F[:, i]]
        ang.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.einsum("ij,ij->i", u, v))))
    ang = np.min(ang, axis=0)
    return dict(vertices=len(V), faces=len(F),
                edge_km_min_median_max=tuple(np.round([L.min(), np.median(L), L.max()], 2)),
                min_angle=round(float(ang.min()), 2), faces_below_25deg=int((ang < 25).sum()),
                min_weight_interior=round(float(w[~b].min()), 4),
                min_weight_boundary=round(float(w[b].min()), 4),
                weights_below_0_05=int((w < 0.05).sum()),
                boundary_edges=dict(coast=int((mesh.boundary_kind == COAST).sum()),
                                    gibraltar=int((mesh.boundary_kind == OPEN).sum())))


def whitney_face_vectors(V, F, edges, cochain):
    """
    Vector at each face barycentre from a primal 1-cochain (Whitney 1-forms).
    edges : (e, 2) oriented edges (tail, head) the cochain refers to; cochain : (e,).
    Returns (m, 3) tangent vectors (per unit length on the unit sphere).
    """
    n = len(V)
    key = {}
    for k, (a, b) in enumerate(np.asarray(edges)):
        key[int(a) * n + int(b)] = (k, 1.0)
        key[int(b) * n + int(a)] = (k, -1.0)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    nrm = np.cross(b - a, c - a)
    twoA = np.linalg.norm(nrm, axis=1)
    nrm /= twoA[:, None]
    grad = [np.cross(nrm, V[F[:, (i + 2) % 3]] - V[F[:, (i + 1) % 3]]) / twoA[:, None] for i in range(3)]
    out = np.zeros_like(a)
    cochain = np.asarray(cochain, float)
    for i in range(3):
        j = (i + 1) % 3
        idx = np.array([key[int(p) * n + int(q)] for p, q in zip(F[:, i], F[:, j])])
        out += (cochain[idx[:, 0].astype(int)] * idx[:, 1])[:, None] * (grad[j] - grad[i]) / 3.0
    return out


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def thin_faces(mesh: MedMesh, arrow_spacing_km=None, n_arrows=None):
    """
    Evenly spaced subset of faces for arrows: one face per grid cell of size
    arrow_spacing_km in the projected plane (the face nearest the cell centre).
    Give arrow_spacing_km, or n_arrows (approximate count), or neither
    (default spacing 3h).
    """
    xy = mesh.xy[mesh.F].mean(axis=1)
    if arrow_spacing_km is None:
        if n_arrows:
            tri = mesh.xy[mesh.F]
            area = 0.5 * np.abs(_cross2(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])).sum()
            arrow_spacing_km = np.sqrt(area / n_arrows)
        else:
            arrow_spacing_km = 3 * mesh.h_km
    s = arrow_spacing_km
    ij = np.floor(xy / s).astype(np.int64)
    d = np.linalg.norm(xy - (ij + 0.5) * s, axis=1)
    key = (ij[:, 0] - ij[:, 0].min()) * (ij[:, 1].max() - ij[:, 1].min() + 1) + (ij[:, 1] - ij[:, 1].min())
    order = np.lexsort((d, key))
    first = np.r_[True, key[order][1:] != key[order][:-1]]
    return order[first], s


def _colour_values(face_vectors, face_values):
    if face_values is None and face_vectors is not None:
        face_values = np.linalg.norm(face_vectors, axis=1)
    return None if face_values is None else np.asarray(face_values, float)


def face_areas_unit(mesh: MedMesh):
    """Triangle areas on the unit sphere (the units of mesh.V and of cochains built on it)."""
    V, F = mesh.V, mesh.F
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def face_areas_km2(mesh: MedMesh):
    """Triangle areas in km^2 (chordal triangles on the sphere of radius EARTH_RADIUS_KM)."""
    V, F = mesh.V, mesh.F
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]),
                                axis=1) * EARTH_RADIUS_KM ** 2


@dataclass
class _Field:
    k: object = None  # 0, 1, 2 or None (mesh only)
    colour: object = None  # per vertex (k=0) or per face (k=1: |u|, k=2: value or density)
    face_vectors: object = None
    cochain: object = None
    edges: object = None


def _resolve_field(mesh, vertex_values, face_values, face_vectors, cochain, edges, density, scale=1.0):
    """Validate the input data: exactly one k-cochain (or none)."""
    given = {0: ["vertex_values"] if vertex_values is not None else [],
             1: [n for n, v in (("face_vectors", face_vectors), ("cochain", cochain)) if v is not None],
             2: ["face_values"] if face_values is not None else []}
    ks = [k for k, names in given.items() if names]
    if len(ks) > 1:
        raise ValueError("plot one k-cochain at a time; got "
                         + ", ".join(f"{'/'.join(given[k])} (k={k})" for k in ks))
    nV, nF = len(mesh.V), len(mesh.F)
    if not ks:
        return _Field()
    k = ks[0]
    if k == 0:
        v = np.asarray(vertex_values, float).ravel()
        if len(v) != nV:
            raise ValueError(f"vertex_values has {len(v)} entries, the mesh has {nV} vertices")
        return _Field(0, scale * v)
    if k == 2:
        f = np.asarray(face_values, float).ravel()
        if len(f) != nF:
            raise ValueError(f"face_values has {len(f)} entries, the mesh has {nF} faces")
        return _Field(2, scale * (f / face_areas_unit(mesh) if density else f))
    if cochain is not None:
        if edges is None:
            raise ValueError("a 1-cochain needs its oriented edges (e.g. sph_c[1].simplices)")
        edges = np.asarray(edges)
        cochain = np.asarray(cochain, float).ravel()
        if len(cochain) != len(edges):
            raise ValueError(f"cochain has {len(cochain)} entries but edges has {len(edges)}")
        if face_vectors is None:
            face_vectors = whitney_face_vectors(mesh.V, mesh.F, edges, cochain)
    fv = np.asarray(face_vectors, float)
    if fv.shape != (nF, 3):
        raise ValueError(f"face_vectors has shape {fv.shape}, expected ({nF}, 3)")
    return _Field(1, scale * np.linalg.norm(fv, axis=1), fv, cochain, edges)


def _make_norm(colour, vmin, vmax, clip_percentile, symmetric):
    import matplotlib.colors as mcolors

    if colour is None:
        return None
    if symmetric:
        a = vmax if vmax is not None else float(np.nanpercentile(np.abs(colour), clip_percentile))
        return mcolors.Normalize(-a, a)
    lo = vmin if vmin is not None else float(np.nanpercentile(colour, 100 - clip_percentile))
    hi = vmax if vmax is not None else float(np.nanpercentile(colour, clip_percentile))
    return mcolors.Normalize(lo, hi)


def _extent_xy(mesh, extent=None, pad=0.02):
    """(x0, x1, y0, y1) in km: projected rectangle around a lon/lat extent, or the whole mesh."""
    if extent is None:
        lo, hi = mesh.xy.min(0), mesh.xy.max(0)
    else:
        lon0, lon1, lat0, lat1 = extent
        b = _map(shapely.segmentize(shapely.box(lon0, lat0, lon1, lat1), 0.05), mesh.proj.fwd)
        lo, hi = np.array(b.bounds[:2]), np.array(b.bounds[2:])
        pad = 0.0
    d = pad * (hi - lo)
    return lo[0] - d[0], hi[0] + d[0], lo[1] - d[1], hi[1] + d[1]


def _draw_panel(ax, mesh, fld, norm, cmap, ext, arrow_spacing_km, uniform_arrows, arrow_length,
                needle_base, needle_color, needle_edgecolor, show_mesh, graticule, land_color,
                sea_color, coast_lw):
    """Draw one map panel (main or inset) restricted to ext = (x0, x1, y0, y1) km."""
    from matplotlib.collections import LineCollection

    xy, F = mesh.xy, mesh.F
    x0, x1, y0, y1 = ext
    ax.set_facecolor(sea_color)
    # land
    land_bg = mesh.map_land_xy if mesh.map_land_xy is not None else mesh.land_xy
    if land_bg is not None:
        m = 0.1 * max(x1 - x0, y1 - y0)
        for p in _polygons(land_bg.intersection(shapely.box(x0 - m, y0 - m, x1 + m, y1 + m))):
            ax.fill(*p.exterior.xy, color=land_color, lw=0, zorder=0)
            for r in p.interiors:
                ax.fill(*r.xy, color=sea_color, lw=0, zorder=0)
    # data
    mappable = None
    if fld.k == 0:
        mappable = ax.tripcolor(xy[:, 0], xy[:, 1], F, fld.colour, shading="gouraud", cmap=cmap, norm=norm, zorder=1)
    elif fld.k in (1, 2):
        mappable = ax.tripcolor(xy[:, 0], xy[:, 1], F, facecolors=fld.colour, shading="flat", cmap=cmap,
                                norm=norm, zorder=1)
    else:
        ax.tripcolor(xy[:, 0], xy[:, 1], F, facecolors=np.zeros(len(F)), cmap="Blues", vmin=-1, vmax=1, zorder=1)
    if show_mesh:
        ax.triplot(xy[:, 0], xy[:, 1], F, lw=0.15, color="k", alpha=0.5, zorder=2)
    for kind, style in [(COAST, dict(color="k", lw=coast_lw)), (OPEN, dict(color="k", lw=coast_lw * 1.6, ls="--"))]:
        e = mesh.boundary_edges[mesh.boundary_kind == kind]
        ax.add_collection(LineCollection(xy[e], zorder=3, **style))
    # graticule over the panel's lon/lat range
    if graticule:
        bx = np.column_stack([np.r_[np.linspace(x0, x1, 20), np.full(20, x1), np.linspace(x1, x0, 20), np.full(20, x0)],
                              np.r_[
                                  np.full(20, y0), np.linspace(y0, y1, 20), np.full(20, y1), np.linspace(y1, y0, 20)]])
        blon, blat = xyz_to_lonlat(mesh.proj.inv_xyz(bx))
        for lon in np.arange(np.floor(blon.min() / graticule) * graticule, blon.max() + graticule, graticule):
            ll = np.column_stack([np.full(100, lon), np.linspace(blat.min() - graticule, blat.max() + graticule, 100)])
            ax.plot(*mesh.proj.fwd(ll).T, color="0.5", lw=0.3, zorder=0.5)
        for lat in np.arange(np.floor(blat.min() / graticule) * graticule, blat.max() + graticule, graticule):
            ll = np.column_stack([np.linspace(blon.min() - graticule, blon.max() + graticule, 200), np.full(200, lat)])
            ax.plot(*mesh.proj.fwd(ll).T, color="0.5", lw=0.3, zorder=0.5)
    # needles on a regular grid, vectors evaluated at each point
    if fld.k == 1 and arrow_spacing_km:
        sp = arrow_spacing_km
        gx, gy = np.meshgrid(np.arange(x0 + sp / 2, x1, sp), np.arange(y0 + sp / 2, y1, sp))
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        inside, p3, vec = vectors_at(mesh, pts, face_vectors=fld.face_vectors, edges=fld.edges, cochain=fld.cochain)
        if inside.any():
            v2 = mesh.proj.tangent_to_plane(p3, vec)
            L = arrow_length * sp
            nv = np.linalg.norm(v2, axis=1, keepdims=True)
            if uniform_arrows:
                v2 = np.where(nv > 0, v2 / np.maximum(nv, 1e-300), 0.0) * L
            else:
                v2 = v2 / max(norm.vmax if norm is not None else nv.max(), 1e-300) * L
            _draw_needles_2d(ax, pts[inside], v2, L, needle_base, needle_color, needle_edgecolor)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    return mappable


def _default_label(fld, density):
    return {0: "value", 1: "|u|", 2: "per unit area" if density else "value"}.get(fld.k)


def plot_2d(mesh: MedMesh, vertex_values=None, face_values=None, face_vectors=None, cochain=None,
            edges=None, ax=None, extent=None, density=True, scale=1.0, arrow_spacing_km=None, uniform_arrows=True,
            arrow_length=0.8, needle_base=0.22, needle_color="white", needle_edgecolor="none",
            cmap=None, vmin=None, vmax=None, clip_percentile=99.0, symmetric=False, show_mesh=False,
            graticule=5.0, land_color="#d9d4c7", sea_color="#e3edf6", coast_lw=0.6,
            colorbar=True, colorbar_label=None, figsize=(13, 7), title=None):
    """
    One 2D map panel in the stereographic projection (km) of exactly one k-cochain:

      k = 0 : vertex_values (n_vertices,) -- smooth (Gouraud) colouring.
      k = 1 : cochain + edges (exact Whitney vectors) and/or face_vectors
              (n_faces, 3) -- colour |u| per face, needles on a regular grid.
      k = 2 : face_values (n_faces,) -- per face; density=True divides by the
              triangle area on the unit sphere (the units of the mesh and of
              cochains built on it), density=False plots the values.

    scale : multiply the plotted colour values (not needle directions), e.g.
        scale=1/6.371e6 turns per-unit-sphere quantities (d1 u / area, or a
        codifferential) of a velocity cochain in m/s into s^-1.

    Passing data of more than one degree raises ValueError; passing none draws
    the mesh domain only.

    extent : (lon0, lon1, lat0, lat1) to zoom to (default: whole domain).
    arrow_spacing_km : needle spacing (default 3h); arrow_length : needle
        length as a fraction of the spacing; uniform_arrows : equal lengths
        (direction only) or length proportional to |u| (scaled to vmax).
    symmetric : centre the colour scale on 0 (signed fields, e.g. vorticity,
        divergence); default cmap then "RdBu_r", else "viridis".
    vmin, vmax, clip_percentile : colour range (percentile clipping of both tails).
    Returns ax (the colour mappable is ax._med_mappable).
    """
    import matplotlib.pyplot as plt

    fld = _resolve_field(mesh, vertex_values, face_values, face_vectors, cochain, edges, density, scale)
    cmap = cmap or ("RdBu_r" if symmetric else "viridis")
    norm = _make_norm(fld.colour, vmin, vmax, clip_percentile, symmetric)
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    sp = (3 * mesh.h_km if arrow_spacing_km is None else arrow_spacing_km) if fld.k == 1 else None
    mappable = _draw_panel(ax, mesh, fld, norm, cmap, _extent_xy(mesh, extent), sp, uniform_arrows,
                           arrow_length, needle_base, needle_color, needle_edgecolor, show_mesh, graticule,
                           land_color, sea_color, coast_lw)
    ax._med_mappable = mappable
    if colorbar and mappable is not None:
        plt.colorbar(mappable, ax=ax, shrink=0.75, label=colorbar_label or _default_label(fld, density))
    if title:
        ax.set_title(title)
    return ax


def _draw_needles_2d(ax, c2, v2, L, needle_base=0.22, color="white", edgecolor="none", style="needle"):
    """Needles (tapered, pointed) or arrows centred at c2 with plane vectors v2 (km)."""
    if style == "arrow":
        ax.quiver(c2[:, 0] - 0.5 * v2[:, 0], c2[:, 1] - 0.5 * v2[:, 1], v2[:, 0], v2[:, 1],
                  angles="xy", scale_units="xy", scale=1, width=0.002, color=color, zorder=4)
        return
    from matplotlib.collections import PolyCollection

    nv2 = np.linalg.norm(v2, axis=1, keepdims=True)
    u = np.where(nv2 > 0, v2 / np.maximum(nv2, 1e-300), 0.0)
    perp = np.column_stack([-u[:, 1], u[:, 0]])
    half_w = 0.5 * needle_base * L
    tail = c2 - 0.5 * v2
    tri = np.stack([tail + half_w * perp, c2 + 0.5 * v2, tail - half_w * perp], axis=1)
    ax.add_collection(PolyCollection(tri, facecolors=color, edgecolors=edgecolor, linewidths=0.3, zorder=4))


def vectors_at(mesh: MedMesh, pts_xy, face_vectors=None, edges=None, cochain=None):
    """
    Evaluate the vector field at arbitrary points of the projected plane (km).

    With edges + cochain (a primal 1-cochain on oriented edges (tail, head), e.g.
    edges = sph_c[1].simplices, cochain = sample) the field is the Whitney
    1-form interpolant, evaluated exactly at each point -- the field the DEC
    model represents inside each triangle. Otherwise face_vectors are averaged
    to the vertices (area-weighted) and interpolated linearly.

    Returns (inside, p3, vec3): mask of points inside the mesh (points on land
    or outside the domain are False), their unit-sphere positions, and tangent
    vectors (per unit length on the unit sphere) at those points.
    """
    from matplotlib.tri import Triangulation

    V, F = mesh.V, mesh.F
    pts_xy = np.atleast_2d(pts_xy)
    finder = Triangulation(mesh.xy[:, 0], mesh.xy[:, 1], F).get_trifinder()
    f = finder(pts_xy[:, 0], pts_xy[:, 1])
    inside = f >= 0
    f, q = f[inside], pts_xy[inside]
    # barycentric coordinates in the plane
    A, B, C = mesh.xy[F[f, 0]], mesh.xy[F[f, 1]], mesh.xy[F[f, 2]]
    det = (B - A)[:, 0] * (C - A)[:, 1] - (B - A)[:, 1] * (C - A)[:, 0]
    l1 = ((q - A)[:, 0] * (C - A)[:, 1] - (q - A)[:, 1] * (C - A)[:, 0]) / det
    l2 = ((B - A)[:, 0] * (q - A)[:, 1] - (B - A)[:, 1] * (q - A)[:, 0]) / det
    lam = np.column_stack([1 - l1 - l2, l1, l2])
    p3 = np.einsum("ki,kid->kd", lam, V[F[f]])
    p3 /= np.linalg.norm(p3, axis=1, keepdims=True)

    if cochain is not None:
        edges = np.asarray(edges)
        n = len(V)
        keys = edges[:, 0].astype(np.int64) * n + edges[:, 1]
        order = np.argsort(keys)
        skeys = keys[order]
        cochain = np.asarray(cochain, float)

        def value(a, b):  # cochain on the oriented edge a -> b
            k = a.astype(np.int64) * n + b
            i = np.minimum(np.searchsorted(skeys, k), len(skeys) - 1)
            fwd = skeys[i] == k
            kr = b.astype(np.int64) * n + a
            ir = np.minimum(np.searchsorted(skeys, kr), len(skeys) - 1)
            return np.where(fwd, cochain[order[i]], -cochain[order[ir]])

        Ft = F[f]
        a, b, c = V[Ft[:, 0]], V[Ft[:, 1]], V[Ft[:, 2]]
        nrm = np.cross(b - a, c - a)
        twoA = np.linalg.norm(nrm, axis=1)
        nrm /= twoA[:, None]
        grad = [np.cross(nrm, V[Ft[:, (i + 2) % 3]] - V[Ft[:, (i + 1) % 3]]) / twoA[:, None] for i in range(3)]
        vec = np.zeros((len(f), 3))
        for i in range(3):
            j = (i + 1) % 3
            c_ij = value(Ft[:, i], Ft[:, j])
            vec += c_ij[:, None] * (lam[:, [i]] * grad[j] - lam[:, [j]] * grad[i])
    else:
        fv = np.asarray(face_vectors, float)
        area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
        vv = np.zeros_like(V)
        w = np.zeros(len(V))
        for i in range(3):
            np.add.at(vv, F[:, i], area[:, None] * fv)
            np.add.at(w, F[:, i], area)
        vv /= np.maximum(w, 1e-300)[:, None]
        vec = np.einsum("ki,kid->kd", lam, vv[F[f]])
    vec -= np.einsum("ij,ij->i", vec, p3)[:, None] * p3  # tangent at the point
    return inside, p3, vec


#: default inset regions (lon, lat ranges)
MED_INSETS = [
    dict(name="Northern Adriatic", lon=(12.0, 15.6), lat=(43.4, 45.9)),
    dict(name="Strait of Sicily", lon=(10.0, 15.8), lat=(35.2, 38.4)),
    dict(name="Aegean", lon=(22.4, 28.6), lat=(35.0, 41.0)),
]

#: default overlay positions (main-axes fractions x, y, w, h), used in turn
_OVERLAY_RECTS = [(0.70, 0.60, 0.29, 0.39), (0.01, 0.01, 0.29, 0.39),
                  (0.70, 0.01, 0.29, 0.39), (0.01, 0.60, 0.29, 0.39)]


def plot_2d_figure(mesh: MedMesh, vertex_values=None, face_values=None, face_vectors=None, cochain=None,
                   edges=None, insets=None, inset_layout="below", inset_grid=None, main_ratio=1.6,
                   main_extent=None, density=True, scale=1.0, arrow_spacing_km=None, inset_arrows=28,
                   uniform_arrows=True, arrow_length=0.8, needle_base=0.22, needle_color="white",
                   needle_edgecolor="none", cmap=None, vmin=None, vmax=None, clip_percentile=99.0,
                   symmetric=False, show_mesh=False, graticule=5.0, inset_graticule=1.0,
                   land_color="#d9d4c7", sea_color="#e3edf6", box_color="red", colorbar=True,
                   colorbar_label=None, figsize=None, title=None):
    """
    Main map plus inset panels of smaller regions, one shared colour scale.
    Data arguments as in plot_2d (exactly one k-cochain). Inset needles are on
    a finer regular grid, with vectors evaluated at each point (Whitney if
    cochain + edges are given, linear interpolation of face_vectors otherwise).

    insets : list of dicts (default MED_INSETS), keys:
        name               panel title (lettered a, b, c, ... on the main map)
        lon, lat           (lon0, lon1), (lat0, lat1) region; the panel shows the
                           projected rectangle around it
        where              "grid" or "overlay" (default from inset_layout)
        row, col           grid cell (grid insets; default: next free cell)
        rect               (x, y, w, h) in main-axes fractions (overlay insets;
                           default: the corners in turn)
        connect            overlay only: draw zoom connector lines (default True)
        arrow_spacing_km   needle spacing (default: panel width / inset_arrows)
        graticule          lon/lat spacing for this inset (default inset_graticule)
    inset_layout : "below" | "right" -- where the grid of insets goes -- or
        "overlay" to put every inset without its own `where` on the main map.
    inset_grid : (rows, cols) of the inset grid (default one row below / one
        column to the right).
    main_ratio : size of the main map relative to one row (column) of insets.
    Returns (fig, ax_main, inset_axes) with inset_axes in the order of insets.
    """
    import matplotlib.pyplot as plt

    fld = _resolve_field(mesh, vertex_values, face_values, face_vectors, cochain, edges, density, scale)
    cmap = cmap or ("RdBu_r" if symmetric else "viridis")
    norm = _make_norm(fld.colour, vmin, vmax, clip_percentile, symmetric)
    insets = MED_INSETS if insets is None else insets
    default_where = "overlay" if inset_layout == "overlay" else "grid"
    wheres = [ins.get("where", default_where) for ins in insets]
    grid_ids = [i for i, w in enumerate(wheres) if w == "grid"]
    position = "right" if inset_layout == "right" else "below"

    # ---- layout
    n = len(grid_ids)
    if n:
        nrows, ncols = inset_grid or ((1, n) if position == "below" else (n, 1))
        if nrows * ncols < n:
            raise ValueError(f"inset_grid {nrows}x{ncols} has room for {nrows * ncols} insets, {n} given")
    if figsize is None:
        figsize = (15, 7 + (4 * nrows if n and position == "below" else 0)) if position == "below" else (19, 9)
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    cb_w = 0.03 if colorbar else 1e-6  # colour bar gets its own column
    if not n:
        gs = fig.add_gridspec(1, 2, width_ratios=[1, cb_w])
        ax_main = fig.add_subplot(gs[0, 0])
        sub = None
        cb_cell = gs[0, 1]
    elif position == "below":
        gs = fig.add_gridspec(2, 2, height_ratios=[main_ratio * nrows, nrows], width_ratios=[1, cb_w])
        ax_main = fig.add_subplot(gs[0, 0])
        sub = gs[1, 0].subgridspec(nrows, ncols)
        cb_cell = gs[:, 1]
    else:
        gs = fig.add_gridspec(1, 3, width_ratios=[main_ratio * ncols, ncols, (0.06 if colorbar else 1e-6) * ncols])
        ax_main = fig.add_subplot(gs[0, 0])
        sub = gs[0, 1].subgridspec(nrows, ncols)
        cb_cell = gs[0, 2]

    common = dict(uniform_arrows=uniform_arrows, arrow_length=arrow_length, needle_base=needle_base,
                  needle_color=needle_color, needle_edgecolor=needle_edgecolor, show_mesh=show_mesh,
                  land_color=land_color, sea_color=sea_color)
    sp_main = (3 * mesh.h_km if arrow_spacing_km is None else arrow_spacing_km) if fld.k == 1 else None
    mappable = _draw_panel(ax_main, mesh, fld, norm, cmap, _extent_xy(mesh, main_extent), sp_main,
                           graticule=graticule, coast_lw=0.6, **common)

    letters = "abcdefghijklmnopqrstuvwxyz"
    taken = set()
    free_cells = iter([(r, c) for r in range(nrows) for c in range(ncols)]) if n else iter(())
    reserved = {(ins["row"], ins["col"]) for i, ins in enumerate(insets)
                if wheres[i] == "grid" and "row" in ins and "col" in ins}
    inset_axes, grid_axes, n_overlay = [], [], 0
    for i, ins in enumerate(insets):
        ext = _extent_xy(mesh, (*ins["lon"], *ins["lat"]))
        x0, x1, y0, y1 = ext
        if wheres[i] == "overlay":
            rect = ins.get("rect") or _OVERLAY_RECTS[n_overlay % len(_OVERLAY_RECTS)]
            n_overlay += 1
            ax = ax_main.inset_axes(rect)
        else:
            if "row" in ins and "col" in ins:
                cell = (ins["row"], ins["col"])
            else:
                cell = next(c for c in free_cells if c not in reserved and c not in taken)
            if cell in taken:
                raise ValueError(f"two insets in grid cell {cell}")
            taken.add(cell)
            ax = fig.add_subplot(sub[cell[0], cell[1]])
            grid_axes.append(ax)
        sp = (ins.get("arrow_spacing_km") or (x1 - x0) / inset_arrows) if fld.k == 1 else None
        _draw_panel(ax, mesh, fld, norm, cmap, ext, sp, graticule=ins.get("graticule", inset_graticule),
                    coast_lw=0.8, **common)
        for side in ax.spines.values():
            side.set_edgecolor(box_color)
            side.set_linewidth(1.2)
        label = f"{letters[i]}   {ins.get('name', '')}".rstrip()
        if wheres[i] == "overlay":
            ax.text(0.02, 0.98, label, transform=ax.transAxes, va="top", ha="left", fontsize=9,
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.5), zorder=10)
            if ins.get("connect", True):
                ax_main.indicate_inset_zoom(ax, edgecolor=box_color, alpha=1.0, linewidth=1.0)
            else:
                ax_main.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=box_color, lw=1.2, zorder=5)
        else:
            ax.set_title(label, loc="left", fontsize=11)
            ax_main.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=box_color, lw=1.2, zorder=5)
        ax_main.text(x0, y1, f" {letters[i]}", color=box_color, fontsize=12, fontweight="bold",
                     va="bottom", ha="left", zorder=6)
        inset_axes.append(ax)

    if colorbar and mappable is not None:
        cax = fig.add_subplot(cb_cell.subgridspec(3, 1, height_ratios=[0.2, 0.6, 0.2])[1])
        fig.colorbar(mappable, cax=cax, label=colorbar_label or _default_label(fld, density))
    if title:
        fig.suptitle(title)
    return fig, ax_main, inset_axes


def plot_3d(mesh: MedMesh, face_vectors=None, face_values=None, arrow_spacing_km=None,
            n_arrows=None, uniform_arrows=True, arrow_length_km=None, style="needle",
            needle_base=0.22, needle_color="white", colorscale="Viridis", cmin=None, cmax=None,
            clip_percentile=99.0, show_mesh=False, base_map=True, map_resolution=220,
            land_color="#d9d4c7", sea_color="#e3edf6", graticule=5.0, colorbar_title="|u|",
            title=None, camera_distance=0.7, camera_tilt_deg=35.0, width=None, height=650):
    """
    Interactive 3D plot (plotly) of the curved mesh on a curved piece of the
    globe. Faces are coloured by face_values (default |face_vectors|, clipped at
    clip_percentile unless cmax is given); needles (or cones) at evenly spaced
    faces; coastline solid, Gibraltar cut dashed.

    arrow_spacing_km / n_arrows : needle density (default spacing 3h).
    uniform_arrows : True -> equal lengths (direction only); False -> length
        proportional to |u|, with the clip_percentile magnitude at arrow_length_km.
    arrow_length_km : needle length (default 0.8 * spacing).
    style : "needle" (flat tapered needles lying on the surface, pointed at the
        head) or "cone" (plotly cones).
    needle_base : needle width at the tail, as a fraction of the drawn length.
    base_map : draw the surrounding land / sea (mesh.map_window) under the mesh.
    map_resolution : grid cells across the base map.
    graticule : lon/lat line spacing in degrees on the base map (None to hide).
    camera_distance : zoom (smaller = closer); camera_tilt_deg : 0 looks straight
        down on the basin, larger tilts towards the horizon to show the curvature.
    """
    import plotly.graph_objects as go

    V, F = mesh.V, mesh.F
    vals = _colour_values(face_vectors, face_values)
    if vals is not None and len(vals) != len(F):
        raise ValueError(f"{len(vals)} values for {len(F)} faces: use the same mesh you sampled on")
    traces = []
    lift = 1.0 + 0.3 / EARTH_RADIUS_KM  # ~300 m above the surface

    # --- base map: curved patch coloured land / sea, coastlines, graticule
    if base_map:
        traces += _base_map_traces(mesh, map_resolution, land_color, sea_color, graticule)

    # --- the field on the mesh
    m = dict(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=F[:, 0], j=F[:, 1], k=F[:, 2], flatshading=True,
             lighting=dict(ambient=0.9, diffuse=0.2, specular=0.0), hoverinfo="skip")
    if vals is not None:
        cmax = float(np.nanpercentile(vals, clip_percentile)) if cmax is None else cmax
        cmin = float(np.nanmin(vals)) if cmin is None else cmin
        traces.append(go.Mesh3d(**m, intensity=vals, intensitymode="cell", colorscale=colorscale,
                                cmin=cmin, cmax=cmax, colorbar=dict(len=0.6, title=colorbar_title)))
    else:
        traces.append(go.Mesh3d(**m, color="#4a90c2"))
    if show_mesh:
        e = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
        traces.append(_lines3d(V * lift, e, color="rgba(0,0,0,0.35)", width=1))
    for kind, dash in [(COAST, "solid"), (OPEN, "dash")]:
        e = mesh.boundary_edges[mesh.boundary_kind == kind]
        if len(e):
            traces.append(_lines3d(V * lift, e, color="black", width=2, dash=dash))

    # --- needles / cones
    if face_vectors is not None:
        pick, s_km = thin_faces(mesh, arrow_spacing_km, n_arrows)
        L = (0.8 * s_km if arrow_length_km is None else arrow_length_km) / EARTH_RADIUS_KM
        v = np.asarray(face_vectors, float)[pick]
        c = mesh.face_centroids[pick]
        v = v - np.einsum("ij,ij->i", v, c)[:, None] * c  # exactly tangent
        nv = np.linalg.norm(v, axis=1, keepdims=True)
        if uniform_arrows:
            v = np.where(nv > 0, v / np.maximum(nv, 1e-300), 0.0) * L
        else:
            ref = np.nanpercentile(np.linalg.norm(face_vectors, axis=1), clip_percentile)
            v = v / max(ref, 1e-300) * L
        c = c * (lift + 0.5 / EARTH_RADIUS_KM)
        if style == "cone":
            tail = c - 0.5 * v
            traces.append(go.Cone(x=tail[:, 0], y=tail[:, 1], z=tail[:, 2], u=v[:, 0], v=v[:, 1], w=v[:, 2],
                                  sizemode="absolute", sizeref=1.0, anchor="tail", showscale=False,
                                  colorscale=[[0, needle_color], [1, needle_color]], hoverinfo="skip"))
        else:
            nv = np.linalg.norm(v, axis=1, keepdims=True)
            u = np.where(nv > 0, v / np.maximum(nv, 1e-300), 0.0)
            perp = np.cross(c / np.linalg.norm(c, axis=1, keepdims=True), u)
            half_w = 0.5 * needle_base * L
            tail = c - 0.5 * v
            P = np.vstack([tail + half_w * perp, c + 0.5 * v, tail - half_w * perp])
            k = len(c)
            traces.append(go.Mesh3d(x=P[:, 0], y=P[:, 1], z=P[:, 2],
                                    i=np.arange(k), j=np.arange(k) + k, k=np.arange(k) + 2 * k,
                                    color=needle_color, flatshading=True, hoverinfo="skip",
                                    lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0), showscale=False))

    fig = go.Figure(traces)
    _frame_camera(fig, mesh, camera_distance, camera_tilt_deg)
    fig.update_layout(margin=dict(l=0, r=0, t=40 if title else 0, b=0), title=title,
                      width=width, height=height, showlegend=False)
    return fig


def _base_map_traces(mesh, res, land_color, sea_color, graticule):
    """Curved map patch (land / sea faces), coastlines and graticule over mesh.map_window."""
    import plotly.graph_objects as go
    from matplotlib.path import Path

    lon0, lon1, lat0, lat1 = mesh.map_window
    win = _map(shapely.segmentize(shapely.box(lon0, lat0, lon1, lat1), 0.1), mesh.proj.fwd)
    (x0, y0, x1, y1) = win.bounds
    nx = res
    ny = max(int(res * (y1 - y0) / (x1 - x0)), 2)
    gx, gy = np.meshgrid(np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1))
    P = np.column_stack([gx.ravel(), gy.ravel()])
    idx = np.arange(P.shape[0]).reshape(ny + 1, nx + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    T = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    cen = P[T].mean(axis=1)
    inside = Path(np.asarray(win.exterior.coords)).contains_points(cen)
    T, cen = T[inside], cen[inside]
    land = mesh.map_land_xy if mesh.map_land_xy is not None else mesh.land_xy
    is_land = shapely.intersects_xy(land, cen[:, 0], cen[:, 1])
    Vp = mesh.proj.inv_xyz(P) * (1.0 - 0.3 / EARTH_RADIUS_KM)
    out = [go.Mesh3d(x=Vp[:, 0], y=Vp[:, 1], z=Vp[:, 2], i=T[:, 0], j=T[:, 1], k=T[:, 2],
                     facecolor=np.where(is_land, land_color, sea_color), flatshading=True,
                     lighting=dict(ambient=0.9, diffuse=0.2, specular=0.0), hoverinfo="skip", showscale=False)]
    # coastlines of the display map (outside the domain too)
    rings = [np.asarray(r.coords) for p in _polygons(land.intersection(win)) for r in [p.exterior, *p.interiors]]
    if rings:
        pts, segs, off = [], [], 0
        for r in rings:
            pts.append(r)
            segs.append(np.column_stack([np.arange(len(r) - 1), np.arange(1, len(r))]) + off)
            off += len(r)
        Vr = mesh.proj.inv_xyz(np.vstack(pts)) * (1.0 + 0.1 / EARTH_RADIUS_KM)
        out.append(_lines3d(Vr, np.vstack(segs), color="rgba(90,90,90,0.9)", width=1))
    if graticule:
        lines, segs, off = [], [], 0
        for lon in np.arange(np.ceil(lon0 / graticule) * graticule, lon1 + 1e-9, graticule):
            lines.append(np.column_stack([np.full(60, lon), np.linspace(lat0, lat1, 60)]))
        for lat in np.arange(np.ceil(lat0 / graticule) * graticule, lat1 + 1e-9, graticule):
            lines.append(np.column_stack([np.linspace(lon0, lon1, 120), np.full(120, lat)]))
        for l in lines:
            segs.append(np.column_stack([np.arange(len(l) - 1), np.arange(1, len(l))]) + off)
            off += len(l)
        Vg = lonlat_to_xyz(*np.vstack(lines).T) * (1.0 + 0.05 / EARTH_RADIUS_KM)
        out.append(_lines3d(Vg, np.vstack(segs), color="rgba(120,120,120,0.5)", width=1))
    return out


def _frame_camera(fig, mesh, distance, tilt_deg):
    """
    Fix the scene to a cube centred on the basin (invisible corner points, equal
    axis ranges) so the camera can be placed in known units: view from above the
    basin centre, tilted towards the south-east horizon by tilt_deg.
    """
    import plotly.graph_objects as go

    lon0, lon1, lat0, lat1 = mesh.map_window
    corners = lonlat_to_xyz(np.array([lon0, lon1, lon0, lon1, 0.5 * (lon0 + lon1)]),
                            np.array([lat0, lat0, lat1, lat1, 0.5 * (lat0 + lat1)]))
    cen = mesh.face_centroids.mean(axis=0)
    cen /= np.linalg.norm(cen)
    half = np.abs(corners - cen).max() * 1.05
    box = cen + half * np.array([[-1, -1, -1], [1, 1, 1]])
    fig.add_trace(go.Scatter3d(x=box[:, 0], y=box[:, 1], z=box[:, 2], mode="markers",
                               marker=dict(size=0, opacity=0), hoverinfo="skip", showlegend=False))
    up = cen
    north = np.array([0.0, 0.0, 1.0]) - cen[2] * cen
    north /= np.linalg.norm(north)
    t = np.radians(tilt_deg)
    eye = distance * (np.cos(t) * up - np.sin(t) * north)
    fig.update_layout(scene=dict(
        xaxis=dict(visible=False, range=[box[0, 0], box[1, 0]]),
        yaxis=dict(visible=False, range=[box[0, 1], box[1, 1]]),
        zaxis=dict(visible=False, range=[box[0, 2], box[1, 2]]),
        aspectmode="cube",
        camera=dict(eye=dict(x=eye[0], y=eye[1], z=eye[2]), center=dict(x=0, y=0, z=0),
                    up=dict(x=up[0], y=up[1], z=up[2]))))


def _lines3d(V, E, **line):
    import plotly.graph_objects as go

    xyz = np.full((3 * len(E), 3), np.nan)
    xyz[0::3], xyz[1::3] = V[E[:, 0]], V[E[:, 1]]
    return go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines", line=line, hoverinfo="skip")
