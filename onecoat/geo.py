"""Geometry helpers. Everything is plain numpy arrays: V = points (n, 3), F = triangles (m, 3), metres, Z up, facing -Y."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree


def face_normals(V, F, unit=True):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20) if unit else n


def vertex_normals(V, F):
    fn = face_normals(V, F, unit=False)
    n = np.zeros_like(V)
    for i in range(3):
        np.add.at(n, F[:, i], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def edges(F):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    return np.unique(e, axis=0)


def adjacency(n, F, extra=None):
    e = edges(F)
    if extra is not None and len(extra):
        e = np.concatenate([e, extra])
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1
    return A


def averaging(A):
    """matrix that replaces every value by the mean of its neighbours"""
    return sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


def smooth(X, A, times=1, strength=0.5, mask=None):
    D = averaging(A)
    for _ in range(times):
        Y = X + strength * (D @ X - X)
        X = Y if mask is None else np.where(mask[:, None] if X.ndim == 2 else mask, Y, X)
    return X


def grow(A, mask, times=1):
    for _ in range(times):
        mask = mask | (A @ mask.astype(float) > 0)
    return mask


def components(n, F):
    g = sp.coo_matrix((np.ones(3 * len(F)), (F.T.ravel(), np.roll(F, -1, 1).T.ravel())), shape=(n, n))
    return connected_components(g, directed=False)


def face_pairs(F):
    """pairs of faces that share an edge"""
    e = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1).reshape(-1, 2), 1)
    k = e[:, 0].astype(np.int64) * (F.max() + 1) + e[:, 1]
    o = np.argsort(k, kind="stable")
    same = k[o][1:] == k[o][:-1]
    f = np.repeat(np.arange(len(F)), 3)[o]
    return np.stack([f[:-1][same], f[1:][same]], 1)


def border_edges(F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    s = np.sort(e, 1)
    _, i, c = np.unique(s, axis=0, return_index=True, return_counts=True)
    return e[i[c == 1]]


def weld(V, tol=1e-5):
    """vertices at the same spot belong together (files split them at texture seams): V[first] are the real points, inv maps every vertex to one"""
    _, first, inv = np.unique(np.round(V / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    return first, inv.ravel()


def rot_between(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), a @ b
    if c < -0.9999:
        return -np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def axis_angle(axis, degrees):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.radians(degrees)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


class Surface:
    """Dense samples of a triangle mesh for fast questions like: what is the closest point, and am I inside or outside?"""

    def __init__(self, V, F, count=120000, keep=None, seed=0):
        self.V, self.F = np.asarray(V, float), np.asarray(F)
        vn = vertex_normals(self.V, self.F)
        faces = np.arange(len(self.F)) if keep is None else np.where(keep)[0]
        area = np.linalg.norm(face_normals(self.V, self.F[faces], unit=False), axis=1)
        rng = np.random.default_rng(seed)
        times = np.maximum(1, np.floor(area / max(area.sum(), 1e-12) * count + rng.random(len(area))).astype(int))
        self.tri = np.repeat(faces, times)
        a, b = np.sqrt(rng.random(len(self.tri))), rng.random(len(self.tri))
        self.bar = np.stack([1 - a, a * (1 - b), a * b], 1)
        self.p = np.einsum("ij,ijk->ik", self.bar, self.V[self.F[self.tri]])
        n = np.einsum("ij,ijk->ik", self.bar, vn[self.F[self.tri]])
        self.n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.tree = cKDTree(self.p)

    def closest(self, X, N=None, k=12, cos=0.3):
        """distance and index of the closest sample whose normal agrees with N"""
        d, i = self.tree.query(X, k=k, workers=-1)
        if N is None:
            return d[:, 0], i[:, 0]
        ok = np.einsum("ijk,ik->ij", self.n[i], N) > cos
        j, r = np.where(ok.any(1), ok.argmax(1), 0), np.arange(len(X))
        return np.where(ok.any(1), d[r, j], np.inf), i[r, j]

    def signed(self, X, k=6):
        """signed distance (positive = outside), normal there, index of the closest sample"""
        d, i = self.tree.query(X, k=k, workers=-1)
        w = 1 / np.maximum(d, 1e-5) ** 2
        n = np.einsum("ij,ijk->ik", w, self.n[i])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        s = np.einsum("ij,ij->i", X - self.p[i[:, 0]], n)
        far = np.abs(s) < 0.5 * d[:, 0]
        return np.where(far, np.where(s < 0, -1, 1) * d[:, 0], s), n, i[:, 0]


def laplacian(V, F, power=1.0, extra=None):
    e = edges(F)
    if extra is not None and len(extra):
        e = np.concatenate([e, extra])
    w = 1 / np.maximum(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), 1e-4) ** power
    n = len(V)
    A = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    return sp.eye(n) - sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-12)) @ A


def solve(K, n, terms, tiny=1e-9):
    """smallest bending energy K while every (index, weight, wish) term pulls its points"""
    w, rhs = np.zeros(n), np.zeros((n, 3))
    for idx, weight, wish in terms:
        np.add.at(w, idx, weight)
        np.add.at(rhs, idx, weight[:, None] * wish)
    return splu((K + sp.diags(w + tiny)).tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True)).solve(rhs)


def rbf_warp(P, Q, X, soft=0.0):
    """smooth movement of all space that takes the points P to Q"""
    n = len(P)
    K = np.linalg.norm(P[:, None] - P[None], axis=2) - soft * np.eye(n)
    A = np.c_[np.ones(n), P]
    c = np.linalg.lstsq(np.block([[K, A], [A.T, np.zeros((4, 4))]]), np.r_[Q - P, np.zeros((4, 3))], rcond=1e-10)[0]
    return X + np.linalg.norm(X[:, None] - P[None], axis=2) @ c[:n] + np.c_[np.ones(len(X)), X] @ c[n:]


class Rays:
    """Ray casting against a triangle mesh (Intel Embree)."""

    def __init__(self, V, F):
        from embreex import rtcore_scene
        from embreex.mesh_construction import TriangleMesh
        self.scene = rtcore_scene.EmbreeScene()
        self.keep = TriangleMesh(self.scene, np.asarray(V, np.float32)[np.asarray(F)])

    def hit(self, origin, direction, limit=1e3):
        """distance to the first hit (inf = nothing) and the triangle that was hit (-1 = none)"""
        o, d = np.asarray(origin, np.float32), np.asarray(direction, np.float32)
        r = self.scene.run(o, np.ascontiguousarray(np.broadcast_to(d, o.shape)), output=1)
        t = np.where(r["geomID"] >= 0, r["tfar"], np.inf)
        far = t > limit
        return np.where(far, np.inf, t), np.where(far, -1, r["primID"])


def orient(V, F):
    """makes neighbouring triangles face the same way; every connected piece keeps the direction most of its area has"""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    f = np.tile(np.arange(len(F)), 3)
    key = np.sort(e, 1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    e, f, key = e[order], f[order], key[order]
    start = np.r_[True, (key[1:] != key[:-1]).any(1)]
    group = np.cumsum(start) - 1
    two = np.bincount(group)[group] == 2
    i = np.where(two & start)[0]
    a, b, same = f[i], f[i + 1], e[i, 0] == e[i + 1, 0]                                                       # same direction along the shared edge = one of the two is flipped
    n = len(F)
    # two copies of every triangle (as it is, flipped); joined copies agree with each other
    A = sp.coo_matrix((np.ones(2 * len(a)), (np.r_[a, a + n], np.r_[np.where(same, b + n, b), np.where(same, b, b + n)])), shape=(2 * n, 2 * n))
    _, lab = connected_components(A, directed=False)
    area = np.linalg.norm(face_normals(V, F, unit=False), axis=1)
    weight = np.bincount(lab[:n], weights=area, minlength=lab.max() + 1)
    flip = weight[lab[n:]] > weight[lab[:n]]
    F = F.copy()
    F[flip] = F[flip][:, ::-1]
    return F, flip


def refine(X, Fw, F, longest):
    """splits all edges longer than the limit. Returns the new triangles and, for new points, the two old points each one lies between"""
    pw, pv, nw, nv = [], [], len(X), int(F.max()) + 1
    X = X.copy()
    src = np.arange(len(F))
    for _ in range(8):
        ew = np.stack([Fw, np.roll(Fw, -1, 1)], 2)
        long = np.linalg.norm(X[ew[..., 0]] - X[ew[..., 1]], axis=2) > longest
        if not long.any():
            break
        ev = np.stack([F, np.roll(F, -1, 1)], 2)
        kw, iw = np.unique(np.sort(ew[long], 1), axis=0, return_inverse=True)
        kv, iv = np.unique(np.sort(ev[long], 1), axis=0, return_inverse=True)
        mw, mv = np.full(Fw.shape, -1), np.full(F.shape, -1)
        mw[long], mv[long] = nw + iw.ravel(), nv + iv.ravel()
        X = np.concatenate([X, (X[kw[:, 0]] + X[kw[:, 1]]) / 2])
        pw.append(kw), pv.append(kv)
        nw, nv = nw + len(kw), nv + len(kv)
        out = [[], [], []]
        count = long.sum(1)

        def add(pick, *corners):
            for tri in corners:
                out[0].append(np.stack([c[0][pick] for c in tri], 1)), out[1].append(np.stack([c[1][pick] for c in tri], 1)), out[2].append(src[pick])

        k = count == 0
        P = [(Fw[:, j], F[:, j]) for j in range(3)]
        M = [(mw[:, j], mv[:, j]) for j in range(3)]
        add(k, (P[0], P[1], P[2]))
        for j in range(3):
            a, b, c = P[j], P[(j + 1) % 3], P[(j + 2) % 3]
            p, q = M[j], M[(j + 1) % 3]
            add((count == 1) & long[:, j], (a, p, c), (p, b, c))
            add((count == 2) & long[:, j] & long[:, (j + 1) % 3], (p, b, q), (a, p, q), (a, q, c))
        add(count == 3, (P[0], M[0], M[2]), (M[0], P[1], M[1]), (M[2], M[1], P[2]), (M[0], M[1], M[2]))
        Fw, F, src = np.concatenate(out[0]), np.concatenate(out[1]), np.concatenate(out[2])
    return X, Fw, F, src, pw, pv


def directions(n):
    """n directions spread evenly over the upper half of a sphere"""
    k = np.arange(n) + 0.5
    phi, z = np.pi * (1 + 5 ** 0.5) * k, 1 - k / n
    return np.stack([np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z], 1)
