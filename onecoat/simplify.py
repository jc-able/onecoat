"""Heavy models become light. Points that add little to the shape move onto a neighbour, one after the other, the least important first.

Only points of the original stay, so texture, seams and bone weights are never invented."""
import heapq

import numpy as np
from numba import njit

from .geo import weld

ROOM = 64                                                               # points with more triangles around them than this stay as they are


@njit(cache=True)
def _around(v, head, nxt, F, alive, out):
    """the corners (triangle * 3 + corner) that touch point v"""
    n, c = 0, head[v]
    while c >= 0:
        if alive[c // 3]:
            if n == ROOM:
                return -1
            out[n] = c
            n += 1
        c = nxt[c]
    return n


@njit(cache=True)
def _normal(a, b, c):
    x, y = b - a, c - a
    return np.array([x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]])


@njit(cache=True)
def _error(q, p):
    x, y, z = p
    return (q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x + q[4] * y * y + 2 * q[5] * y * z + 2 * q[6] * y + q[7] * z * z + 2 * q[8] * z + q[9])


@njit(cache=True)
def _best(u, X, F, C, T, alive, head, nxt, Q, ca, cb, near, count):
    """where point u can go at the lowest price: (price, neighbour)"""
    n = _around(u, head, nxt, F, alive, ca)
    if n <= 0:
        return np.inf, -1
    k = 0
    for i in range(n):
        f, c = ca[i] // 3, ca[i] % 3
        for s in (1, 2):
            w = F[f, (c + s) % 3]
            for j in range(k):
                if near[j] == w:
                    count[j] += 1
                    break
            else:
                near[k], count[k] = w, 1
                k += 1
    rim = 0
    for j in range(k):
        if count[j] > 2:
            return np.inf, -1
        rim += count[j] == 1
    if rim not in (0, 2):
        return np.inf, -1
    price, to = np.inf, -1
    then = np.zeros(ROOM, np.int64)
    for j in range(k):
        v = near[j]
        if rim and count[j] != 1:                                       # a point of a hem only moves along the hem
            continue
        d = X[u] - X[v]
        e = _error(Q[u] + Q[v], X[v]) + 1e-5 * (d @ d) ** 2 + 1e-12 * (d @ d)
        if e >= price:
            continue
        ok = True
        for i in range(n):                                              # every texture copy of u needs a copy of v in the same piece of the texture
            c = C[ca[i] // 3, ca[i] % 3]
            goal = -1
            for m in range(n):
                g, h = ca[m] // 3, ca[m] % 3
                if C[g, h] == c:
                    for s in (1, 2):
                        if F[g, (h + s) % 3] == v:
                            x = C[g, (h + s) % 3]
                            if goal >= 0 and goal != x:
                                ok = False
                            goal = x
            if goal < 0:
                ok = False
            if not ok:
                break
            then[i] = goal
        if not ok:
            continue
        nv = _around(v, head, nxt, F, alive, cb)                        # u and v may only share the neighbours next to their edge
        if nv < 0 or n + nv > ROOM:
            continue
        common = 0
        for i in range(k):
            w = near[i]
            if w == v:
                continue
            for m in range(nv):
                f = cb[m] // 3
                if F[f, 0] == w or F[f, 1] == w or F[f, 2] == w:
                    common += 1
                    break
        if common != count[j]:
            continue
        for i in range(n):                                              # no triangle may flip over, neither in space nor in the texture
            f, c = ca[i] // 3, ca[i] % 3
            a, b = F[f, (c + 1) % 3], F[f, (c + 2) % 3]
            if a == v or b == v:
                continue
            n0, n1 = _normal(X[u], X[a], X[b]), _normal(X[v], X[a], X[b])
            if n0 @ n1 <= 0.3 * np.sqrt((n0 @ n0) * (n1 @ n1)) + 1e-22:
                ok = False
                break
            t, p, q = T[C[f, c]], T[C[f, (c + 1) % 3]], T[C[f, (c + 2) % 3]]
            w = T[then[i]]
            a0, a1 = (p[0] - t[0]) * (q[1] - t[1]) - (p[1] - t[1]) * (q[0] - t[0]), (p[0] - w[0]) * (q[1] - w[1]) - (p[1] - w[1]) * (q[0] - w[0])
            if abs(a0) > 1e-12 and a0 * a1 <= 0:
                ok = False
                break
        if ok:
            price, to = e, v
    return price, to


@njit(cache=True)
def _run(X, F, C, T, target):
    n, m = len(X), len(F)
    alive = np.ones(m, np.bool_)
    head, nxt = np.full(n, -1), np.full(3 * m, -1)
    Q = np.zeros((n, 10))
    for f in range(m):
        for k in range(3):
            c, v = 3 * f + k, F[f, k]
            nxt[c], head[v] = head[v], c
        a = _normal(X[F[f, 0]], X[F[f, 1]], X[F[f, 2]])
        area = np.sqrt(a @ a)
        if area < 1e-14:
            continue
        a /= area
        d = -(a @ X[F[f, 0]])
        q = np.array([a[0] * a[0], a[0] * a[1], a[0] * a[2], a[0] * d, a[1] * a[1], a[1] * a[2], a[1] * d, a[2] * a[2], a[2] * d, d * d]) * area
        for k in range(3):
            Q[F[f, k]] += q
    ca, cb, cc, near, count = np.zeros(ROOM, np.int64), np.zeros(ROOM, np.int64), np.zeros(ROOM, np.int64), np.zeros(2 * ROOM, np.int64), np.zeros(2 * ROOM, np.int64)
    for f in range(m):                                                  # hems keep their line
        for k in range(3):
            u, v = F[f, k], F[f, (k + 1) % 3]
            r = _around(u, head, nxt, F, alive, ca)
            if r < 0:
                continue
            both = 0
            for i in range(r):
                g = ca[i] // 3
                both += F[g, 0] == v or F[g, 1] == v or F[g, 2] == v
            if both == 1:
                e = X[v] - X[u]
                a = _normal(X[F[f, 0]], X[F[f, 1]], X[F[f, 2]])
                a = np.array([e[1] * a[2] - e[2] * a[1], e[2] * a[0] - e[0] * a[2], e[0] * a[1] - e[1] * a[0]])
                s = np.sqrt(a @ a)
                if s < 1e-18:
                    continue
                a /= s
                d = -(a @ X[u])
                q = np.array([a[0] * a[0], a[0] * a[1], a[0] * a[2], a[0] * d, a[1] * a[1], a[1] * a[2], a[1] * d, a[2] * a[2], a[2] * d, d * d]) * (e @ e) * 4
                Q[u] += q
                Q[v] += q
    stamp, goal = np.zeros(n, np.int64), np.full(n, -1)
    heap = [(np.inf, -1, 0)]
    for u in range(n):
        p, v = _best(u, X, F, C, T, alive, head, nxt, Q, ca, cb, near, count)
        if v >= 0:
            goal[u] = v
            heapq.heappush(heap, (p, u, 0))
    left = m
    while left > target:
        p, u, s = heapq.heappop(heap)
        if u < 0:
            break
        if s != stamp[u] or goal[u] < 0:
            continue
        v = goal[u]
        r = _around(u, head, nxt, F, alive, ca)
        for i in range(r):                                              # which copy of v replaces this copy of u
            c, to = C[ca[i] // 3, ca[i] % 3], -1
            for j in range(r):
                g, h = ca[j] // 3, ca[j] % 3
                if C[g, h] == c or c < 0:
                    for q in (1, 2):
                        if F[g, (h + q) % 3] == v:
                            to = C[g, (h + q) % 3]
            cc[i] = to
        for i in range(r):
            f, k = ca[i] // 3, ca[i] % 3
            if F[f, (k + 1) % 3] == v or F[f, (k + 2) % 3] == v:
                alive[f] = False
                left -= 1
            else:
                F[f, k], C[f, k] = v, cc[i]
        nv = _around(v, head, nxt, F, alive, cb)
        head[v] = -1
        for i in range(nv):
            nxt[cb[i]], head[v] = head[v], cb[i]
        for i in range(r):
            if alive[ca[i] // 3]:
                nxt[ca[i]], head[v] = head[v], ca[i]
        head[u], goal[u] = -1, -1
        Q[v] += Q[u]
        r = _around(v, head, nxt, F, alive, cc)
        ring = {v}
        for i in range(max(r, 0)):
            for k in range(3):
                ring.add(F[cc[i] // 3, k])
        for w in ring:
            stamp[w] += 1
            p, to = _best(w, X, F, C, T, alive, head, nxt, Q, ca, cb, near, count)
            goal[w] = to
            if to >= 0:
                heapq.heappush(heap, (p, w, stamp[w]))
    return alive


def simplify(m, target):
    """m: a model with V, F, UV, mat and perhaps JI, JW. It gets at most about target triangles. Returns how many it had before"""
    before = len(m.F)
    first, inv = weld(m.V, 1e-6 * np.ptp(m.V, axis=0).max())
    used = np.zeros(len(m.V), int)
    used[m.F] = m.mat[:, None] + 2
    _, copy, same = np.unique(np.c_[inv, np.round(m.UV * 1e5).astype(np.int64), used], axis=0, return_index=True, return_inverse=True)   # flat shaded files split every triangle
    C = same.ravel()[m.F].astype(np.int64)
    X = m.V[first] - m.V.mean(0)
    X = X / np.ptp(X, axis=0).max()
    F = inv[m.F].astype(np.int64)
    ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    F, C, mat = F[ok].copy(), C[ok].copy(), m.mat[ok]
    alive = _run(X, F, C, m.UV[copy].astype(float), target)
    keep, new = np.unique(C[alive], return_inverse=True)
    v = copy[keep]
    m.F, m.mat = new.reshape(-1, 3), mat[alive]
    m.V, m.UV = m.V[v], m.UV[v]
    if getattr(m, "JI", None) is not None:
        m.JI, m.JW = m.JI[v], m.JW[v]
    return before
