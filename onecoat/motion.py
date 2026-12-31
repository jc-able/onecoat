"""Moves heroes and clothes, and finds out what can be seen while they move."""
import copy

import numpy as np

from .garment import BETA, skin_samples
from .geo import *
from .glb import TO_OURS
from .fit import solid
from .hero import mannequin

EYES = 26                                                                # directions every triangle looks into


def moves(h, G):
    """frames of a clip (frames, bones, 4, 4) -> how every bone moves a point, in our axes (frames, bones, 3, 4)"""
    R = np.eye(4)
    R[:3, :3] = TO_OURS
    return (R @ (G @ np.linalg.inv(h.S.G)) @ R.T)[..., :3, :]


def pose(X, JI, JW, M):
    A = np.einsum("vk,vkij->vij", JW, M[JI])
    return np.einsum("vij,vj->vi", A[:, :, :3], X) + A[:, :, 3]


def moments(h, count=12):
    """a few moments of the animations that differ as much as possible, the rest pose first. Gives the movements and the animation each one comes from"""
    rest = h.S.G[None]
    if not h.clips:
        return moves(h, rest), [""]
    parts = {n: G[:: max(1, len(G) // 40)] for n, G in h.clips.items()}
    F = np.concatenate([rest, *parts.values()])
    names = [""] + [n for n, G in parts.items() for _ in G]
    f = F[:, :, :3, :3].reshape(len(F), -1)
    pick, far = [0], np.linalg.norm(f - f[0], axis=1)
    while len(pick) < min(count, len(F)):
        pick.append(int(far.argmax()))
        far = np.minimum(far, np.linalg.norm(f - f[pick[-1]], axis=1))
    return moves(h, F[pick]), [names[i] for i in pick]


def open_sky(c, n, blockers, count=EYES):
    """for every spot: how much of what lies in front of it is free (0 = completely covered, 1 = nothing in the way)"""
    a = np.where(np.abs(n[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    x = np.cross(a, n)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    y = np.cross(n, x)
    free, total = np.zeros(len(c)), 0.0
    for d in directions(count):
        if d[2] < 0.1:
            continue
        w = x * d[0] + y * d[1] + n * d[2]
        blocked = np.zeros(len(c), bool)
        for b in blockers:
            k = np.where(~blocked)[0]
            if len(k):
                blocked[k] = np.isfinite(b.hit(c[k] + n[k] * 0.0008, w[k])[0])
        free += d[2] * ~blocked
        total += d[2]
    return free / total


class Stage:
    """one hero in all its moments; remembers the moved bodies"""

    def __init__(self, h, count=12):
        self.h = h
        self.M, self.names = moments(h, count)
        JI, JW = h.JI[h.first], h.JW[h.first]
        self.body = [pose(h.Vw, JI, JW, M) for M in self.M]
        self.rays = [Rays(B, h.Fgood) for B in self.body]
        self.good = np.where((h.Fw[:, 0] != h.Fw[:, 1]) & (h.Fw[:, 1] != h.Fw[:, 2]) & (h.Fw[:, 0] != h.Fw[:, 2]))[0]

    def garment(self, f):
        return [pose(f.X, f.JI, f.JW, M) for M in self.M]

    def hidden_skin(self, g, f, limit=0.03, margin=0.016):
        """triangles of the hero that nobody sees while the garment is worn, in none of the moments. A strip along the openings stays"""
        h = self.h
        hide = np.ones(len(h.Fgood), bool)
        c0 = self.body[0][h.Fgood].mean(1)
        inside = np.zeros(len(h.Fgood), bool)
        if g.replaces:
            solid(h, g.slot)
            inside = np.isin(h.nearpart[h.Fgood], g.replaces).all(1)
        for X, B, own in zip(self.garment(f), self.body, self.rays):
            i = np.where(hide)[0]
            if not len(i):
                break
            T = h.Fgood[i]
            c, n = B[T].mean(1), face_normals(B, T)
            hide[i[open_sky(c, n, [Rays(X, g.Fw), own]) > limit]] = False
        hide |= inside
        if hide.any() and not hide.all():
            d, _ = cKDTree(c0[~hide]).query(c0[hide], workers=-1)
            hide[np.where(hide)[0][d < margin * h.size]] = False
        out, self.locked = np.zeros(len(h.F), bool), np.zeros(len(h.F), bool)
        out[self.good] = hide
        self.locked[self.good] = hide & inside                                                                # a hand inside a glove stays away, whatever the check says
        return out


ROOM = dict(Upper=0.026, Lower=0.012, Feet=0.012, Hands=0.012)           # a garment on top gives way to the one below it by this much at most
FIRST = dict(Upper=0.004, Hands=0.004)                                   # small lead for the question who is on top


def bulk(g):
    """how far a garment stands off, for every spot of the skin of the mannequin (0 = the garment is not there)"""
    if not hasattr(g, "bulk"):
        S = skin_samples()[0]
        t = np.zeros(len(S.p))
        k = g.height < 0.1
        np.maximum.at(t, g.anchor[k], g.height[k])
        d, i = cKDTree(S.p).query(S.p, k=14, workers=-1)
        near = (d < 0.026) & (np.einsum("ijk,ik->ij", S.n[i], S.n) > 0.2)
        g.bulk = np.where(near, t[i], 0).max(1)
    return g.bulk


def hem(there, high=0.045):
    """the last centimetres above the lower end of a garment, all around the body"""
    S = skin_samples()[0]
    P = S.p
    if not there.any() or there.all():
        return there & False
    d, i = cKDTree(P[~there]).query(P)
    return there & (d < high) & (P[~there][i][:, 2] < P[:, 2] - 0.25 * d) & (np.abs(P[:, 0]) < 0.3)


def closed(there, gap=0.035, margin=0.012):
    """the area a boot or glove covers, gaps between straps included, a little smaller at the ends"""
    P = skin_samples()[0].p
    if not there.any() or there.all():
        return there
    full = cKDTree(P[there]).query(P)[0] < gap
    return full & (cKDTree(P[~full]).query(P)[0] > gap + margin) if not full.all() else full


def order(garments):
    """who is worn above whom: [(inner, outer)]. The bulkier garment is on top. The same for every hero"""
    out, names = [], sorted(n for n, g in garments.items() if g.slot not in BETA)
    for i, a in enumerate(names):
        for b in names[:i]:
            A, B = garments[a], garments[b]
            if A.slot == B.slot:
                continue
            ta, tb = bulk(A), bulk(B)
            both = (ta > 0) & (tb > 0)
            if both.sum() < 25:
                continue
            ha, hb = np.median(ta[both]) + FIRST.get(A.slot, 0), np.median(tb[both]) + FIRST.get(B.slot, 0)
            if {A.slot, B.slot} == {"Upper", "Lower"}:                                                        # shirts and coats hang over trousers, but a skirt that stands off goes over the coat
                (tu, tl) = (ta, tb) if A.slot == "Upper" else (tb, ta)
                end = hem(tu > 0) & (tl > 0)
                stands = np.median(tl[end]) if end.sum() > 8 else 0
                upper = stands < max(np.median(tu[end]) if end.any() else 0, ROOM["Upper"]) + 0.012
                ha, hb = (float(upper), float(not upper)) if A.slot == "Upper" else (float(not upper), float(upper))
            elif {A.slot, B.slot} == {"Feet", "Lower"}:                                                       # trousers go into the boots, unless they are really wide
                wide = np.median((ta if A.slot == "Lower" else tb)[both]) > 0.034
                ha, hb = (float(wide), float(not wide)) if A.slot == "Lower" else (float(not wide), float(wide))
            out.append((b, a) if ha >= hb else (a, b))
    return out


def room(name, garments, pairs):
    """how much further (metres) every point of a garment has to stand off to leave space for what is worn below it"""
    g = garments[name]
    need = np.zeros(len(skin_samples()[0].p))
    for low, top in pairs:
        if top == name:
            need = np.maximum(need, np.minimum(bulk(garments[low]) + 0.003, ROOM.get(g.slot, 0.012) if garments[low].slot != "Hands" else 0.012))
    more = np.maximum(need[g.anchor] - g.clear, 0) * (g.height < 0.12) * g.free
    if not more.any():
        return 0.0
    A = adjacency(len(g.X), g.Fw, g.links)
    return np.maximum(smooth(more, A, 12, 0.5), 0) * np.where(g.clear < 0.6 * g.clear.max(), 0.6, 1.0)          # what is left of a lining stays below


def tucked(f, others):
    """the garment as it looks together with the others: trousers in boots or under a coat and sleeves in gloves are drawn in. Where two of them draw it in, the stronger one counts"""
    X = [f.tuck[n] for n in others if n in getattr(f, "tuck", {})]
    if not X:
        return f
    g = copy.copy(f)
    g.X = np.stack(X)[np.linalg.norm(np.stack(X) - f.X, axis=2).argmax(0), np.arange(len(f.X))]
    return g


def tuck(h, garments, fits, low, top):
    """the points of the inner garment, drawn in so far that it goes into the outer one. None if there is nothing to do"""
    g, f, man, S = garments[low], fits[low], mannequin(), skin_samples()[0]
    air = 0.012 if garments[top].slot in ("Upper", "Lower") else 0.005                                        # a coat swings over the trousers, a boot does not
    T = man.F[S.tri]
    P = np.einsum("ij,ijk->ik", S.bar, h.T[T])                                                               # the skin of this hero
    N = np.einsum("ij,ijk->ik", S.bar, vertex_normals(h.T, man.F)[T])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    off = f.X - P[g.anchor]
    d = np.linalg.norm(off, axis=1)
    cloth = d < 0.07 * h.size                                                                                 # a skirt that hangs further away is not meant
    area = closed(bulk(garments[top]) > 0, margin=0.0)
    if not cloth.any() or not (area[g.anchor] & cloth).any():
        return None
    k = np.where(area)[0]
    t = Rays(fits[top].X, garments[top].Fw).hit(P[k], N[k], 0.12)[0]                                          # how much room there is in the boot
    k, t = k[np.isfinite(t)], t[np.isfinite(t)]
    if len(k) < 20:
        return None
    room = np.maximum(t - air * h.size, 0.002)
    tree = cKDTree(P[k])
    room = np.minimum(room, room[tree.query(P[k], k=min(12, len(k)))[1]].min(1))
    limit = np.full(len(P), np.inf)
    near = np.where(tree.query(P)[0] < 0.14 * h.size)[0]
    for part in np.array_split(near, max(1, len(near) * len(k) // 4_000_000)):                                # above the boot the cloth gets its own width back little by little
        limit[part] = (room + 0.55 * np.linalg.norm(P[part, None] - P[None, k], axis=2)).min(1)
    thick = np.zeros(len(P))
    np.maximum.at(thick, g.anchor[cloth], d[cloth])
    dist, i = cKDTree(S.p).query(S.p, k=14, workers=-1)
    thick = np.where(dist < 0.026, thick[i], 0).max(1)
    share = np.minimum(1, limit / np.maximum(thick, 1e-6))[g.anchor]
    share = 1 - (1 - share) * np.clip((0.10 * h.size - d) / (0.03 * h.size), 0, 1)
    A = adjacency(len(g.X), g.Fw, g.links)
    share = np.minimum(1, smooth(share, A, 6, 0.5))
    if ((1 - share) * d).max() < 0.002:
        return None
    return P[g.anchor] + off * share[:, None]


def under(h, garments, fits, skin, pairs):
    """{(inner, outer): triangles of the inner garment to leave out}, because the outer one covers them or because they would come through it"""
    man, out = mannequin(), {}
    S = skin_samples()[0]
    centre = cKDTree(h.V[h.F].mean(1))
    spot, at = {}, {}
    for n in {n for p in pairs for n in p}:
        g = garments[n]
        net = np.einsum("ij,ijk->ik", S.bar[g.anchor], h.T[man.F[S.tri[g.anchor]]])                             # the spot of the skin every point belongs to
        spot[n] = net[g.Fw].mean(1)
        at[n] = centre.query(spot[n], workers=-1)[1]
    for low, top in pairs:
        g, f, X = garments[low], tucked(fits[low], [top]), fits[top].X
        hide = skin[top][at[low]].copy()
        into = top in getattr(fits[low], "tuck", {})
        if garments[top].slot == "Upper" and garments[low].slot == "Lower":
            hide &= ~hem(bulk(garments[top]) > 0, 0.075)[g.anchor[g.Fw]].any(1)                               # a coat swings: what is just above its hem may be seen from below
        c = f.X[g.Fw].mean(1)
        to = spot[low] - c
        far = np.linalg.norm(to, axis=1)
        k = np.where(far > 0.001)[0]
        t, tri = Rays(X, garments[top].Fw).hit(c[k], to[k] / far[k, None], far[k])
        N = face_normals(X, garments[top].Fw)
        outside = np.isfinite(t) & (np.einsum("ij,ij->i", N[np.maximum(tri, 0)], to[k]) < 0) & (t < 0.05)
        hide[k[outside]] = True                                                                               # the outer cloth runs between this triangle and the skin
        if garments[top].slot in ("Feet", "Hands"):
            deep = closed(bulk(garments[top]) > 0, margin=0.03 if into else 0.012)[g.anchor[g.Fw]].all(1)
            hide = deep if into else deep | hide                                                              # what is tucked in may be seen a few centimetres deep
        if hide.any() or np.isfinite(cKDTree(X).query(f.X, distance_upper_bound=0.04 * h.size)[0]).any():      # two garments that come close to each other are checked, also when nothing has to be hidden
            out[low, top] = hide
    return out


def groups(masks, n):
    """masks: {name: triangles to hide}. Triangles that are always hidden together get one number (0 = never hidden)"""
    if not masks:
        return np.zeros(n, int), {}
    sig = np.stack(list(masks.values()), 1)
    u, inv = np.unique(sig, axis=0, return_inverse=True)
    order = np.argsort(u.any(1), kind="stable")                                                                # the row without any mark first
    rank = np.empty(len(u), int)
    rank[order] = np.arange(len(u)) + (0 if not u.any(1).all() else 1)
    return rank[inv.ravel()], {name: sorted(int(rank[k]) for k in np.where(u[:, j])[0]) for j, name in enumerate(masks)}
