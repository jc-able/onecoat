"""Moves heroes and clothes, and finds out what can be seen while they move."""
import copy
import re

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

from .garment import BETA, skin_samples
from .geo import *
from .glb import TO_OURS
from .fit import above, around, below_bone, depth, map_tube, solid, tube
from .hero import PARTS, mannequin

EYES = 26                                                                # directions every triangle looks into
THROUGH = 0.003                                                          # skin that comes through a cloth by less than this counts as covered
IDLE = re.compile("idle|stand|breath", re.I)                             # names of animations in which the hero just stands there


def moves(h, G):
    """frames of a clip (frames, bones, 4, 4) -> how every bone moves a point, in our axes (frames, bones, 3, 4)"""
    R = np.eye(4)
    R[:3, :3] = TO_OURS
    return (R @ (G @ np.linalg.inv(h.S.G)) @ R.T)[..., :3, :]


def pose(X, JI, JW, M):
    A = np.einsum("vk,vkij->vij", JW, M[JI])
    return np.einsum("vij,vj->vi", A[:, :, :3], X) + A[:, :, 3]


def moments(h, count=12, more=6):
    """a few moments of the animations that differ as much as possible, the rest pose first and the calm stand last, because people look at that one the most. Gives the movements, the animation each one comes from, and some more movements in between"""
    rest = h.S.G[None]
    if not h.clips:
        return moves(h, rest), [""], []
    parts = {n: G[:: max(1, len(G) // 40)] for n, G in h.clips.items()}
    F = np.concatenate([rest, *parts.values()])
    names = [""] + [n for n, G in parts.items() for _ in G]
    f = F[:, :, :3, :3].reshape(len(F), -1)
    calm = [names.index(n) for n in h.clips if IDLE.search(n)][:1]
    pick, far = [0], np.linalg.norm(f[:, None] - f[[0] + calm], axis=2).min(1)
    while len(pick) < count + more and far.max() > 0.25:
        pick.append(int(far.argmax()))
        far = np.minimum(far, np.linalg.norm(f - f[pick[-1]], axis=1))
    pick, between = pick[:count] + calm, pick[count:]
    return moves(h, F[pick]), [names[i] for i in pick], moves(h, F[between])


def open_sky(c, n, blockers, count=EYES):
    """for every spot: how much of what lies in front of it is free (0 = completely covered, 1 = nothing in the way). blockers: rays, or (rays, how far above the spot they start)"""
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
            b, start = b if isinstance(b, tuple) else (b, 0.0008)
            k = np.where(~blocked)[0]
            if len(k):
                blocked[k] = np.isfinite(b.hit(c[k] + n[k] * start, w[k])[0])
        free += d[2] * ~blocked
        total += d[2]
    return free / total


class Stage:
    """one hero in all its moments; remembers the moved bodies"""

    def __init__(self, h, count=12):
        self.h = h
        self.M, self.names, self.between = moments(h, count)
        JI, JW = h.JI[h.first], h.JW[h.first]
        self.body = [pose(h.Vw, JI, JW, M) for M in self.M]
        self.body_between = [pose(h.Vw, JI, JW, M) for M in self.between]
        self.rays = [Rays(B, h.Fgood) for B in self.body]
        self.good = np.where((h.Fw[:, 0] != h.Fw[:, 1]) & (h.Fw[:, 1] != h.Fw[:, 2]) & (h.Fw[:, 0] != h.Fw[:, 2]))[0]

    def garment(self, f, between=False):
        return [pose(f.X, f.JI, f.JW, M) for M in (self.between if between else self.M)]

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
            hide[i[open_sky(c, n, [(Rays(X, g.Fw), -THROUGH * h.size), own]) > limit]] = False
        hide |= inside
        if hide.any() and not hide.all():
            d, _ = cKDTree(c0[~hide]).query(c0[hide], workers=-1)
            hide[np.where(hide)[0][d < margin * h.size]] = False
            edge = np.zeros(len(h.Vw), bool)                                                                  # large triangles reach further than that: no corner of what is left out may be seen
            edge[h.Fgood[~hide]] = True
            hide &= ~edge[h.Fgood].any(1) | inside
        out, self.locked = np.zeros(len(h.F), bool), np.zeros(len(h.F), bool)
        out[self.good] = hide
        self.locked[self.good] = hide & inside                                                                # a hand inside a glove stays away, whatever the check says
        return out


ROOM = dict(Upper=0.026, Lower=0.012, Feet=0.012, Hands=0.012)           # a garment on top gives way to the one below it by this much at most
FIRST = dict(Upper=0.004, Hands=0.004)                                   # small lead for the question who is on top


def part_of_garment(g):
    """the part of the body every triangle of a garment lies on"""
    man = mannequin()
    S = skin_samples()[0]
    return man.part[man.F[S.tri[g.anchor[g.Fw[:, 0]]]]].max(1)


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


def draw_in(h, g, f, outer, over, air):
    """the points of a garment drawn in towards the skin, so far that it goes into the outer one: X, how much of its distance to the skin is left, that distance before"""
    man, S = mannequin(), skin_samples()[0]
    T = man.F[S.tri]
    P = np.einsum("ij,ijk->ik", S.bar, h.T[T])                                                               # the skin of this hero
    N = np.einsum("ij,ijk->ik", S.bar, vertex_normals(h.T, man.F)[T])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    off = f.X - P[g.anchor]
    d = np.linalg.norm(off, axis=1)
    cloth = d < 0.07 * h.size                                                                                 # cloth that hangs further away is not meant
    area = closed(bulk(outer) > 0, margin=0.0)
    if not cloth.any() or not (area[g.anchor] & cloth).any():
        return None
    k = np.where(area)[0]
    t = Rays(over.X, outer.Fw).hit(P[k], N[k], 0.12)[0]                                                       # how much room there is in the boot
    k, t = k[np.isfinite(t)], t[np.isfinite(t)]
    if len(k) < 20:
        return None
    room = np.maximum(t - air, 0.002)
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
    share = np.minimum(1, smooth(share, adjacency(len(g.X), g.Fw, g.links), 6, 0.5))
    return P[g.anchor] + off * share[:, None], share, d, lambda x: x


def draw_in_skirt(h, g, f, outer, over, air, count=120, slope=0.25):
    """the same for a skirt. It does not lie on the skin: it is drawn in towards a tube around the body, all of its layers alike, and hangs down from the edge of the upper garment"""
    t = tube(h, True)
    side, far, row = around(t, f.X)
    low = int(row.min())
    n = int(np.ceil(row.max())) + 2 - low
    r, a = np.repeat(np.arange(n), count), np.tile(np.arange(count) / count, n)                              # a net of points around the body
    way = lambda a: np.stack([np.cos(a * 2 * np.pi), np.sin(a * 2 * np.pi), 0 * a], 1)
    R, N = map_tube(t.r, r + low, a), way(a)
    P = N * R[:, None] + np.c_[np.tile(t.c[0], (len(r), 1)), t.low + (r + low + 0.5) * t.step]
    cell = np.round(row - low).astype(int).clip(0, n - 1) * count + np.round(side * count).astype(int) % count
    net = lambda x, f, size: f(x.reshape(n, count), size, mode=("nearest", "wrap")).ravel()
    at = lambda x: map_tube(x.reshape(n, count), row - low, side)

    off = np.maximum(far - map_tube(t.r, row, side), 0)
    thick = np.zeros(len(P))
    np.maximum.at(thick, cell, off)
    thick = net(thick, maximum_filter, (3, 5))
    hit = Rays(over.X, outer.Fw).hit(P - 0.03 * N, N, 0.25)[0] - 0.03                                        # a hollow of the body lies inside the tube
    under = np.isfinite(hit)
    if under.sum() < 20:
        return None
    into = np.where(under, thick - np.maximum(np.where(under, hit, 0) - air, 0.002), 0)                      # so far does the skirt come through
    k = np.where(into > 0.001)[0]
    if not len(k):
        return None
    most = np.zeros(len(P))
    for part in np.array_split(np.arange(len(P)), max(1, len(P) * len(k) // 4_000_000)):                     # below the edge it gets its own width back little by little
        most[part] = (into[k] - slope * np.linalg.norm(P[part, None] - P[None, k], axis=2)).max(1)
    least = np.minimum(0.002 + 0.3 * cKDTree(P[under]).query(P)[0], 0.012 * h.size)                          # where one can see it, the layers keep some distance
    share = 1 - np.clip(most, 0, np.maximum(thick - least, 0)) / np.maximum(thick, 1e-6)
    share = np.clip(net(net(share, minimum_filter, (3, 3)), gaussian_filter, (1.2, 1.5)), 0, 1)
    left = net(np.where(under, np.maximum(np.where(under, hit, 0) - 0.4 * air - thick * share, 0), 0.05), minimum_filter, (3, 3))

    def level(x):
        """one value for all layers at a place: the largest one around it, but not more than there is room below the upper garment"""
        most = np.zeros(len(P))
        np.maximum.at(most, cell, x)
        most = np.minimum(net(net(most, maximum_filter, (5, 7)), gaussian_filter, (1, 1.5)), left)
        return at(net(most, gaussian_filter, (0.7, 1)))

    share = at(share)
    return f.X - way(side) * (off * (1 - share))[:, None], share, off, level


def tuck(stage, garments, fits, low, top, skin):
    """the points of the inner garment, drawn in so far that it goes into the outer one. None if there is nothing to do. skin: triangles of the hero that are left out below the two"""
    h, g, f, skirt = stage.h, garments[low], fits[low], getattr(garments[low], "skirt", False)
    air = 0.012 if garments[top].slot in ("Upper", "Lower") else 0.005                                        # a coat swings over the trousers, a boot does not
    found = (draw_in_skirt if skirt else draw_in)(h, g, f, garments[top], fits[top], air * h.size)
    if found is None:
        return None
    X, share, d, level = found
    if ((1 - share) * d).max() < 0.002:
        return None
    s, N = depth(solid(h, g.slot), X)                                                                         # and it stays above the real skin of the hero, the map is not that exact
    need = np.where(share < 0.98, np.minimum(0.0035 * h.size, d) - s, 0)
    X = X + N * (np.clip(level(need), 0, 0.03) * g.free)[:, None]
    for _ in range(2):                                                                                        # where the moving body comes through, the cloth goes back towards its own width: there it was checked
        need = pushed(stage, f, X, N, np.where(share < 0.98)[0], skin) * g.free
        need = level(need) if skirt else above(g, need)
        if need.max() < 0.0005:
            break
        back = f.X - X
        X = X + back * np.minimum(1, need / np.maximum(np.linalg.norm(back, axis=1), 1e-6))[:, None]
    return X


def pushed(stage, f, X, N, v, skin, air=0.003, most=0.035):
    """how far the skin one can see comes through these points of the cloth in any of the moments. N: the way out"""
    h, far = stage.h, np.zeros(len(X))
    F = h.Fgood[~skin[stage.good]]
    if len(F) and len(v):
        v = v[cKDTree(h.Vw[F].mean(1)).query(X[v], workers=-1)[0] < 0.06 * h.size]
    if not len(F) or not len(v):
        return far
    for M, B in zip(stage.M, stage.body):
        A = np.einsum("vk,vkij->vij", f.JW[v], M[f.JI[v]])
        Y = np.einsum("vij,vj->vi", A[:, :, :3], X[v]) + A[:, :, 3]
        n = np.einsum("vij,vj->vi", A[:, :, :3], N[v])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        R, own = Rays(B, F), face_normals(B, F)
        for way in (1, -1):                                                                                   # the skin lies in front of the cloth, or closely behind it
            t, k = R.hit(Y, way * n, most * h.size if way > 0 else air * h.size)
            hit = np.isfinite(t) & (np.einsum("ij,ij->i", own[k], n) > 0.2)
            far[v[hit]] = np.maximum(far[v[hit]], way * t[hit] + air * h.size)
    return far


def looks_in(stage, g, f, top, over, hide, reach=0.14, margin=0.012, count=5):
    """triangles of the inner garment one can see below the edge of the outer one, for example where a cuirass stands off a round belly. top, over = the outer garment and how it sits"""
    c0 = f.X[g.Fw].mean(1)
    out = np.zeros(len(hide), bool)
    if not hide.any() or hide.all():
        return out
    i = np.where(hide)[0]
    i = i[cKDTree(c0[~hide]).query(c0[i], workers=-1)[0] < reach * stage.h.size]                              # further inside nobody can see anything
    for m in range(0, len(stage.M), max(1, len(stage.M) // count)):
        k = i[~out[i]]
        if not len(k):
            break
        X, Y = pose(f.X, f.JI, f.JW, stage.M[m]), pose(over.X, over.JI, over.JW, stage.M[m])
        T = X[g.Fw[k]]
        out[k[open_sky(T.mean(1), face_normals(X, g.Fw[k]), [(Rays(Y, top.Fw), -THROUGH * stage.h.size), stage.rays[m], Rays(X, g.Fw)]) > 0.015]] = True
    if out.any():
        i = np.where(hide & ~out)[0]
        out[i[cKDTree(c0[out]).query(c0[i], workers=-1)[0] < margin * stage.h.size]] = True
    return out & hide


def under(stage, garments, fits, skin, pairs):
    """{(inner, outer): triangles of the inner garment to leave out}, because the outer one covers them or because they would come through it"""
    h, man, out = stage.h, mannequin(), {}
    stage.stay = {}                                                                                           # what is deep inside a boot or a glove stays left out, whatever the check says: many trousers have shoes of their own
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
            stage.stay[low, top] = deep
        else:
            i = np.where(hide)[0]
            t = Rays(X, garments[top].Fw).hit(c[i], face_normals(f.X, g.Fw[i]), 0.3)[0]                       # where the outer one stands off, it does no harm to leave the inner one as it is
            hide[i[np.isfinite(t) & (t > 0.03 * h.size)]] = False
            hide &= ~looks_in(stage, g, f, garments[top], fits[top], hide)
        if hide.any() or np.isfinite(cKDTree(X).query(f.X, distance_upper_bound=0.04 * h.size)[0]).any():      # two garments that come close to each other are checked, also when nothing has to be hidden
            out[low, top] = hide
    return out


# ------------------------------------------------------------------ arms

SPREAD = 26                                                              # degrees an arm is swung out at most


def arms_out(h, M, angles):
    """the movements M (bones, 3, 4) with the left and the right arm swung out sideways by these angles (degrees), as the game does it"""
    M = M.copy()
    for side, a in zip(("Left", "Right"), angles):
        if not a or side + "Arm" not in h.found:
            continue
        b, a = h.found[side + "Arm"], np.radians(a) * np.sign(h.J[side + "Arm"][0])
        p, k = M[b, :, :3] @ h.J[side + "Arm"] + M[b, :, 3], below_bone(h.S, b)
        R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
        M[k, :, 3] = (M[k, :, 3] - p) @ R.T + p
        M[k, :, :3] = R @ M[k, :, :3]
    return M


def arm_room(h, G, F, air=0.010, frames=10, cell=0.025):
    """how far the arms have to swing out so that forearms and hands stay clear of wide hips and wide clothes. Meshy's animations are the same for every body. {animation: {garment, "" = the hero alone: [left, right]}} in degrees"""
    arms = [s for s in ("Left", "Right") if {s + "Arm", s + "ForeArm"} <= set(h.found)]
    size, turns, table = h.size, np.arange(0, SPREAD + 1), {}
    JI, JW, part = h.JI[h.first], h.JW[h.first], h.part
    strong = JI[np.arange(len(JI)), JW.argmax(1)]
    low = {s: np.where(np.isin(strong, below_bone(h.S, h.found[s + "ForeArm"])))[0] for s in arms}
    low = {s: v[:: max(1, len(v) // 500)] for s, v in low.items() if len(v) > 20}

    def solid_part(X, F, part, on):                                                                           # one spot for every triangle that is no arm
        k = np.where(on & ~np.isin(part, [PARTS.index(p) for p in ("armL", "armR", "handL", "handR", "head", "footL", "footR")]))[0]
        return F[k[:: max(1, len(k) // 9000)]]

    things = {"": (h.Vw, JI, JW, solid_part(h.Vw, h.Fw, part, np.ones(len(h.Fw), bool)))}
    for n, g in G.items():
        if g.slot not in ("Hands", "Feet", "Head"):
            things[n] = (F[n].X, F[n].JI, F[n].JW, solid_part(F[n].X, g.Fw, part_of_garment(g), ~F[n].off))
    for name, clip in h.clips.items():
        deep = {n: np.zeros((2, len(turns))) for n in things}                                                 # how deep the arm is inside, at worst
        for M in moves(h, clip[np.unique(np.linspace(0, len(clip) - 1, frames).astype(int))]):
            arm = {}
            for s, v in low.items():
                b = h.found[s + "Arm"]
                p = M[b, :, :3] @ h.J[s + "Arm"] + M[b, :, 3]
                side, q = np.sign(h.J[s + "Arm"][0]), pose(h.Vw[v], JI[v], JW[v], M) - p
                a = np.radians(turns)[:, None] * side
                arm[s] = side, side * (p[0] + q[:, 0] * np.cos(a) - q[:, 2] * np.sin(a)), np.broadcast_to(p[1] + q[:, 1], (len(turns), len(v))), p[2] + q[:, 0] * np.sin(a) + q[:, 2] * np.cos(a)
            for n, (X, I, W, T) in things.items():
                if not len(T):
                    continue
                u, inv = np.unique(T, return_inverse=True)
                P = pose(X[u], I[u], W[u], M)[inv.reshape(-1, 3)].mean(1)
                lo = P[:, 1:].min(0) - 2 * cell * size
                shape = tuple(((P[:, 1:].max(0) - lo) / (cell * size)).astype(int) + 3)
                at = tuple(((P[:, 1:] - lo) / (cell * size)).astype(int).T)
                for i, s in enumerate(("Left", "Right")):
                    if s not in arm:
                        continue
                    side, x, y, z = arm[s]
                    wide = np.full(shape, -9.0)
                    np.maximum.at(wide, at, side * P[:, 0])
                    wide = maximum_filter(wide, 3)
                    a, b = ((y - lo[0]) / (cell * size)).astype(int), ((z - lo[1]) / (cell * size)).astype(int)
                    into = np.where((a >= 0) & (b >= 0) & (a < shape[0]) & (b < shape[1]), wide[np.clip(a, 0, shape[0] - 1), np.clip(b, 0, shape[1] - 1)], -9.0) + air * size - x
                    deep[n][i] = np.maximum(deep[n][i], np.sort(np.clip(into, 0, 0.2), 1)[:, -max(1, x.shape[1] // 60)])
        cost = {n: np.maximum(d - 0.005 * size, 0) + 0.0008 * size * turns for n, d in deep.items()}
        found = {n: [int(turns[c]) for c in x.argmin(1)] for n, x in cost.items()}
        table[name] = {n: x for n, x in found.items() if any(x)}
    return {n: x for n, x in table.items() if x}


def spread(table, name, worn):
    """the angles for one animation and everything that is worn"""
    return np.max([[0, 0]] + [table.get(name, {}).get(n, [0, 0]) for n in ["", *worn]], axis=0)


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
