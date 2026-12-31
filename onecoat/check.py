"""Clipping check. Looks at the moving hero from many sides and notes the first two surfaces behind every pixel.
If a surface that belongs below (skin) is met first and the cloth directly after it, both seen from their outside, the cloth is pierced there.
Every triangle collects votes: how often it is rightly seen, how often it pierces. That is enough to repair most spots without help."""
import numpy as np
from numba import njit

from .draw import View
from .fit import body_surface
from .geo import *
from .hero import PARTS, mannequin
from .motion import part_of_garment, pose

CRUMPLED = 8                                                             # percent of the cloth. Good fits stay below 4
PIXEL = 0.005                                                            # metres
NEAR = 0.045                                                             # deeper than this is not a pierced cloth, but another part of the body
APART = 0.16                                                             # spots further apart on the body than this only pass in front of each other
THICK = 0.11                                                             # knee pads and folds stand off this far at most
ARMS = [PARTS.index(p) for p in ("armL", "armR", "handL", "handR")]
SIDE = np.array([-1 if p in ("legL", "footL") else 1 if p in ("legR", "footR") else 0 for p in PARTS])


@njit(cache=True, fastmath=True)
def _two(P, F, off, z1, i1, z2, i2):
    """i1 / i2: triangle number + 1, negative when seen from behind"""
    H, W = z1.shape
    for t in range(F.shape[0]):
        a, b, c = F[t, 0], F[t, 1], F[t, 2]
        ax, ay, az = P[a, 0], P[a, 1], P[a, 2]
        bx, by, bz = P[b, 0], P[b, 1], P[b, 2]
        cx, cy, cz = P[c, 0], P[c, 1], P[c, 2]
        x0, x1 = max(int(np.ceil(min(ax, bx, cx) - 0.5)), 0), min(int(np.floor(max(ax, bx, cx) - 0.5)), W - 1)
        y0, y1 = max(int(np.ceil(min(ay, by, cy) - 0.5)), 0), min(int(np.floor(max(ay, by, cy) - 0.5)), H - 1)
        if x0 > x1 or y0 > y1:
            continue
        d = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(d) < 1e-12:
            continue
        inv = 1.0 / d
        g = (off + t + 1) * (1 if d < 0 else -1)
        for y in range(y0, y1 + 1):
            py = y + 0.5
            for x in range(x0, x1 + 1):
                px = x + 0.5
                w1 = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) * inv
                w2 = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) * inv
                w0 = 1.0 - w1 - w2
                if w0 < 0 or w1 < 0 or w2 < 0:
                    continue
                z = w0 * az + w1 * bz + w2 * cz
                if z < z1[y, x]:
                    z2[y, x], i2[y, x] = z1[y, x], i1[y, x]
                    z1[y, x], i1[y, x] = z, g
                elif z < z2[y, x]:
                    z2[y, x], i2[y, x] = z, g


def cameras(height):
    n = int(1.2 * height / PIXEL)
    ring = [(np.sin(a), -np.cos(a), 0.12) for a in np.radians(np.arange(0, 360, 45))] + [(np.sin(a), -np.cos(a), 0.75) for a in np.radians((20, 110, 200, 290))]
    return [View(d, (0, 0, 0.5 * height), 1.2 * height, n, n) for d in ring]


class Layer:
    """positions in every moment, triangles, body part of every triangle"""

    def __init__(self, V, F, part, on, gone=None, inner=None):
        """on: triangles that are drawn, gone: triangles that are replaced by a garment (their absence is no hole), inner: triangles that look towards the body, for example an insole. Skin in front of them is no clipping"""
        self.V, self.F, self.part, self.on = V, np.asarray(F, np.int64), part, on
        self.gone = np.zeros(len(F), bool) if gone is None else gone
        self.inner = np.zeros(len(F), bool) if inner is None else inner


def film(layers, cams, order, moments=None, natural=0.0, first=0):
    """order(a, b) -> True when layer a belongs below layer b. Clipping counts from layer "first" on. Returns the votes of all layers and the worst picture"""
    n = [len(l.F) for l in layers]
    start = np.r_[0, np.cumsum(n)]
    total = start[-1]
    good, bad, deep, hole, miss, poke = (np.zeros(total) for _ in range(6))
    of = np.repeat(np.arange(len(layers)), n)
    part = np.concatenate([l.part for l in layers])
    on = np.concatenate([l.on for l in layers])
    below = np.array([[order(a, b) for b in range(len(layers))] for a in range(len(layers))])
    replaced, inner = np.concatenate([l.gone for l in layers]), np.concatenate([l.inner for l in layers])
    home = np.concatenate([l.V[0][l.F].mean(1) for l in layers])                                              # place on the body in the rest pose
    way = np.concatenate([face_normals(l.V[0], l.F) for l in layers])
    seen, open_body = 0, 0
    worst = (0, 0, 0)

    def through(a, b, gap):
        """does triangle a, seen in front of triangle b, come through it?"""
        x = below[of[a], of[b]] & ~inner[b] & (gap < NEAR) & (gap > 0) & (np.isin(part[a], ARMS) == np.isin(part[b], ARMS)) & (SIDE[part[a]] * SIDE[part[b]] >= 0)      # one leg in front of the other is no clipping
        x[x] = np.linalg.norm(home[a[x]] - home[b[x]], axis=1) < APART                                        # and neither is a thigh in front of the shin of a bent leg
        x[x] = np.einsum("ij,ij->i", way[a[x]], way[b[x]]) > 0.2                                              # skin that comes through a cloth looks the same way as the cloth. An ankle above the edge of a sole does not
        return x & (of[a] >= first)

    for m in (range(len(layers[0].V)) if moments is None else moments):
        for k, cam in enumerate(cams):
            H, W = cam.H, cam.W
            z1, z2, i1, i2 = np.full((H, W), 1e9), np.full((H, W), 1e9), np.zeros((H, W), np.int32), np.zeros((H, W), np.int32)
            y1, y2, j1, j2 = np.full((H, W), 1e9), np.full((H, W), 1e9), np.zeros((H, W), np.int32), np.zeros((H, W), np.int32)
            for i, l in enumerate(layers):
                P = cam.project(l.V[m])
                t = on[start[i]:start[i + 1]]
                _two(P, np.where(t[:, None], l.F, 0), start[i], z1, i1, z2, i2)                               # what is there
                if not t.all():
                    _two(P, np.where(t[:, None], 0, l.F), start[i], y1, j1, y2, j2)                           # what was left out
            full = i1 != 0
            seen += full.sum()
            inside = (i1 < 0) & (np.abs(i1) <= n[0])                                                          # we look at the inner side of the skin
            open_body += inside.sum()
            a, b, gap = np.abs(i1[full]) - 1, np.abs(i2[full]) - 1, (z2 - z1)[full]
            front = (i1[full] > 0) & (i2[full] > 0) & (b >= 0)
            b = np.maximum(b, 0)
            pierced = front.copy()
            pierced[front] = through(a[front], b[front], gap[front])
            np.add.at(good, a[~pierced & (i1[full] > 0)], 1)
            np.add.at(bad, a[pierced], 1)
            np.maximum.at(deep, b[pierced], gap[pierced])
            # a left out triangle would be seen here, and no cloth lies right behind it: a hole
            gone = (j1 > 0) & (y1 < z1 - 0.004)
            if gone.any():
                c = j1[gone] - 1
                s = np.abs(i1[gone]) - 1
                seen_now, far, front_now = of[np.maximum(s, 0)], z1[gone] - y1[gone], i1[gone] > 0
                skin_ok = front_now & (far < NEAR) & below[0, seen_now]                                       # skin needs cloth right above it
                cloth_ok = np.where(front_now, (seen_now > 0) | (far > NEAR), (i1[gone] == 0) | (far > THICK))      # cloth may be left out below other cloth, as long as nobody looks inside or at skin through it
                covered = replaced[c] | np.where(of[c] == 0, skin_ok, cloth_ok)
                np.add.at(hole, c[~covered], 1)
                s = np.maximum(s, 0)
                again = front_now & through(c, s, far)                                                        # what would be if it were there: it would come through, or one would see it as one should
                np.add.at(poke, c[again], 1)
                np.add.at(miss, c[~again & ~replaced[c]], 1)
            if pierced.sum() > worst[0]:
                worst = int(pierced.sum()), m, k
    cut = lambda x: [x[start[i]:start[i + 1]] for i in range(len(layers))]
    return dict(holes_of=[100 * x.sum() / max(seen, 1) for x in cut(hole)], good=cut(good), bad=cut(bad), deep=cut(deep), hole=cut(hole), miss=cut(miss), poke=cut(poke), seen=int(seen), worst=worst, pierced=100 * bad.sum() / max(seen, 1), holes=100 * max(hole.sum() / max(seen, 1), open_body / max(seen, 1) - natural, 0), open=open_body / max(seen, 1))


def inner(g):
    """triangles of a garment that look towards the body: an insole, the inside of a collar"""
    if not hasattr(g, "inner"):
        g.inner = np.einsum("ij,ij->i", body_surface().signed(g.X[g.Fw].mean(1))[1], face_normals(g.X, g.Fw)) < -0.3
    return g.inner


def part_of_hero(h):
    man = mannequin()
    return man.part[cKDTree(h.T).query(h.Vw[h.Fw].mean(1))[1]]


def natural(stage, cams):
    """hair and beard often show their inner side. That is part of the hero and no fault of the clothes"""
    if not hasattr(stage, "natural"):
        h = stage.h
        if not hasattr(h, "part"):
            h.part = part_of_hero(h)
        stage.natural = film([Layer(stage.body, h.Fw, h.part, np.ones(len(h.Fw), bool))], cams, lambda a, b: False)["open"]
    return stage.natural


def repair_alone(stage, g, f, hide, refit, rounds=2):
    """one garment on the bare hero. hide: triangles of the hero that are left out; refit(extra) -> the garment with more air where it is needed"""
    h = stage.h
    if not hasattr(h, "part"):
        h.part = part_of_hero(h)
    cams, locked = cameras(h.height), stage.locked
    part, extra, log = part_of_garment(g), np.zeros(len(g.X)), []
    first, most, best = f.X, 0.006 * h.size, None                                                             # a repair must not be seen: a hint of clipping in one moment is better than a dent that is always there
    for r in range(rounds + 1):
        r1 = film([Layer(stage.body, h.Fw, h.part, ~hide, locked), Layer(stage.garment(f), g.Fw, part, np.ones(len(g.Fw), bool), inner=inner(g))], cams, lambda a, b: a == 0 and b == 1, natural=natural(stage, cams))
        log.append((round(float(r1["pierced"]), 3), round(float(r1["holes"]), 3)))
        if best is None or sum(log[-1]) < best[0]:                                                            # another round is not always better
            best = sum(log[-1]), hide, f, r1
        if r == rounds or r and best[0] < 0.03:
            break
        good, bad, hole = r1["good"][0], r1["bad"][0], r1["hole"][0]
        hide = (hide | (bad > 1.0 * good) & (bad >= 2)) & ~(hole >= 3) | locked
        deep = np.zeros(len(g.X))
        np.maximum.at(deep, g.Fw.ravel(), np.repeat(np.minimum(r1["deep"][1], most), 3))
        still = bad * ~hide
        deep *= g.free
        if still.sum() > 0.0002 * r1["seen"]:
            A = adjacency(len(g.X), g.Fw)
            extra = np.maximum(extra, smooth(grow_values(A, deep, 2), A, 10, 0.5))
            f = refit(extra)
            step = f.X - first
            f.X = first + step * np.minimum(1, 1.35 * most / np.maximum(np.linalg.norm(step, axis=1), 1e-9))[:, None]
    hide, f, q = best[1:]
    more = [q]
    if stage.body_between:
        more.append(film([Layer(stage.body_between, h.Fw, h.part, ~hide, locked), Layer(stage.garment(f, True), g.Fw, part, np.ones(len(g.Fw), bool), inner=inner(g))], cams[1:8:2] + cams[9:11], lambda a, b: a == 0 and b == 1))
    gone = peeks(more, 0) & ~hide
    q["pierced"] = without(q, 0, gone)
    return hide | gone, f, q, log


def peeks(films, layer):
    """what only ever comes through and is never seen as it should be. It can be left out, however small it is: dark trousers show through a light coat"""
    good, bad, hole = (sum(q[k][layer] for q in films) for k in ("good", "bad", "hole"))
    return (bad >= 1) & (good <= 0.1 * bad) & (hole == 0)


def without(q, layer, gone):
    """how much still comes through without these triangles, in percent"""
    return max(q["pierced"] - 100 * float(q["bad"][layer][gone].sum()) / max(q["seen"], 1), 0.0)


def through(stage, g, f, thick=0.012):
    """inner cloth (lining, new cloth behind a gap, the back of a pocket) that comes through the outer cloth of the same garment in any of the moments. It is left out, unless it also fills a gap in the outer cloth"""
    F, shown = g.Fw.astype(np.int64), getattr(g, "shown", np.ones(len(g.Fw))) > 0
    bad, fills = np.zeros(len(F)), np.zeros(len(F))
    if shown.all():
        return ~shown
    for X in stage.garment(f):
        for cam in cameras(stage.h.height):
            shape = cam.H, cam.W
            z1, z2, i1, i2 = np.full(shape, 1e9), np.full(shape, 1e9), np.zeros(shape, np.int32), np.zeros(shape, np.int32)
            _two(cam.project(X), F, 0, z1, i1, z2, i2)
            k = i1 != 0
            a, b = np.abs(i1[k]) - 1, np.abs(i2[k]) - 1
            behind = (b >= 0) & shown[np.maximum(b, 0)] & ((z2 - z1)[k] < thick)                              # outer cloth right behind it: from outside that is a fault, a look into a sleeve is harmless
            bad += np.bincount(a[behind & (i2[k] > 0)], minlength=len(F))
            fills += np.bincount(a[~behind], minlength=len(F))
    return ~shown & ((bad >= 2) & (fills <= 0.25 * bad) | (bad >= 1) & (g.shown < 0))


def tidy(mask, F, area, most=0.006):
    """small islands of cloth (square metres) that are left over between left out triangles go as well"""
    P = face_pairs(F)
    on = ~mask
    both = P[on[P].all(1)]
    n, comp = connected_components(sp.coo_matrix((np.ones(len(both)), (both[:, 0], both[:, 1])), (len(F), len(F))), directed=False)
    edge = P[on[P].sum(1) == 1]
    touches = np.zeros(n, bool)
    touches[comp[edge[on[edge]]]] = True
    size = np.bincount(comp, area * on, n)
    return mask | on & (touches & (size < most))[comp]


def repair_pair(stage, worn, fits, skin, locked, mask, stay=None, rounds=2):
    """an inner and an outer garment together. mask: triangles of the inner one that are left out, stay: those that never come back"""
    h = stage.h
    cams = cameras(h.height)
    base, cams = natural(stage, cams), cams[1:8:2] + cams[9:11]
    moments = [m for m in range(len(stage.M)) if m % 3 != 2]
    body = Layer(stage.body, h.Fw, h.part, ~(skin[0] | skin[1]), locked[0] | locked[1])
    A, B = (Layer(stage.garment(f), g.Fw, part_of_garment(g), ~f.off, f.off, inner(g)) for g, f in zip(worn, fits))      # lining that was left out is no hole
    order, log, best = lambda a, b: a < b, [], None
    area, near = np.linalg.norm(face_normals(A.V[0], A.F, unit=False), axis=1) / 2, face_pairs(A.F)
    near = sp.coo_matrix((np.ones(2 * len(near)), (near.T.ravel(), near[:, ::-1].T.ravel())), (len(A.F),) * 2).tocsr() + sp.eye(len(A.F))
    near = sp.diags(1 / np.asarray(near.sum(1)).ravel()) @ near

    def around(x):
        for _ in range(6):
            x = near @ x
        return x

    for r in range(rounds + 1):
        mask = tidy(mask, worn[0].Fw, area)
        mask = mask if stay is None else mask | stay
        A.on = ~(mask | fits[0].off)
        q = film([body, A, B], cams, order, moments, base, first=1)                                           # skin and cloth were checked before
        x = float(q["pierced"] + q["holes"])
        log.append((round(float(q["pierced"]), 3), round(float(q["holes"]), 3)))
        if best is None or x < best[0] + (0.01 if r == 1 else 0):                                             # the first mask is only a guess: the smooth edge of the second one is worth a little
            best = x, mask, log[-1], q["worst"], q
        if r == rounds or r and x > 0.85 * sum(log[-2]):
            break
        good, bad = around(q["good"][1] + q["miss"][1]), around(q["bad"][1] + q["poke"][1])                    # together with the triangles around it, so that the edge of what is left out becomes smooth
        mask = np.where(good + bad > 0.02, (bad > 0.8 * good) & (bad > 0.05), mask)
    n, m, k = best[3]
    q, mask, holes = best[4], best[1], best[2][1]
    A.on, others = ~(mask | fits[0].off), [m for m in range(len(stage.M)) if m % 3 == 2]
    gone = peeks([q] + ([film([body, A, B], cams, order, others, base, first=1)] if others else []), 1) & ~mask
    return mask | gone, dict(first=log[0], left=(round(without(q, 1, gone), 3), holes), worst=(n, m, (45, 135, 225, 315, 110, 200)[k]))


def crumpled(g, f):
    """how much of the cloth, in percent, is pulled apart or folded over on this hero. g.X: the garment as it was made, on the mannequin"""
    F, n0, n1 = g.Fw, face_normals(g.X, g.Fw), face_normals(f.X, g.Fw, unit=False)
    area = np.linalg.norm(n1, axis=1) / 2
    n1 = n1 / np.maximum(2 * area, 1e-12)[:, None]
    a, b = (np.stack([np.linalg.norm(X[F[:, i]] - X[F[:, i - 1]], axis=1) for i in range(3)], 1) for X in (g.X, f.X))
    ratio = b / np.maximum(a, 0.002)
    bad = (ratio / np.median(ratio) > 3).any(1) & (b.max(1) > 0.02)
    P = face_pairs(F)
    fold = (np.einsum("ij,ij->i", n0[P[:, 0]], n0[P[:, 1]]) > 0.5) & (np.einsum("ij,ij->i", n1[P[:, 0]], n1[P[:, 1]]) < -0.2)
    bad[P[fold].ravel()] = True
    return 100 * float(area[bad].sum() / max(area.sum(), 1e-9))


def rating(pierced, holes, crumpled=0.0):
    x = pierced + holes
    return "red" if x >= 1.0 or crumpled > 25 else "yellow" if x >= 0.3 or crumpled > CRUMPLED else "green"


def grow_values(A, x, times):
    A = A.tocoo()
    for _ in range(times):
        y = x.copy()
        np.maximum.at(y, A.row, x[A.col])
        x = y
    return x
