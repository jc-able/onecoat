"""Fitting: opens the garment, lays it on the mannequin, carries it to every hero, gives it bones and hides the skin below."""
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.spatial import ConvexHull

from .draw import picture
from .garment import BETA, adjust, named, skin_samples, skull, slip_on, unpose
from .geo import *
from .hero import BONES, PARTS, mannequin, skin

CLEAR = dict(Upper=0.007, Lower=0.004, Feet=0.004, Hands=0.004)          # metres between skin and cloth
FREE = 0.015                                                             # from this distance to the skin on, the cloth around a point counts more than the skin below it
DEEP = 0.05                                                              # layers of a garment that lie closer together than this belong together
SOFT = 0.012                                                             # cloth on the skin evens out its movement over this distance


# ------------------------------------------------------------------ openings

def openings(slot):
    """where the body leaves the garment: name, line through the body (from, to), direction the lid faces, reach beyond the skin"""
    J = mannequin().J
    up = np.array([0, 0, 1.0])
    unit = lambda v: v / np.linalg.norm(v)
    out = []
    if slot == "Upper":
        out += [("neck", J["Spine2"], J["Head"] + 0.1 * up, up, 0.035), ("waist", J["Spine1"], J["Hips"] - 0.8 * up, -up, 9.0)]
        out += [("cuff" + s[0], J[s + "Arm"], J[s + "Hand"] + 0.2 * unit(J[s + "Hand"] - J[s + "ForeArm"]), None, 0.03) for s in ("Left", "Right")]
        out += [("hem" + s[0], J[s + "UpLeg"], J[s + "Foot"] - 0.02 * up, -up, 9.0) for s in ("Left", "Right")]                 # a long coat ends at the legs
    if slot == "Lower":
        out += [("waist", J["Hips"], J["Spine2"], up, 0.05)]
        out += [("leg" + s[0], J[s + "UpLeg"], J[s + "Foot"] - 0.02 * up, -up, 9.0) for s in ("Left", "Right")]
    if slot == "Feet":
        out += [("shaft" + s[0], J[s + "Foot"] - 0.02 * up, J[s + "UpLeg"], up, 0.04) for s in ("Left", "Right")]
    if slot == "Hands":
        out += [("cuff" + s[0], J[s + "Hand"], J[s + "Arm"], None, 0.04) for s in ("Left", "Right")]
    return out


def along(P, a, b, elbow=None):
    """closest point on a line, distance to it and direction of the line"""
    u = (b - a) / np.linalg.norm(b - a)
    t = np.clip((P - a) @ u, 0, np.linalg.norm(b - a))
    q = a + t[:, None] * u
    return np.linalg.norm(P - q, axis=1), u, t


def limb(name):
    """the skin of one arm with its hand, or of one leg with its foot"""
    if name not in _limbs:
        man, end = mannequin(), dict(arm="hand", leg="foot")[name[:3]] + name[-1]
        _limbs[name] = Surface(man.V, man.F, 50000, keep=np.isin(man.part[man.F].max(1), [PARTS.index(name), PARTS.index(end)]))
    return _limbs[name]


_limbs = {}


def pieces(c, pairs, middle, ok, soft, core, wide=0.012):
    """splits the faces that could be a lid into pieces, at sharp edges and at narrow bridges. A number for every face"""
    n, inner = len(c), ok[pairs].all(1) & soft
    parts = lambda k: connected_components(sp.coo_matrix((np.ones(k.sum()), (pairs[k, 0], pairs[k, 1])), shape=(n, n)), directed=False)[1]
    whole = parts(inner)
    edge = ok[pairs].any(1) & ~inner
    if not edge.any():
        return whole
    deep = ok & ((cKDTree(middle[edge]).query(c)[0] > wide) | core)
    lab, out = parts(inner & deep[pairs].all(1)), n + whole                                                   # what belongs to no piece keeps a number of its own
    out[deep] = lab[deep]
    i, rest = np.where(deep)[0], np.where(ok & ~deep)[0]
    if len(i) and len(rest):
        d, j = cKDTree(c[i]).query(c[rest])
        near = (d < 2.5 * wide) & (whole[rest] == whole[i[j]])
        out[rest[near]] = lab[i[j[near]]]
    return np.unique(out, return_inverse=True)[1]


def flat(c, area, k, lines, wide):
    """a lid lies across the opening. A piece that runs along the arm or leg is a wall"""
    for (p, q), w in zip(lines, wide):
        h = c[k] @ ((q - p) / np.linalg.norm(q - p))
        o = np.argsort(h)
        part = np.cumsum(area[k][o]) / area[k].sum()
        if np.ptp(np.interp([0.05, 0.95], part, h[o])) < 2.4 * w:
            return True
    return False


def closes(R, lines, wide, face, lab, c, area, count=61, back=0.04):
    """Sends rays through the middle of the body towards the opening. A real lid stops most of them; the border of an open shaft or a fold in a sleeve does not.
    Gives the pieces that are lids, and for every piece the share of the rays it stops"""
    i = np.arange(count) + 0.5
    r, a = np.sqrt(i / count), i * 2.39996                                                                    # spots spread evenly over a disc
    hits = []
    for (p, q), w in zip(lines, wide):
        u = (q - p) / np.linalg.norm(q - p)
        x = np.cross(u, [0, 1.0, 0])
        x /= np.linalg.norm(x)
        o = p - back * u + 0.55 * w * r[:, None] * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * np.cross(u, x))
        at, end = np.zeros(count), np.linalg.norm(q - p) + back
        for _ in range(16):
            t, tri = R.hit(o + at[:, None] * u, np.repeat(u[None], count, 0), np.maximum(end - at, 1e-6))
            ok = np.isfinite(t) & (at < end)
            if not ok.any():
                break
            at = np.where(ok, at + np.where(ok, t, 0) + 2e-4, end)
            k = np.where(ok & (face[np.maximum(tri, 0)] > 0.3))[0]
            hits += zip(k, lab[tri[k]], at[k])
    if not hits:
        return [], {}
    ray, piece, t = (np.array(x) for x in zip(*hits))
    names = np.unique(piece)
    rays = {i: set(ray[piece == i]) for i in names}
    where = {i: np.median(t[piece == i]) for i in names}
    share = {i: len(set().union(*(rays[j] for j in names if abs(where[i] - where[j]) < 0.05))) / count for i in names}      # a lid can consist of several pieces side by side
    good = [i for i in names if share[i] >= 0.5 and len(rays[i]) >= 0.2 * count and flat(c, area, lab == i, lines, wide)]
    return [i for i in names if any(abs(where[i] - where[j]) < 0.05 for j in good)], share                    # with the scraps next to it


def open_lids(g):
    """removes the faces that close the openings: they face along the body, and the body passes through them"""
    man = mannequin()
    S = body_surface()
    X, F = g.X, g.Fw
    c, n = X[F].mean(1), face_normals(X, F)
    sd = np.minimum(S.signed(c)[0], S.signed(X)[0][F].max(1))
    pairs = face_pairs(F)
    shared = (F[pairs[:, 0]][:, :, None] == F[pairs[:, 1]][:, None, :]).any(2)
    middle = (X[F[pairs[:, 0]]] * shared[..., None]).sum(1) / np.maximum(shared.sum(1), 1)[:, None]           # middle of the edge both faces share
    area = np.linalg.norm(face_normals(X, F, unit=False), axis=1)
    lid = np.zeros(len(F), bool)
    rays, g.lids = Rays(X, F), []                                                                             # g.lids: (opening, cm2, share of the rays, removed?)
    whole = sd
    shoes = g.slot == "Lower" and min(covered(g, ENDS["Lower"]).values()) > 0.6
    for name, a, b, facing, reach in openings(g.slot):
        side = np.ones(len(F), bool)
        if name[-1] in "LR":
            side = c[:, 0] * (1 if name[-1] == "L" else -1) > 0
            Q = limb(("arm" if name.startswith("cuff") else "leg") + name[-1])                                # only what lies inside this arm or leg can close it, not what lies inside the chest
            sd = np.maximum(whole, np.minimum(Q.signed(c)[0], Q.signed(X)[0][F].max(1)))
        else:
            sd = whole
        lines = [(a, b)]
        if name.startswith("cuff"):
            s = "Left" if name[-1] == "L" else "Right"
            lines = [(man.J[s + "Arm"], man.J[s + "ForeArm"]), (man.J[s + "ForeArm"], b)] if g.slot == "Upper" else [(man.J[s + "Hand"], man.J[s + "ForeArm"]), (man.J[s + "ForeArm"], b)]
        best, face = np.full(len(F), np.inf), np.zeros(len(F))
        for p, q in lines:
            r, u, _ = along(c, p, q)
            k = r < best
            best[k], face[k] = r[k], (n @ (u if facing is None else facing))[k]
        radius = best - sd                                                                                    # distance from the bone to the skin in this direction
        inside = sd < -0.006
        near = side & (sd < reach) & (radius < 0.35)
        if name == "waist" and g.slot == "Upper":
            near &= c[:, 2] < 1.25
        if name == "neck":
            near &= c[:, 2] > 1.28
        if shoes:                                                                                             # trousers with shoes on: a sole is no lid
            near &= c[:, 2] > man.J["LeftFoot"][2] + 0.04
        across = best / np.maximum(radius, 1e-6)                                                              # 0 = at the bone, 1 = at the skin
        ok = near & (face > (0.72 if name == "waist" and getattr(g, "skirt", False) else 0.45)) & (sd < 0.02)   # the cloth of a wide skirt itself faces upwards a little
        soft = np.einsum("ij,ij->i", n[pairs[:, 0]], n[pairs[:, 1]]) > np.cos(np.radians(40))
        core = near & inside & (face > 0.5) & (across < 0.55)                                                 # a lid crosses the middle of the body, a fold of cloth does not
        lab = pieces(c, pairs, middle, ok, soft, core)
        a_core, a_all, a_in = (np.bincount(lab, weights=area * w) for w in (core, ok, ok & inside))
        hit = (a_core > 0.12 * a_all) & (a_in > 0.45 * a_all) & (a_core > 0)
        T = S if name in ("neck", "waist") else Q
        wide = []
        for p, q in lines:                                                                                    # how thick this part of the body is
            r, _, t = along(T.p, p, q)
            t = t / np.linalg.norm(q - p)
            wide.append(np.median(r[(t > 0.05) & (t < 0.95) & (r < 0.3)]))
        real, share = closes(rays, lines, wide, face, lab, c, area, back=-0.05 if name.startswith("shaft") else 0.04)
        if name.startswith("cuff") and g.slot == "Upper":                                                     # the armhole of a vest is closed sideways
            arm = man.J[s + "Arm"]
            more, other = closes(rays, [(arm * [0.4, 1, 1] - [0, 0, 0.02], arm * [2.0, 1, 1] - [0, 0, 0.02])], [0.06], face, lab, c, area, back=0.0)
            more = [i for i in more if flat(c, area, lab == i, lines, wide)]
            real, share = real + more, {i: max(share.get(i, 0), other.get(i, 0)) for i in {*share, *other}}
        real = np.isin(lab, real)
        now = (hit[lab] & ok) | (core & (across < 0.4))
        g.lids += [(name, round(float(area[now & (lab == i)].sum() / 2 * 1e4)), round(share.get(i, 0.0), 2), bool(real[lab == i][0])) for i in np.unique(lab[now])]
        lid |= real & now
    # what is left of the lids: small pieces deep inside
    keep = ~lid
    if lid.any():
        k = keep[pairs].all(1)
        _, lab = connected_components(sp.coo_matrix((np.ones(k.sum()), (pairs[k, 0], pairs[k, 1])), shape=(len(F),) * 2), directed=False)
        deep = np.bincount(lab, weights=area * (whole < -0.012)) > 0.9 * np.bincount(lab, weights=area)
        small = np.bincount(lab, weights=area) < 0.01 * area.sum()
        lid |= keep & deep[lab] & small[lab]
    g.opened = int(lid.sum())
    if g.opened:
        g.X, keep = trim(X, F, ~lid)
        keep_faces(g, keep)
    return g


def trim(X, F, keep, rows=4):
    """a border that follows the triangles looks torn: teeth are cut off and the border is pulled straight, the cloth beside it gives way softly"""
    key = lambda e: np.sort(e, 1) @ np.array([len(X), 1])
    old = key(border_edges(F))
    side = np.stack([key(F[:, [i, (i + 1) % 3]]) for i in range(3)], 1)
    keep = keep.copy()
    for r in range(4):
        b = border_edges(F[keep])
        b = b[~np.isin(key(b), old)]
        teeth = keep & (np.isin(side, key(b)).sum(1) >= 2)
        if r == 3 or not teeth.any():
            break
        keep &= ~teeth
    if not len(b):
        return X, keep
    n = len(X)
    A = sp.coo_matrix((np.ones(2 * len(b)), (np.r_[b[:, 0], b[:, 1]], np.r_[b[:, 1], b[:, 0]])), shape=(n, n)).tocsr()
    line = np.asarray(A.sum(1)).ravel() == 2                                                                  # points in the middle of a border; ends and crossings stay
    Y = X
    for _ in range(10):                                                                                       # there and back a little: smooth, but not smaller
        Y = smooth(Y, A, 1, 0.5, line)
        Y = smooth(Y, A, 1, -0.52, line)
    U = Y - X
    U = smooth(U, adjacency(n, F[keep]), rows, 0.6, ~line)
    return X + U, keep


NEW = 1000                                                                                                    # added to the material of new cloth until it gets its pattern


def sample(g, uv, mat):
    """the colours of the texture at these places"""
    if not hasattr(g, "pixels"):
        g.pixels = [np.asarray(picture(m["base"], 1024))[..., :3] if m.get("base") else None for m in g.materials]
    out = np.full((len(uv), 3), 0.5)
    for i, P in enumerate(g.pixels):
        if P is not None:
            k = mat % NEW == i
            p = np.floor((uv[k] % 1.0) * [P.shape[1], P.shape[0]]).astype(int)
            out[k] = P[np.minimum(p[:, 1], P.shape[0] - 1), np.minimum(p[:, 0], P.shape[1] - 1)]
    return out


def plain(g, points):
    """a new piece of cloth gets one single colour, a little darker than the cloth around it, like a lining.
    points: numbers in g.V. Gives the place in the texture (UV) and the material of the point that fits best"""
    if not hasattr(g, "colour"):
        g.of = np.zeros(len(g.V), int)
        g.of[g.F] = g.mat[:, None]
        g.colour = sample(g, g.UV, g.of)
    points = np.asarray(points)
    points = points[points < len(g.colour)]
    C = g.colour[points]
    p = points[np.abs(C - 0.8 * np.median(C, 0)).sum(1).argmin()]
    return g.UV[p], int(g.of[p]) % NEW


def outside(g, F, high=0.1):
    """which faces does one see from outside? The others are lining"""
    c, n = g.X[F].mean(1), face_normals(g.X, F)
    return Rays(g.X, F).hit(c + high * n, -n, high + 0.01)[1] == np.arange(len(F))


def pattern(g, tries=90, worst=0.12):
    """New cloth gets the look of real cloth: every piece is copied from the spot of the garment that looks most like its surroundings,
    the same place on the other side first. Where no spot fits, it keeps its plain colour"""
    new = g.mat >= NEW
    g.mat = g.mat % NEW
    if not new.any():
        return
    old = np.where(~new)[0]
    F, C = g.Fw[old], g.F[old]
    seen = outside(g, F)
    if not seen.any():
        return
    R, c, n = Rays(g.X, F), g.X[F].mean(1), face_normals(g.X, F)
    colour = sample(g, g.UV[C].mean(1), g.mat[old])
    good = np.where(seen)[0]
    tree, rng = cKDTree(c[good]), np.random.default_rng(0)
    pairs = face_pairs(g.Fw)
    pairs = pairs[new[pairs].all(1)]
    piece = connected_components(sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(new),) * 2), directed=False)[1]
    N = vertex_normals(g.X, g.Fw[new])
    for i in np.unique(piece[new]):
        f = np.where(new & (piece == i))[0]
        P, Q = g.X[g.Fw[f]], N[g.Fw[f]]
        P, Q = np.concatenate([P, P.mean(1)[:, None]], 1).reshape(-1, 3), np.concatenate([Q, Q.mean(1)[:, None]], 1).reshape(-1, 3)       # corners and middle of every face
        Q /= np.linalg.norm(Q, axis=1)[:, None] + 1e-9
        m, up = P.mean(0), Q.mean(0)
        up /= np.linalg.norm(up) + 1e-9
        bare = ~np.isfinite(R.hit(P[3::4] - 0.03 * Q[3::4], Q[3::4], 0.13)[0])                                  # the part of the piece one can see: the cloth right next to it counts
        ring = good[np.unique(tree.query(P[3::4][bare] if bare.any() else P[3::4], min(6, len(good)))[1])]
        close = (np.abs(colour[ring][:, None] - colour[ring][None]).mean(2) < 0.09).mean(1)                    # the colour most of the cloth around it has, the darker one if in doubt: gaps lie in the shade
        first = ring[np.argmax(close - 0.6 * colour[ring].mean(1))]
        want = colour[first]
        g.UV[g.F[f]] = g.UV[C[first]].mean(0)
        g.mat[f] = g.mat[old[first]]
        spots = np.array(tree.query_ball_point(m, 0.4), int)
        spots = good[rng.choice(spots, min(tries, len(spots)), replace=False)] if len(spots) else spots
        flip = np.array([-1.0, 1, 1])
        ways = [(P * flip, Q * flip, 0.05)]
        for k in spots:
            v = n[k]
            if v @ up < -0.5:
                continue
            x = np.cross(up, v)                                                                               # the shortest turn from one direction to the other
            K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
            T = np.eye(3) + K + K @ K / (1 + up @ v)
            ways.append(((P - m) @ T.T + c[k], Q @ T.T, 0.0))
        found = []
        for p, q, bonus in ways:
            t, tri = R.hit(p + 0.1 * q, -q, 0.16)
            ok = np.isfinite(t) & seen[tri]
            off = np.where(ok, np.abs(colour[tri] - want).mean(1), 1.0).reshape(-1, 4)
            fits = ok.reshape(-1, 4).all(1) & (off.mean(1) < worst)
            if fits.any():
                found.append((fits, off.mean(1) - bonus, (p + (0.1 - np.where(ok, t, 0.1))[:, None] * q).reshape(-1, 4, 3), tri.reshape(-1, 4)))
        left = np.ones(len(f), bool)
        while found and left.sum() > 0.02 * len(f):                                                           # a big piece is put together from several spots
            gain = [((1 - 3 * np.minimum(off, 0.3)) * (fits & left)).sum() for fits, off, _, _ in found]
            fits, off, p, tri = found[int(np.argmax(gain))]
            k = np.where(fits & left)[0]
            if len(k) < max(0.04 * len(f), 1):
                break
            left[k] = False
            home = tri[k, 3]                                                                                  # the face below the middle decides, its corners are stretched if necessary
            uv, own = corners(g, F, C, home, p[k]), np.stack([corners(g, F, C, tri[k, j], p[k, j][:, None])[:, 0] for j in range(3)], 1)
            near = (np.linalg.norm(uv[:, :3] - own, axis=2) < 0.03)[..., None]
            uv, a = np.where(near, own, uv[:, :3]), len(g.V)
            g.V, g.UV, g.inv = np.concatenate([g.V, g.V[g.F[f[k]]].reshape(-1, 3)]), np.concatenate([g.UV, uv.reshape(-1, 2)]), np.concatenate([g.inv, g.Fw[f[k]].ravel()])
            g.F[f[k]] = a + np.arange(3 * len(k)).reshape(-1, 3)
            g.mat[f[k]] = g.mat[old[home]]
    vars(g).pop("colour", None)


def corners(g, F, C, tri, p):
    """texture places of the points p (n, k, 3) in the plane of the faces tri (n)"""
    a, b, c = (g.X[F[tri, j]] for j in range(3))
    u, v, w = b - a, c - a, p - a[:, None]
    uu, uv, vv = (u * u).sum(1)[:, None], (u * v).sum(1)[:, None], (v * v).sum(1)[:, None]
    wu, wv = np.einsum("nkj,nj->nk", w, u), np.einsum("nkj,nj->nk", w, v)
    d = np.maximum(uu * vv - uv * uv, 1e-14)
    s, t = np.clip((vv * wu - uv * wv) / d, -0.3, 1.3), np.clip((uu * wv - uv * wu) / d, -0.3, 1.3)
    U = g.UV[C[tri]]
    return U[:, None, 0] * (1 - s - t)[..., None] + U[:, None, 1] * s[..., None] + U[:, None, 2] * t[..., None]


def fill_holes(g, longest=0.6):
    """Meshy sometimes leaves small gaps. They are closed in the colour of their border; real openings (a bone runs through them) stay open"""
    man = mannequin()
    e = np.concatenate([g.Fw[:, [0, 1]], g.Fw[:, [1, 2]], g.Fw[:, [2, 0]]])
    ev = np.concatenate([g.F[:, [0, 1]], g.F[:, [1, 2]], g.F[:, [2, 0]]])
    key = np.sort(e, 1)
    _, inv, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b = np.where(count[inv.ravel()] == 1)[0]
    after = {}
    for i in b:
        after.setdefault(int(e[i, 1]), []).append(i)                                                          # walk along the border backwards
    bones = [(man.J[a], man.J[c]) for a, c in (("Hips", "Spine"), ("Spine", "Spine2"), ("Spine2", "Head"), *((s + a, s + c) for s in ("Left", "Right") for a, c in (("Arm", "ForeArm"), ("ForeArm", "Hand"), ("UpLeg", "Leg"), ("Leg", "Foot"))))]
    newF, newFw, newmat, V, UV, X = [], [], [], [g.V], [g.UV], [g.X]
    nv, nx, closed = len(g.V), len(g.X), 0
    rim = np.isin(np.arange(len(g.X)), getattr(g, "rim", []))
    invs = [g.inv]
    while after:
        start = next(iter(after))
        loop, at = [], start
        while after.get(at):
            i = after[at].pop()
            if not after[at]:
                del after[at]
            loop.append(i)
            at = int(e[i, 0])
            if at == start:
                break
        if at != start or len(loop) < 3:
            continue
        P = g.X[e[loop, 1]]
        length = np.linalg.norm(P - np.roll(P, 1, 0), axis=1).sum()
        m = P.mean(0)
        wide = np.linalg.norm(P - m, axis=1).mean()
        axis = min(along(m[None], a, c)[0][0] for a, c in bones)
        if length > longest or (axis < 0.6 * wide and length > 0.12) or rim[e[loop, 1]].mean() > 0.5:
            continue
        colour, material = plain(g, ev[loop, 1])
        for i in loop:                                                                                        # a fan around the middle
            a, c = ev[i, 1], ev[i, 0]
            V.append(np.stack([g.V[a], g.V[c], g.V[ev[loop, 1]].mean(0)]))
            UV.append(np.repeat(colour[None], 3, 0))
            invs.append(np.array([e[i, 1], e[i, 0], nx]))
            newF.append([nv, nv + 1, nv + 2]), newFw.append([e[i, 1], e[i, 0], nx]), newmat.append(material + NEW)
            nv += 3
        X.append(m[None])
        g.W, g.anchor = np.concatenate([g.W, g.W[e[loop, 1]].mean(0)[None]]), np.append(g.anchor, g.anchor[e[loop[0], 1]])
        nx += 1
        closed += 1
    g.closed = closed
    if closed:
        g.V, g.UV, g.X, g.inv = np.concatenate(V), np.concatenate(UV), np.concatenate(X), np.concatenate(invs)
        g.F, g.Fw, g.mat = np.concatenate([g.F, newF]), np.concatenate([g.Fw, newFw]), np.concatenate([g.mat, newmat])


def peeks(g, spot=0.002):
    """how much of every triangle of the mannequin's skin somebody sees who looks at the garment from outside, also a little at a slant, for example between a sleeve and its cuff (in square metres)"""
    from .draw import View, _raster
    man = mannequin()
    V, F = np.concatenate([man.V, g.X]), np.concatenate([man.F, g.Fw + len(man.V)]).astype(np.int64)
    middle, size, out = (g.X.max(0) + g.X.min(0)) / 2, np.linalg.norm(np.ptp(g.X, axis=0)), np.zeros(len(man.F))
    W = int(size / spot)
    n = face_normals(man.V, man.F)
    for d in np.r_[directions(18), directions(18) * [1, 1, -1]]:
        near, one, face = np.full((W, W), 1e9), np.zeros((W, W), np.int32), np.full((W, W), -1, np.int32)
        _raster(View(d, middle, size, W).project(V), F, 0, near, one, face, np.zeros((W, W, 3)))
        f = face[(face >= 0) & (face < len(man.F))]
        out = np.maximum(out, np.bincount(f, minlength=len(man.F)) * (n @ d > 0.5))
    return out * (size / W) ** 2


def patch(g, largest=0.045, more=None):
    """tears: spots of skin that look out in the middle of the cloth. They get a piece of cloth in the colour of their surroundings, just above the skin.
    more = how much of every triangle is seen from outside (see peeks)"""
    man = mannequin()
    n, part = face_normals(man.V, man.F), man.part[man.F].max(1)
    spots = np.einsum("ki,fij->fkj", np.array([[2, 2, 2], [4, 1, 1], [1, 4, 1], [1, 1, 4]]) / 6, man.V[man.F]).reshape(-1, 3)      # four spots on every triangle of the skin
    way, deep, limbs, R = np.repeat(n, 4, 0), np.full(len(spots), 0.04), np.repeat(part, 4), Rays(g.X, g.Fw)
    bare = ~np.isfinite(R.hit(spots - deep[:, None] * way, way, deep + 0.1)[0])
    for p, a, b, c in (("arm", "Arm", "ForeArm", "Hand"), ("leg", "UpLeg", "Leg", "Foot")):                    # in an arm or leg one also looks from the bone outwards: cloth below the skin is not missing, it is lifted later
        for s in ("Left", "Right"):
            k = np.where(limbs == PARTS.index(p + s[0]))[0]
            (r1, u1, t1), (r2, u2, t2) = (along(spots[k], man.J[s + x], man.J[s + y]) for x, y in ((a, b), (b, c)))
            q = np.where((r1 < r2)[:, None], man.J[s + a] + t1[:, None] * u1, man.J[s + b] + t2[:, None] * u2)
            r = np.minimum(r1, r2)
            way[k], deep[k] = (spots[k] - q) / np.maximum(r, 1e-6)[:, None], 0.9 * r
    bare[bare] = ~np.isfinite(R.hit((spots - deep[:, None] * way)[bare], way[bare], deep[bare] + 0.1)[0])
    share = bare.reshape(-1, 4).mean(1)
    open_ = share > 0 if more is None else (share > 0) | (more > 0.00001)                                     # together with the bare skin, so that only spots in the middle of the cloth are islands
    pairs = face_pairs(man.F)
    k = open_[pairs[:, 0]] & open_[pairs[:, 1]]
    label = connected_components(sp.coo_matrix((np.ones(k.sum()), (pairs[k, 0], pairs[k, 1])), shape=(len(man.F),) * 2), directed=False)[1]
    area = np.bincount(label, weights=np.linalg.norm(face_normals(man.V, man.F, unit=False), axis=1) / 2 * share if more is None else more)
    ends = np.bincount(label, weights=open_ & np.isin(part, [PARTS.index(p) for p in ("head", "handL", "handR", "footL", "footR")])) > 0
    left = np.bincount(label, weights=open_ & getattr(g, "leave", np.zeros(len(man.F), bool))) > 0
    island = open_ & (area[label] < largest) & (area[label] > (0.00006 if more is None else 0.00012)) & ~ends[label] & ~left[label]
    found = len(np.unique(label[island]))
    if not found:
        return
    g.patched += found
    spot = np.where(island, label, -1)
    for _ in range(2):                                                                                         # two rows more, so that the piece ends below the cloth
        v = np.full(len(man.V), -1)
        v[man.F[spot >= 0]] = spot[spot >= 0][:, None]
        spot = np.where((spot < 0) & ~open_, v[man.F].max(1), spot)
    F = man.F[spot >= 0]
    u, inv = np.unique(spot[spot >= 0][:, None] * len(man.V) + F, return_inverse=True)                         # every open spot is a piece of its own
    u, F = u % len(man.V), inv.reshape(-1, 3)
    piece = parts(F)
    out = g.Fw[outside(g, g.Fw)]
    cloth = np.unique(out if len(out) else g.Fw)
    d, k = cKDTree(g.X[cloth]).query(man.V[u], min(6, len(cloth)))
    high = np.maximum(body_surface().signed(g.X[cloth])[0], 0)[k.reshape(len(u), -1)].min(1)                   # as high as the lowest cloth around it, and smooth
    A = sp.coo_matrix((np.ones(6 * len(F)), (F[:, [0, 1, 2, 1, 2, 0]].ravel(), F[:, [1, 2, 0, 0, 1, 2]].ravel())), shape=(len(u),) * 2).tocsr()
    for _ in range(4):
        high = np.minimum(high, 0.5 * high + 0.5 * (A @ high) / np.maximum(A.sum(1).A1 if hasattr(A.sum(1), "A1") else np.asarray(A.sum(1)).ravel(), 1))
    P = man.V[u] + vertex_normals(man.V, man.F)[u] * np.clip(0.9 * high - 0.002, 0.004, 0.05)[:, None]
    first = np.empty(len(g.X), int)
    first[g.inv] = np.arange(len(g.V))
    near = first[cKDTree(g.X).query(P[F].mean(1))[1]]                                                          # the closest points of the cloth give the colour
    UV, mat = np.zeros((len(F), 2)), np.zeros(len(F), int)
    for i in range(piece.max() + 1):
        UV[piece == i], mat[piece == i] = plain(g, near[piece == i])
    mat += NEW
    a, b = len(g.V), len(g.X)
    g.V = np.concatenate([g.V, P[F].reshape(-1, 3)])
    g.UV = np.concatenate([g.UV, np.repeat(UV, 3, 0)])
    g.F = np.concatenate([g.F, a + np.arange(3 * len(F)).reshape(-1, 3)])
    g.Fw, g.inv, g.X = np.concatenate([g.Fw, b + F]), np.concatenate([g.inv, b + F.ravel()]), np.concatenate([g.X, P])
    g.mat, g.shown = np.concatenate([g.mat, mat]), np.concatenate([g.shown, np.zeros(len(F), int)])
    g.W = np.concatenate([g.W, man.W[u]])
    g.new = np.concatenate([getattr(g, "new", np.full(b, -1)), u])                                             # which point of the mannequin it was made from, -1 = the garment itself
    g.anchor = np.concatenate([g.anchor, skin_samples()[0].tree.query(man.V[u])[1]])
    count_patches(g)


def count_patches(g, keep=True):
    """the note for the report, with the places of the largest spots as "onecoat look" counts them"""
    g.notes = [n for n in g.notes if "open spot(s)" not in n]
    new = np.where((made(g) >= 0)[g.Fw].all(1) & keep)[0]
    if g.patched and len(new):
        piece, N, tall, where = parts(g.Fw[new]), face_normals(g.X, g.Fw[new], unit=False), np.ptp(mannequin().V[:, 2]), []
        for k in np.argsort(-np.bincount(piece, np.linalg.norm(N, axis=1)))[:3]:
            z, w = g.X[g.Fw[new[piece == k]], 2].mean(), N[piece == k].sum(0)
            where.append(f"--height {z / tall:.2f} --angle {round(np.degrees(np.arctan2(w[0], -w[1])) / 10) * 10 % 360}")
        g.notes.append(f"{g.patched} open spot(s) in the cloth were closed. To see the largest: onecoat look with --zoom 3 and {' or '.join(where)}. If they belong to the design: {{adjust}} --no-patch --build")


def parts(F):
    """which triangles hang together"""
    k = face_pairs(F)
    return connected_components(sp.coo_matrix((np.ones(len(k)), (k[:, 0], k[:, 1])), shape=(len(F),) * 2), directed=False)[1]


def ragged(g, most=0.38):
    """new cloth whose own edge one can see, for example in the armhole of a vest, would look like a torn-off scrap: the spot is a real opening and stays open. Gives these triangles"""
    man, bad = mannequin(), np.zeros(len(g.Fw), bool)
    new = np.where((made(g) >= 0)[g.Fw].all(1))[0]
    if not len(new):
        return bad
    N, F, piece = body_surface().signed(g.X)[1], g.Fw[new], parts(g.Fw[new])
    R = Rays(np.concatenate([g.X, man.V]), np.concatenate([g.Fw, man.F + len(g.X)]))
    e, i, count = np.unique(np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0, return_index=True, return_counts=True)
    e, own = e[count == 1], piece[i[count == 1] // 3]
    q, w, long = g.X[e].mean(1), N[e].mean(1), np.linalg.norm(g.X[e[:, 0]] - g.X[e[:, 1]], axis=1)
    w /= np.maximum(np.linalg.norm(w, axis=1)[:, None], 1e-9)
    free, tried = np.zeros(len(e)), np.zeros(len(e))
    for d in directions(60):
        for d in (d, -d):
            look = w @ d > 0.25
            free += look & ~np.isfinite(R.hit(q + 0.001 * w, d[None], 0.8)[0])
            tried += look
    seen_ = np.bincount(own, weights=long * (free > 0.15 * tried), minlength=piece.max() + 1) / np.maximum(np.bincount(own, weights=long, minlength=piece.max() + 1), 1e-9)
    bad[new] = seen_[piece] > most
    if bad.any():
        v = np.zeros(len(man.V), bool)
        v[made(g)[g.Fw[bad]]] = True
        g.leave = getattr(g, "leave", np.zeros(len(man.F), bool)) | v[man.F].all(1)
        g.patched -= int((seen_ > most).sum())
        count_patches(g, ~bad)
    return bad


def made(g):
    """for every point of the garment the point of the mannequin it was made from, -1 = it belongs to the garment itself"""
    return getattr(g, "new", np.full(len(g.X), -1))


def reach(g):
    """long sleeves end at the wrist and long trousers at the ankle, no matter how long the arms of the raw garment were"""
    man = mannequin()
    jobs = dict(Upper=("Arm", "ForeArm", "Hand", 0.6, 1.4, 0.97), Lower=("UpLeg", "Leg", "Foot", 0.82, 1.3, 0.97)).get(g.slot)
    g.reach = {}
    if not jobs:
        return
    a, b, c, low, high, goal = jobs
    moved = False
    for s in ("Left", "Right"):
        A, B, C = (man.J[s + x] for x in (a, b, c))
        l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B)
        u1, u2 = (B - A) / l1, (C - B) / l2
        cols = [BONES.index(s + x) for x in (a, b, c)] + ([BONES.index(s + "ToeBase")] if g.slot == "Lower" else [])
        w = g.W[:, cols].sum(1)
        d1, d2 = along(g.X, A, B)[0], along(g.X, B, C + 0.4 * u2)[0]
        t = np.where(d2 < d1, l1 + (g.X - B) @ u2, (g.X - A) @ u1)                                             # way along the limb
        k = (w > 0.6) & (np.minimum(d1, d2) < 0.16) & (t > 0)
        if g.slot == "Upper":
            k &= (g.W[:, cols[1]] + g.W[:, cols[2]] > 0.5) | (t < l1)
        if k.sum() < 40:
            continue
        end = np.percentile(t[k], 98.5)
        part = (end - l1) / l2
        g.reach[s] = round(float(part), 2)
        if not low < part < high or abs(part - goal) < 0.04:
            continue
        if g.slot == "Lower" and (g.X[k, 2].min() < 0.05):                                                     # trousers with shoes on
            continue
        want = l1 + goal * l2
        new = t * want / end
        on = lambda t: np.where(t[:, None] < l1, A + t[:, None] * u1, B + (t - l1)[:, None] * u2)
        g.X = g.X + (np.clip((w - 0.3) / 0.5, 0, 1) * k)[:, None] * (on(np.maximum(new, 0)) - on(np.maximum(t, 0)))
        moved = True
    if moved:                                                                                                 # the cloth now lies on other spots of the skin
        E = np.stack([np.c_[np.eye(3), np.zeros(3)]] * len(BONES))
        parts = ("torso", "armL", "armR", "legL", "legR") if g.slot == "Upper" else ("torso", "legL", "legR")
        unpose(g, parts, {}, E)


def finer(g, longest=0.028):
    """raw garments have a few very large triangles; round body parts would poke through the middle of them"""
    vars(g).pop("colour", None)
    X, Fw, F, src, pw, pv = refine(g.X, g.Fw, g.F, longest)
    first = len(g.X)
    for kw, kv in zip(pw, pv):
        inv = np.zeros(len(kv), int)
        look = {tuple(k): i for i, k in enumerate(kw)}
        for i, (a, b) in enumerate(kv):
            inv[i] = look[tuple(sorted((g.inv[a], g.inv[b])))] + first
        first += len(kw)
        g.V, g.UV, g.inv = np.concatenate([g.V, g.V[kv].mean(1)]), np.concatenate([g.UV, g.UV[kv].mean(1)]), np.concatenate([g.inv, inv])
        g.W, g.anchor = np.concatenate([g.W, g.W[kw].mean(1)]), np.concatenate([g.anchor, g.anchor[kw[:, 0]]])
    g.X, g.Fw, g.F, g.mat = X, Fw, F, g.mat[src]


def drop_lining(g, gap=0.045, rows=2):
    """an inner wall close below the outer one is never seen, but it would be pushed through the outer one: remove it"""
    c = g.X[g.Fw].mean(1)
    _, N, _ = body_surface().signed(c)
    cover = Rays(g.X, g.Fw)
    n = face_normals(g.X, g.Fw)
    a = np.where(np.abs(N[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    x = np.cross(a, N)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(N, x)
    blocked, total = np.zeros(len(c)), 0
    for d in np.r_[[[0, 0, 1.0]], directions(18)]:
        if d[2] < 0.5:
            continue
        w = x * d[0] + y * d[1] + N * d[2]
        side = np.where(np.einsum("ij,ij->i", w, n) > 0, 1, -1)[:, None]
        t, _ = cover.hit(c + n * side * 0.0006, w, gap / d[2])
        blocked += np.isfinite(t)
        total += 1
    look = seen(g, N)
    keep = look.copy()
    for _ in range(rows):                                                                                      # and a few rows more, so that nobody sees where it was cut
        v = np.zeros(len(g.X), bool)
        v[g.Fw[keep]] = True
        keep |= v[g.Fw].any(1)
    lining = blocked >= 0.93 * total
    g.shown = np.where(look, 1, np.where(lining, -1, 0))                                                       # 1 = outer cloth, 0 = inner cloth, -1 = lining that is only kept near an opening
    lining &= ~keep
    g.lining = int(lining.sum())
    keep_faces(g, ~lining)


def seen(g, N, spot=0.0025):
    """faces that somebody sees who looks at the body from outside, for example through the gap between a sleeve and its cuff. A look into the sleeve does not count"""
    from .draw import View, _raster
    middle, size, out = (g.X.max(0) + g.X.min(0)) / 2, np.linalg.norm(np.ptp(g.X, axis=0)), np.zeros(len(g.Fw), bool)
    W, F = int(size / spot), g.Fw.astype(np.int64)
    for d in np.r_[directions(18), directions(18) * [1, 1, -1]]:
        near, one, face = np.full((W, W), 1e9), np.zeros((W, W), np.int32), np.full((W, W), -1, np.int32)
        _raster(View(d, middle, size, W).project(g.X), F, 0, near, one, face, np.zeros((W, W, 3)))
        out |= (np.bincount(face[face >= 0], minlength=len(F)) > 2) & (N @ d > 0.3)
    pairs = face_pairs(g.Fw)                                                                                   # rivets and seams have triangles smaller than a pixel: they count like the ones next to them
    tiny = np.linalg.norm(face_normals(g.X, g.Fw, unit=False), axis=1) / 2 < 6 * spot ** 2
    for _ in range(3):
        for a, b in (pairs.T, pairs.T[::-1]):
            k = out[a] & tiny[b]
            out[b[k]] = True
    return out


def drop_scraps(g, small=0.006, deep=0.005):
    """What is left of a lid or a lining inside the body would be pushed out later and stick out somewhere"""
    pairs = face_pairs(g.Fw)
    lab = connected_components(sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(g.Fw),) * 2), directed=False)[1]
    area = np.linalg.norm(face_normals(g.X, g.Fw, unit=False), axis=1) / 2
    inside = body_surface().signed(g.X[g.Fw].mean(1))[0] < -deep
    whole, below = np.bincount(lab, weights=area), np.bincount(lab, weights=area * inside)
    bad = (whole < small) & (below > 0.5 * whole)
    g.scraps = int(bad.sum())
    if bad.any() and not bad.all():
        keep_faces(g, ~bad[lab])


def keep_faces(g, keep):
    vars(g).pop("colour", None)
    g.F, g.Fw, g.mat = g.F[keep], g.Fw[keep], g.mat[keep]
    if hasattr(g, "shown"):
        g.shown = g.shown[keep]
    used = np.zeros(len(g.X), bool)
    used[g.Fw] = True
    new = np.cumsum(used) - 1
    old_v = used[g.inv]
    newv = np.cumsum(old_v) - 1
    g.F, g.Fw = newv[g.F], new[g.Fw]
    g.V, g.UV, g.inv = g.V[old_v], g.UV[old_v], new[g.inv[old_v]]
    g.X, g.W, g.anchor = g.X[used], g.W[used], g.anchor[used]
    if hasattr(g, "new"):
        g.new = g.new[used]
    g.first = np.zeros(len(g.X), int)
    g.first[g.inv[::-1]] = np.arange(len(g.inv))[::-1]


_surface = None


def body_surface():
    global _surface
    if _surface is None:
        man = mannequin()
        _surface = Surface(man.V, man.F, 150000)
    return _surface


# ------------------------------------------------------------------ cloth

def layers(X, F, reach=0.015):
    """belts, trims and linings are often loose pieces: extra links to the cloth they lie on"""
    _, c = components(len(X), F)
    N = vertex_normals(X, F)
    d, i = cKDTree(X).query(X, k=min(16, len(X)))
    me = np.arange(len(X))[:, None]
    ok = (d < reach) & (i != me) & ((c[i] != c[me]) | ((d < 0.008) & (np.einsum("ijk,ik->ij", N[i], N) < -0.3)))
    ok &= np.cumsum(ok, 1) <= 2
    a, k = np.where(ok)
    return np.stack([a, i[a, k]], 1)


class Cloth:
    """Knows which points of the garment belong together and how far each one is from the skin. Cloth on the skin follows the skin, hanging cloth follows the cloth around it."""

    def __init__(self, X, F, height):
        self.links = layers(X, F)
        e = np.concatenate([edges(F), self.links]) if len(self.links) else edges(F)
        w = (SOFT / np.maximum(np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1), SOFT / 10)) ** 2
        n = len(X)
        A = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        self.trust = 1 / (1 + (np.maximum(height, 0) / FREE) ** 2)
        K = sp.diags(self.trust + np.asarray(A.sum(1)).ravel()) - A
        self.lu = splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True))

    def drape(self, wish):
        return self.lu.solve(self.trust[:, None] * wish)


class Tube:
    """What a skirt lies on: the body with a tight ribbon around it at every height. So it spans the gap between the legs and all creases"""
    TURN = 240

    def __init__(self, P, step=0.01, axis=None):
        """axis: one centre for all heights instead of one for each"""
        low = P[:, 2].min()
        self.low, self.step, rows = low, step, []
        a = np.arange(self.TURN) / self.TURN * 2 * np.pi
        u = np.stack([np.cos(a), np.sin(a)], 1)
        row = ((P[:, 2] - low) / step).astype(int)
        order = np.argsort(row, kind="stable")
        cut = np.searchsorted(row[order], np.arange(row.max() + 2))
        for i in range(row.max() + 1):
            q = P[order[cut[max(i - 1, 0)]:cut[min(i + 2, len(cut) - 1)]], :2]
            if len(q) < 12 or np.ptp(q, axis=0).min() < 0.01:
                rows.append(rows[-1] if rows else None)
                continue
            hull = ConvexHull(q)
            c = q[hull.vertices].min(0) / 2 + q[hull.vertices].max(0) / 2 if axis is None else axis
            n, d = hull.equations[:, :2], hull.equations[:, 2]
            k = u @ n.T
            rows.append((c, np.where(k > 1e-6, np.maximum(-(n @ c + d), 0) / np.maximum(k, 1e-6), np.inf).min(1)))
        first = next(r for r in rows if r is not None)
        rows = [r if r is not None else first for r in rows]
        self.c, self.r = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])

    def depth(self, X):
        t = np.clip((X[:, 2] - self.low) / self.step - 0.5, 0, len(self.r) - 1.001)
        i, w = t.astype(int), t - t.astype(int)
        c = self.c[i] * (1 - w)[:, None] + self.c[i + 1] * w[:, None]
        d = X[:, :2] - c
        far = np.linalg.norm(d, axis=1)
        a = (np.arctan2(d[:, 1], d[:, 0]) / (2 * np.pi) % 1) * self.TURN
        j, v = a.astype(int) % self.TURN, a - np.floor(a)
        k = (j + 1) % self.TURN
        r = (self.r[i, j] * (1 - v) + self.r[i, k] * v) * (1 - w) + (self.r[i + 1, j] * (1 - v) + self.r[i + 1, k] * v) * w
        return far - r, np.c_[d / np.maximum(far, 1e-9)[:, None], np.zeros(len(X))]


def tube(h=None, straight=False):
    """the tube of a hero, or of the mannequin. straight: measured from one upright line through the hips"""
    keep = h if h is not None else mannequin()
    if not hasattr(keep, "tube"):
        if h is not None:
            P = solid(h, "Lower").p
        else:
            S = body_surface()
            P = S.p[np.isin(keep.part[keep.F[S.tri]].max(1), [i for i, p in enumerate(PARTS) if p[:3] not in ("arm", "han", "hea")])]
        t = keep.tube = Tube(P)
        hips = int(np.clip((keep.J["LeftUpLeg"][2] - t.low) / t.step, 0, len(t.c) - 1))
        keep.straight = Tube(P, axis=t.c[hips])
    return keep.straight if straight else keep.tube


def around(t, X):
    """place of points around an upright line: side (0 to 1), distance, height as a row of the tube"""
    d = X[:, :2] - t.c[0]
    return np.arctan2(d[:, 1], d[:, 0]) / (2 * np.pi) % 1, np.linalg.norm(d, axis=1), np.clip((X[:, 2] - t.low) / t.step - 0.5, 0, len(t.r) - 1)


def curtain(t, side, row, most):
    """how far out a cloth hangs that starts at these points: straight down from the widest spot above. For every row and side of the tube"""
    top = np.zeros(t.TURN)                                                                                    # where the cloth begins on this side
    np.maximum.at(top, (side * t.TURN).astype(int) % t.TURN, row)
    top = np.minimum(maximum_filter(top, 15, mode="wrap"), (most - t.low) / t.step)
    on = np.arange(len(t.r))[:, None] <= top
    r = np.where(on, np.maximum.accumulate(np.where(on, t.r, 0)[::-1], 0)[::-1], t.r)
    return gaussian_filter(r, (2, 5), mode=("nearest", "wrap"))


def hang(g, h, X):
    """A skirt hangs from its waistband and takes no notice of the crease below a belly. X: where the map of the body puts it. Only the side and the height come from there, evened out all around. The distance is the one on the mannequin, measured from a cloth that hangs straight down"""
    man, t, u = mannequin(), tube(None, True), tube(h, True)
    side, far, row = around(t, g.X)
    side1 = around(u, X)[0]
    n = np.linalg.norm(face_normals(g.X, g.Fw, unit=False), axis=1)
    w = np.bincount(g.Fw.ravel(), np.repeat(n, 3), len(X)) + 1e-9
    cell = (side * t.TURN).astype(int) % t.TURN

    def even(x, width):
        """sum around every side, wide and soft"""
        return gaussian_filter(np.bincount(cell, w * x, t.TURN), width * t.TURN, mode="wrap") + 1e-15

    at = lambda x: map_coordinates(x, [side * t.TURN - 0.5], order=1, mode="grid-wrap")
    turn = at(even((side1 - side + 0.5) % 1 - 0.5, 0.035) / even(np.ones(len(X)), 0.035))
    z, y = g.X[:, 2] - g.X[:, 2].mean(), X[:, 2]
    s, sz, sy, szz, szy = (even(x, 0.06) for x in (np.ones(len(X)), z, y, z * z, z * y))
    slope = np.clip((s * szy - sz * sy) / np.maximum(s * szz - sz * sz, 1e-12), 0.6 * h.size, 1.6 * h.size)
    Y = X.copy()
    Y[:, 2] = at((sy - slope * sz) / s) + at(slope) * z
    side1 = (side + turn) % 1
    row1 = np.clip((Y[:, 2] - u.low) / u.step - 0.5, 0, len(u.r) - 1)
    out = far - map_tube(curtain(t, side, row, man.J["Spine1"][2]), row, side)
    out = map_tube(curtain(u, side1, row1, h.J["Spine1"][2]), row1, side1) + out * h.size
    Y[:, :2] = u.c[0] + out[:, None] * np.stack([np.cos(side1 * 2 * np.pi), np.sin(side1 * 2 * np.pi)], 1)
    return Y


def map_tube(r, row, side):
    """a value of the tube between its rows and sides"""
    return map_coordinates(np.c_[r, r[:, :1]], [row, side % 1 * r.shape[1]], order=1, mode="nearest")


def depth(S, X):
    """distance to the skin (minus = below it) and the direction outwards. Next to a sharp edge the closest spot can lie on the underside of a hem: whoever sees the front of the skin on the way there is outside"""
    if isinstance(S, Tube):
        return S.depth(X)
    s, N, q = S.signed(X)
    i = np.where(s < -0.006)[0]
    if len(i) and hasattr(S, "body"):
        rays, n = S.body
        d = S.p[q[i]] - X[i]
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        t, k = rays.hit(X[i], d)
        out = i[np.isfinite(t) & (np.einsum("ij,ij->i", n[k], d) < -0.05)]
        s = s.copy()
        s[out] *= -1
    if hasattr(S, "rim"):                                                                                      # beyond the edge of the skin that counts, for example where a collar reaches the head: nothing to push there
        d = X - S.p[q]
        aside = np.linalg.norm(d - np.einsum("ij,ij->i", d, N)[:, None] * N, axis=1)
        s = np.where(S.rim[q] & (aside > 0.008), 1.0, s)
    return s, N


def push_out(X, F, S, clear, links=None, rounds=4, soft=1.5, hold=0.03, active=True, most=0.07):
    """moves cloth that is too close to the skin outwards; the cloth around it follows softly, so folds and plates keep their shape"""
    clear = np.broadcast_to(clear, len(X)).astype(float)
    L = laplacian(X, F, 0.5, links)
    K = (L.T @ L).tocsc() * soft
    n = len(X)
    everyone = np.arange(n)
    for r in range(rounds):
        s, N = depth(S, X)
        need = np.where(active & (clear - s < most), clear - s, 0)                                             # deeper than that is no cloth below the skin, but a wrong side
        i = np.where(need > 1e-5)[0]
        if not len(i):
            break
        X = X + solve(K, n, [(i, np.full(len(i), 1.0), N[i] * need[i, None]), (everyone, np.full(n, hold * (1 if r else 0.3)), np.zeros((n, 3)))])
    s, N = depth(S, X)
    need = np.where(active & (clear - s < most), np.maximum(clear * 0.6 - s, 0), 0)
    if isinstance(S, Tube):
        return X + N * need[:, None]
    return over_edges(X + N * need[:, None], F, S, clear, K, active)


def over_edges(X, F, S, clear, K, active, rounds=3, most=0.022):
    """every point of the cloth is outside now, but between two points it can still cut through a sharp edge of the body, for example the hem of the underwear. There the whole triangle moves out"""
    n, air = len(X), 0.5 * float(np.median(clear))
    for _ in range(rounds):
        t, k = Rays(X, F).hit(S.p, -S.n, most)[:2]                                                            # from the skin inwards: cloth down there is below the skin
        i = np.where(np.isfinite(t))[0]
        i = i[np.einsum("ij,ij->i", face_normals(X, F)[k[i]], S.n[i]) > 0.5]
        if not len(i):
            break
        need, way = np.zeros(n), np.zeros((n, 3))
        P = F[k[i]].ravel()
        np.maximum.at(need, P, np.repeat(t[i] + air, 3))
        np.add.at(way, P, np.repeat(S.n[i], 3, 0))
        need *= active
        j = np.where(need > 0)[0]
        if not len(j):
            break
        way = way[j] / np.maximum(np.linalg.norm(way[j], axis=1, keepdims=True), 1e-9)
        X = X + solve(K, n, [(j, np.full(len(j), 1.0), way * need[j, None]), (np.arange(n), np.full(n, 0.03), np.zeros((n, 3)))])
    return X


def covered(g, names):
    """for every one of these body parts: how much of its skin is under the garment (0 to 1)"""
    man, out = mannequin(), {}
    c, n, part = man.V[man.F].mean(1), face_normals(man.V, man.F), man.part[man.F].max(1)
    R, S = Rays(g.X, g.Fw), Surface(g.X, g.Fw, 20000)
    for p in names:
        k = part == PARTS.index(p)
        out[p] = float((np.isfinite(R.hit(c[k] + n[k] * 1e-4, n[k], 0.1)[0]) | (S.tree.query(c[k])[0] < 0.012)).mean())
    return out


ENDS = dict(Hands=("handL", "handR"), Feet=("footL", "footR"), Lower=("footL", "footR"))


def replaced(g):
    """Closed gloves and boots simply take the place of the hand or foot: they keep their own shape and the skin inside is left out. Never only one of the two.
    In open sandals and flippers one sees the foot, so it stays: from outside more than a fifth of its skin is visible, in closed boots and gloves less than a tenth"""
    ends = ENDS.get(g.slot, ())
    if not ends or np.mean(list(covered(g, ends).values())) < 0.6:
        return []
    man, raw = mannequin(), g.X
    g.replaces = []
    settle(g)                                                                                                 # above the skin, so that a tight boot does not count as open
    seen, g.X = peeks(g), raw
    k = np.isin(man.part[man.F].max(1), [PARTS.index(p) for p in ends])
    area = np.linalg.norm(face_normals(man.V, man.F[k], unit=False), axis=1) / 2
    g.fit["open"] = round(float(np.minimum(seen[k], area).sum() / area.sum()), 2)
    return [PARTS.index(p) for p in ends] if g.fit["open"] < 0.14 else []


def settle(g):
    """lifts the garment just above the skin of the mannequin. Gives the points as they were before"""
    raw, S = g.X, body_surface()
    g.links = layers(g.X, g.Fw)
    _, N, _ = S.signed(g.X)
    low = np.einsum("ij,ij->i", N, vertex_normals(g.X, g.Fw)) < -0.2                                           # what is left of the lining stays below the outer cloth, and so does new cloth behind a gap
    low |= made(g) >= 0
    g.clear = np.where(low, 0.35, 1.0) * CLEAR.get(g.slot, 0.004)
    if getattr(g, "skirt", False):
        g.stack = other_layer(g, DEEP, -1)                                                                    # which layer lies above which, as the garment was made
    man, near = mannequin(), skin_samples()[0]
    g.free = ~np.isin(man.part[man.F[near.tri[g.anchor]]].max(1), g.replaces)                               # points at a replaced hand or foot are never pushed
    if getattr(g, "skirt", False):
        g.X = push_out(g.X, g.Fw, tube(), g.clear, g.links)
    g.X = push_out(g.X, g.Fw, S, g.clear, g.links, active=g.free)
    if getattr(g, "skirt", False):
        g.X = together(g, raw, g.X)[0]
    g.X = ride(g, g.X, g.W, 1.0, behind(g))[0]
    g.height = S.signed(g.X)[0]
    return raw


def flaps(g, raw):
    """faces that were deep inside the body and now stand off the skin: the wall of a narrow armhole, folds between the legs"""
    S = body_surface()
    deep = S.signed(raw)[0][g.Fw].max(1) < -0.012
    far = np.linalg.norm(g.X - raw, axis=1)[g.Fw].max(1) > 0.03
    N = S.signed(g.X[g.Fw].mean(1))[1]
    return deep & far & (np.abs(np.einsum("ij,ij->i", N, face_normals(g.X, g.Fw))) < 0.55)


def shape(g, wish=None):
    """finishes the master: the garment opened, clean and just above the skin of the mannequin"""
    g.Fw, flip = orient(g.X, g.Fw)
    g.F[flip] = g.F[flip][:, ::-1]
    wish = wish or {}
    adjust(g, wish)
    if g.slot in BETA:
        g.replaces, g.patched, g.links, g.free, g.clear, g.height = [], 0, np.zeros((0, 2), int), np.ones(len(g.X), bool), np.zeros(len(g.X)), np.full(len(g.X), 0.02)
        return g
    fill_holes(g)
    if not wish.get("keep_length"):
        reach(g)
    finer(g)
    if not wish.get("keep_closed"):
        open_lids(g)
    drop_lining(g)
    if g.slot in ("Upper", "Lower"):
        drop_scraps(g)
    g.patched = 0
    if wish.get("patch", g.slot in ("Upper", "Lower")):
        patch(g)
    pattern(g)
    g.replaces = replaced(g) if wish.get("replace") is None else [PARTS.index(p) for p in ENDS.get(g.slot, ()) if wish["replace"]]
    raw = settle(g)
    if g.slot in ("Upper", "Lower"):
        bad = flaps(g, raw) | ragged(g)
        if bad.any():
            g.X = raw
            keep_faces(g, ~bad)
            raw = settle(g)
        if wish.get("patch", True):                                                                            # the body may have widened a gap that was hardly there before
            before, found = g.patched, peeks(g)
            settled, g.X = g.X, raw
            patch(g, more=found)
            if g.patched > before:
                pattern(g)
                raw, bad = settle(g), ragged(g)
                if bad.any():
                    g.X = raw
                    keep_faces(g, ~bad)
                    settle(g)
            else:
                g.X = settled
    return g


# ------------------------------------------------------------------ onto a hero

class Fit:
    """one garment on one hero: X = welded points, JI + JW = bones and weights"""


AWAY = dict(Upper=("Head",), Lower=("Head", "Arm", "ForeArm", "Hand"), Feet=("Head", "Arm", "ForeArm", "Hand", "Spine", "Hips"), Hands=("Head", "Leg", "UpLeg", "Foot", "Spine", "Hips"))


def scraps(X, F, small=0.0015):
    """tiny loose pieces that float around the body in many generated models"""
    e = edges(F)
    lab = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(X),) * 2), directed=False)[1][F[:, 0]]
    area = np.bincount(lab, weights=np.linalg.norm(face_normals(X, F, unit=False), axis=1))
    return area[lab] < small * area.sum()


def solid(h, slot):
    """the part of the hero this garment must stay outside of: a collar ignores hair and beard, a skirt ignores the hands"""
    man = mannequin()
    if not hasattr(h, "surface"):
        i = cKDTree(h.T).query(h.Vw)[1]
        h.surface, h.near, h.nearpart, h.own = {}, man.W[i].argmax(1), man.part[i], h.Ww.argmax(1)
    if slot not in h.surface:
        off = [i for i, b in enumerate(BONES) if any(b.endswith(w) if w != "Spine" else b.startswith(w) for w in AWAY.get(slot, ()))]
        off += [i for i, b in enumerate(BONES) if slot == "Feet" and b.endswith("UpLeg")]
        keep = ~(np.isin(h.near, off) | np.isin(h.own, off))[h.Fgood].any(1) & ~scraps(h.Vw, h.Fgood)
        S = h.surface[slot] = Surface(h.Vw, h.Fgood, 120000, keep=keep)
        S.body = Rays(h.Vw, h.Fgood[keep]), face_normals(h.Vw, h.Fgood[keep])
        cut = np.zeros(len(h.Vw), bool)
        cut[h.Fgood[~keep]] = True
        S.rim = cut[h.Fgood[S.tri]].any(1)                                                                      # spots right next to a part that was left out
    return h.surface[slot]


def below_bone(S, k):
    """a bone and everything that hangs on it"""
    out = [k]
    for i in range(len(S.names)):
        if S.parent[i] in out:
            out.append(i)
    return out


def lift(g, X, S, clear, extra):
    """makes room for what is worn below: the lowest layer says how far, and everything above the same spot of skin moves along, so plates and straps stay in front of their lining"""
    extra = np.broadcast_to(extra, len(X))
    if extra.max() <= 0:
        return X
    s, N, _ = S.signed(X)
    return X + N * above(g, np.clip(clear + extra - s, 0, extra) * g.free)[:, None]


def above(g, x):
    """the largest value around every spot of skin, softened. Everything above the same spot gets the same one, so layers keep their order"""
    far = np.zeros(len(skin_samples()[0].p))
    np.maximum.at(far, g.anchor, x)
    i, near = beside()
    far = np.where(near, far[i], 0).max(1)
    for _ in range(6):
        far = (far[i] * near).sum(1) / near.sum(1)
    return far[g.anchor]


_beside = None


def beside():
    """the neighbours of every spot of the skin of the mannequin"""
    global _beside
    if _beside is None:
        S = skin_samples()[0]
        d, i = cKDTree(S.p).query(S.p, k=14, workers=-1)
        _beside = i, (d < 0.026) & (np.einsum("ijk,ik->ij", S.n[i], S.n) > 0.2)
    return _beside


def other_layer(g, deep, way):
    """points with another layer of the same garment above (way = 1) or below them (way = -1), not further away than deep: (points, triangles of that layer, place on the triangle, side of the triangle that looks away from the point, distance)"""
    N = way * (tube().depth(g.X)[1] if getattr(g, "skirt", False) else body_surface().signed(g.X)[1])         # between the legs the closest skin lies sideways, a skirt looks forwards there
    new = made(g) >= 0                                                                                         # new cloth behind a gap is no layer: nothing rides on it
    own = np.where(~new[g.Fw].any(1))[0]
    t, f = Rays(g.X, g.Fw[own]).hit(g.X + 1e-5 * N, N, deep)[:2]
    f = own[np.maximum(f, 0)]
    v = np.where(np.isfinite(t) & ~new)[0]
    A = adjacency(len(g.X), g.Fw).tocsr() + sp.eye(len(g.X)).tocsr()
    near = np.stack([np.asarray(A[v, g.Fw[f[v], i]]).ravel() for i in range(3)]).any(0)                       # the cloth right around a point is not another layer
    v = v[~near]
    f, T = f[v], g.X[g.Fw[f[v]]]
    p = g.X[v] + t[v, None] * N[v]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    area = np.einsum("ij,ij->i", n, n)
    bar = np.stack([np.einsum("ij,ij->i", np.cross(T[:, (i + 2) % 3] - T[:, (i + 1) % 3], p - T[:, (i + 1) % 3]), n) for i in range(3)], 1) / np.maximum(area, 1e-18)[:, None]
    bar = np.clip(bar, 0, 1)
    side = np.where(np.einsum("ij,ij->i", n, N[v]) > 0, 1.0, -1.0)
    low = side * np.einsum("ij,ij->i", p - g.X[v], n) / np.sqrt(np.maximum(area, 1e-18))
    k = low > 2e-5
    if not getattr(g, "skirt", False):                                                                         # the left front of a coat does not ride on the right one: they follow different legs
        k &= np.abs(g.W[v] - np.einsum("ij,ijk->ik", bar, g.W[g.Fw[f]])).sum(1) < 0.3
    return v[k], f[k], (bar / np.maximum(bar.sum(1, keepdims=True), 1e-9))[k], side[k], low[k]


def together(g, X0, X1, W=None):
    """Leather strips over a skirt: when the garment moves from X0 to X1, the upper layer goes along with the layer below it, like a sticker on a cushion. So it stays above it, keeps its distance and follows the same bones"""
    v, f, bar, side, low = g.stack
    if not len(v):
        return X1, W
    at = lambda x: np.einsum("ij,ijk->ik", bar, x[g.Fw[f]])
    D, known = averaging(adjacency(len(X0), g.Fw)), np.zeros((len(X0), 1), bool)
    known[v] = True

    def add(x, new):
        """the points above another layer change to new, the rest of their layer goes along"""
        more = np.zeros_like(x)
        more[v] = new - x[v]
        for _ in range(12):
            more = np.where(known, more, D @ more)
        return x + more

    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    off, a = X0[v] - at(X0), unit(at(vertex_normals(X0, g.Fw)))
    for _ in range(3):                                                                                         # front of a strip, back of the strip, cloth below it
        b = unit(at(vertex_normals(X1, g.Fw)))
        c, w = np.einsum("ij,ij->i", a, b)[:, None], np.cross(a, b)
        turned = off * c + np.cross(w, off) + w * np.einsum("ij,ij->i", w, off)[:, None] / np.maximum(1 + c, 0.1)
        X1 = add(X1, at(X1) + turned)
        W = None if W is None else np.maximum(add(W, at(W)), 0)
    return X1, W


def behind(g, deep=0.03):
    """new cloth behind a gap: its points under the edge of the gap, with the cloth they have to stay below. Same form as other_layer"""
    v = np.where(made(g) >= 0)[0]
    own = np.where(~np.isin(g.Fw, v).any(1) & (getattr(g, "shown", np.ones(len(g.Fw))) > 0))[0]
    if not len(v) or not len(own):
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    N = body_surface().signed(g.X[v])[1]
    t, f = Rays(g.X, g.Fw[own]).hit(g.X[v] - deep * N, N, 2 * deep)
    k = np.isfinite(t)
    v, N, f = v[k], N[k], own[f[k]]
    T, p = g.X[g.Fw[f]], g.X[v] + (t[k] - deep)[:, None] * N
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    bar = np.stack([np.einsum("ij,ij->i", np.cross(T[:, (i + 2) % 3] - T[:, (i + 1) % 3], p - T[:, (i + 1) % 3]), n) for i in range(3)], 1)
    bar = np.maximum(bar, 0)
    return v, f, bar / np.maximum(bar.sum(1, keepdims=True), 1e-18), np.where(np.einsum("ij,ij->i", n, N) > 0, 1.0, -1.0), np.full(len(v), 0.0015)


def ride(g, X, W, size=1.0, riders=None):
    """points just below another layer, for example a lining near its hem or the inner edge of a button flap, move with that layer and stay below it"""
    if riders is None and not hasattr(g, "riders"):
        a, b = other_layer(g, 0.006, 1), behind(g)
        k = ~np.isin(a[0], b[0])
        g.riders = [np.concatenate([p[k], q]) for p, q in zip(a, b)]
    v, f, bar, side, low = g.riders if riders is None else riders
    low = np.minimum(low, 0.0015)
    if len(v):
        T = g.Fw[f]
        for _ in range(2):                                                                                     # twice, because a layer can itself lie below another one
            p, n = np.einsum("ij,ijk->ik", bar, X[T]), np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
            n *= (side / np.maximum(np.linalg.norm(n, axis=1), 1e-12))[:, None]
            X, W = X.copy(), W.copy()
            X[v] -= np.maximum(np.einsum("ij,ij->i", X[v] - p, n) + low * size, 0)[:, None] * n
            W[v] = np.einsum("ij,ijk->ik", bar, W[T])
    return X, W


def head_of(h):
    """the head of a hero as a helmet sees it, see skull()"""
    if not hasattr(h, "skull"):
        h.skull = skull(h.Vw, h.Fgood[(h.Ww[:, BONES.index("Head")] > 0.5)[h.Fgood].all(1)], h.J["Head"], np.cbrt(h.size) * np.cbrt(h.height / 1.75) ** 2)
    return h.skull


def hair(g, h, f):
    """triangles of the hero that would stick out of a helmet: they are left out"""
    out = np.zeros(len(h.F), bool)
    if hasattr(f, "middle"):
        k = np.where((h.W[:, BONES.index("Head")] > 0.5)[h.F].all(1))[0]
        d = h.V[h.F[k]] - f.middle
        far = np.linalg.norm(d, axis=2)
        t = Rays(f.X, g.Fw).hit(np.tile(f.middle, (3 * len(k), 1)), (d / np.maximum(far, 1e-9)[:, :, None]).reshape(-1, 3))[0].reshape(-1, 3)
        out[k] = np.isfinite(t).all(1) & (far > t - 0.004 * h.size).any(1)
    return out


def carry(g, h, extra=0.0):
    """mannequin -> hero: the bones bring the garment into the pose of the hero, the map adds the shape of the body"""
    man = mannequin()
    if not hasattr(g, "cloth"):
        g.cloth = Cloth(g.X, g.Fw, g.height)
    S = skin_samples()[0]
    tri, bar = man.F[S.tri[g.anchor]], S.bar[g.anchor]
    at = lambda field: np.einsum("ij,ij...->i...", bar, field[tri])
    base = skin(g.X, g.W, h.A)
    f = Fit()
    if g.slot in BETA:                                                                                        # stiff: one bone moves all of it
        d = S.tree.query(g.X)[0]
        near = d <= np.percentile(d, 20)
        f.X = base + at(h.T - h.base)[near].mean(0)
        if hasattr(g, "hollow"):                                                                              # a helmet gets the size of this head
            (p, k, middle), head = g.hollow, head_of(h)
            raw = (g.X - middle) / k + p                                                                      # with everything the user has adjusted
            p, k = slip_on((g.raw - middle) / k + p, g.Fw, head) or (p, k * h.size)
            f.middle, f.X = head[0], (raw - p) * k + head[0]
        bone = BONES[int(g.W[0].argmax())]
        f.JI = np.zeros((len(g.X), 4), int)
        f.JI[:, 0] = h.found[bone] if bone in h.found else h.S.parent[h.found["Neck"]]
        f.JW = np.eye(4)[np.zeros(len(g.X), int)]
        return f
    f.X = base + g.cloth.drape(at(h.T - h.base))
    if getattr(g, "skirt", False):                                                                            # a skirt spans creases of the body and does not follow them
        f.X = push_out(hang(g, h, f.X), g.Fw, tube(h), g.clear * h.size + extra, g.links, most=0.15)
    f.X = lift(g, f.X, solid(h, g.slot), g.clear * h.size, extra)
    f.X = push_out(f.X, g.Fw, solid(h, g.slot), g.clear * h.size + extra, g.links, active=g.free)
    W = np.maximum(g.cloth.drape(at(h.TW)), 0)
    if g.slot == "Upper":                                                                                     # a bulky collar lies on the shoulders and follows the chest, not the head
        neck, chest = h.found["Neck"], h.S.parent[h.found["Neck"]]                                             # numbers in the skeleton of this hero
        above = below_bone(h.S, neck)
        up = W[:, above].sum(1)
        W[:, above] = 0
        part = up * (1 - np.exp(-np.maximum(g.height - 0.008, 0) / 0.015))
        W[:, neck] = up - part
        W[:, chest] += part
        r = np.linalg.norm((g.X - man.J["Neck"])[:, :2], axis=1)
        ring = np.clip((0.17 - r) / 0.05, 0, 1) * (g.X[:, 2] > man.J["Neck"][2] - 0.09) * (1 - np.exp(-np.maximum(g.height - 0.008, 0) / 0.01))
        for s in ("Left", "Right"):
            arm = below_bone(h.S, h.found.get(s + "Shoulder", h.found[s + "Arm"]))
            W[:, chest] += W[:, arm].sum(1) * ring
            W[:, arm] *= (1 - ring)[:, None]
    if g.slot == "Feet" and named(g, "greave", "shinguard"):                                                  # a knee plate keeps its shape: it turns halfway with the knee and does not bend around it like cloth
        for s in ("Left", "Right"):
            thigh, shin = h.found[s + "UpLeg"], h.found[s + "Leg"]
            more = np.maximum(W[:, thigh] - W[:, shin], 0) / 2
            W[:, thigh] -= more
            W[:, shin] += more
    if getattr(g, "skirt", False):
        f.X, W = together(g, g.X, f.X, W)
    f.X, W = ride(g, f.X, W, h.size)
    f.JI = np.argsort(-W, 1)[:, :4]
    f.JW = np.take_along_axis(W, f.JI, 1)
    f.JW[f.JW < 0.01] = 0
    f.JW /= np.maximum(f.JW.sum(1, keepdims=True), 1e-9)
    return f
