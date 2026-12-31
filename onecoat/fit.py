"""Fitting: opens the garment, lays it on the mannequin, carries it to every hero, gives it bones and hides the skin below."""
import numpy as np
from scipy.sparse.csgraph import connected_components

from .garment import BETA, adjust, skin_samples, unpose
from .geo import *
from .hero import BONES, PARTS, full_weights, mannequin, skin

CLEAR = dict(Upper=0.007, Lower=0.004, Feet=0.004, Hands=0.004)          # metres between skin and cloth
FREE = 0.015                                                             # from this distance to the skin on, the cloth around a point counts more than the skin below it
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


def open_lids(g):
    """removes the faces that close the openings: they face along the body, and the body passes through them"""
    man = mannequin()
    S = body_surface()
    X, F = g.X, g.Fw
    c, n = X[F].mean(1), face_normals(X, F)
    sd = np.minimum(S.signed(c)[0], S.signed(X)[0][F].max(1))
    pairs = face_pairs(F)
    area = np.linalg.norm(face_normals(X, F, unit=False), axis=1)
    lid = np.zeros(len(F), bool)
    shoes = g.slot == "Lower" and min(covered(g, ENDS["Lower"]).values()) > 0.6
    for name, a, b, facing, reach in openings(g.slot):
        side = np.ones(len(F), bool)
        if name[-1] in "LR":
            side = c[:, 0] * (1 if name[-1] == "L" else -1) > 0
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
        ok = near & (face > 0.45) & (sd < 0.02)
        soft = np.einsum("ij,ij->i", n[pairs[:, 0]], n[pairs[:, 1]]) > np.cos(np.radians(40))
        k = ok[pairs].all(1) & soft
        _, lab = connected_components(sp.coo_matrix((np.ones(k.sum()), (pairs[k, 0], pairs[k, 1])), shape=(len(F),) * 2), directed=False)
        core = near & inside & (face > 0.5) & (across < 0.55)                                                 # a lid crosses the middle of the body, a fold of cloth does not
        a_core, a_all, a_in = (np.bincount(lab, weights=area * w) for w in (core, ok, ok & inside))
        hit = (a_core > 0.12 * a_all) & (a_in > 0.45 * a_all) & (a_core > 0)
        lid |= (hit[lab] & ok) | (core & (across < 0.4))
    # what is left of the lids: small pieces deep inside
    keep = ~lid
    if lid.any():
        k = keep[pairs].all(1)
        _, lab = connected_components(sp.coo_matrix((np.ones(k.sum()), (pairs[k, 0], pairs[k, 1])), shape=(len(F),) * 2), directed=False)
        deep = np.bincount(lab, weights=area * (sd < -0.012)) > 0.9 * np.bincount(lab, weights=area)
        small = np.bincount(lab, weights=area) < 0.01 * area.sum()
        lid |= keep & deep[lab] & small[lab]
    g.opened = int(lid.sum())
    keep_faces(g, ~lid)
    return g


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
    mat = np.tile(g.mat, 3)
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
        if length > longest or (axis < 0.6 * wide and length > 0.12):
            continue
        k = len(loop)
        for i in loop:                                                                                        # a fan around the middle, every triangle in the colour of its border point
            a, c = ev[i, 1], ev[i, 0]
            V.append(np.stack([g.V[a], g.V[c], g.V[ev[loop, 1]].mean(0)]))
            UV.append(np.repeat(g.UV[a][None], 3, 0))
            invs.append(np.array([e[i, 1], e[i, 0], nx]))
            newF.append([nv, nv + 1, nv + 2]), newFw.append([e[i, 1], e[i, 0], nx]), newmat.append(mat[i])
            nv += 3
        X.append(m[None])
        g.W, g.anchor = np.concatenate([g.W, g.W[e[loop, 1]].mean(0)[None]]), np.append(g.anchor, g.anchor[e[loop[0], 1]])
        nx += 1
        closed += 1
    g.closed = closed
    if closed:
        g.V, g.UV, g.X, g.inv = np.concatenate(V), np.concatenate(UV), np.concatenate(X), np.concatenate(invs)
        g.F, g.Fw, g.mat = np.concatenate([g.F, newF]), np.concatenate([g.Fw, newFw]), np.concatenate([g.mat, newmat])


def patch(g, largest=0.045):
    """tears: spots of skin that look out in the middle of the cloth. They get a piece of cloth in the colour of their surroundings, just above the skin"""
    man = mannequin()
    c, n, part = man.V[man.F].mean(1), face_normals(man.V, man.F), man.part[man.F].max(1)
    open_ = ~np.isfinite(Rays(g.X, g.Fw).hit(c - 0.03 * n, n, 0.13)[0])
    pairs = face_pairs(man.F)
    k = open_[pairs[:, 0]] & open_[pairs[:, 1]]
    label = connected_components(sp.coo_matrix((np.ones(k.sum()), (pairs[k, 0], pairs[k, 1])), shape=(len(man.F),) * 2), directed=False)[1]
    area = np.bincount(label, weights=np.linalg.norm(face_normals(man.V, man.F, unit=False), axis=1) / 2 * open_)
    ends = np.bincount(label, weights=open_ & np.isin(part, [PARTS.index(p) for p in ("head", "handL", "handR", "footL", "footR")])) > 0
    island = open_ & (area[label] < largest) & (area[label] > 0.0004) & ~ends[label]
    g.patched = len(np.unique(label[island]))
    if not g.patched:
        return
    for _ in range(2):                                                                                         # two rows more, so that the piece ends below the cloth
        v = np.zeros(len(man.V), bool)
        v[man.F[island]] = True
        island = v[man.F].any(1)
    F = man.F[island]
    u, inv = np.unique(F, return_inverse=True)
    F = inv.reshape(-1, 3)
    P = man.V[u] + vertex_normals(man.V, man.F)[u] * 0.004
    near = cKDTree(g.V[g.F].mean(1) if False else g.X).query(P[F].mean(1))[1]                                  # the closest point of the cloth gives the colour
    first = np.empty(len(g.X), int)
    first[g.inv] = np.arange(len(g.V))
    of = np.zeros(len(g.X), int)
    of[g.Fw] = g.mat[:, None]
    a, b = len(g.V), len(g.X)
    g.V = np.concatenate([g.V, P[F].reshape(-1, 3)])
    g.UV = np.concatenate([g.UV, np.repeat(g.UV[first[near]], 3, 0)])
    g.F = np.concatenate([g.F, a + np.arange(3 * len(F)).reshape(-1, 3)])
    g.Fw, g.inv, g.X = np.concatenate([g.Fw, b + F]), np.concatenate([g.inv, b + F.ravel()]), np.concatenate([g.X, P])
    g.mat = np.concatenate([g.mat, of[near]])
    g.W = np.concatenate([g.W, man.W[u]])
    g.anchor = np.concatenate([g.anchor, skin_samples()[0].tree.query(man.V[u])[1]])
    g.notes.append(f"{g.patched} open spot(s) in the cloth were closed. If they belong to the design, set \"patch\": false.")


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


def drop_lining(g, gap=0.045):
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
    g.lining = int((blocked >= 0.93 * total).sum())
    keep_faces(g, blocked < 0.93 * total)


def keep_faces(g, keep):
    g.F, g.Fw, g.mat = g.F[keep], g.Fw[keep], g.mat[keep]
    used = np.zeros(len(g.X), bool)
    used[g.Fw] = True
    new = np.cumsum(used) - 1
    old_v = used[g.inv]
    newv = np.cumsum(old_v) - 1
    g.F, g.Fw = newv[g.F], new[g.Fw]
    g.V, g.UV, g.inv = g.V[old_v], g.UV[old_v], new[g.inv[old_v]]
    g.X, g.W, g.anchor = g.X[used], g.W[used], g.anchor[used]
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


def push_out(X, F, S, clear, links=None, rounds=4, soft=1.5, hold=0.03, active=True, most=0.07):
    """moves cloth that is too close to the skin outwards; the cloth around it follows softly, so folds and plates keep their shape"""
    clear = np.broadcast_to(clear, len(X)).astype(float)
    L = laplacian(X, F, 0.5, links)
    K = (L.T @ L).tocsc() * soft
    n = len(X)
    everyone = np.arange(n)
    for r in range(rounds):
        s, N, _ = S.signed(X)
        need = np.where(active & (clear - s < most), clear - s, 0)                                             # deeper than that is no cloth below the skin, but a wrong side
        i = np.where(need > 1e-5)[0]
        if not len(i):
            break
        X = X + solve(K, n, [(i, np.full(len(i), 1.0), N[i] * need[i, None]), (everyone, np.full(n, hold * (1 if r else 0.3)), np.zeros((n, 3)))])
    s, N, _ = S.signed(X)
    need = np.where(active & (clear - s < most), np.maximum(clear * 0.6 - s, 0), 0)
    return X + N * need[:, None]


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
    """a glove or boot that covers (nearly) the whole hand or foot simply takes its place: it keeps its own shape and the skin inside is left out"""
    return [PARTS.index(p) for p, much in covered(g, ENDS.get(g.slot, ())).items() if much > 0.72]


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
    g.patched = 0
    if wish.get("patch", g.slot in ("Upper", "Lower")):
        patch(g)
    g.replaces = replaced(g) if wish.get("replace") is None else [PARTS.index(p) for p in ENDS.get(g.slot, ()) if wish["replace"]]
    S = body_surface()
    g.links = layers(g.X, g.Fw)
    _, N, _ = S.signed(g.X)
    g.clear = np.where(np.einsum("ij,ij->i", N, vertex_normals(g.X, g.Fw)) < -0.2, 0.35, 1.0) * CLEAR.get(g.slot, 0.004)      # what is left of the lining stays below the outer cloth
    man, near = mannequin(), skin_samples()[0]
    g.free = ~np.isin(man.part[man.F[near.tri[g.anchor]]].max(1), g.replaces)                               # points at a replaced hand or foot are never pushed
    g.X = push_out(g.X, g.Fw, S, g.clear, g.links, active=g.free)
    g.height = S.signed(g.X)[0]
    return g


# ------------------------------------------------------------------ onto a hero

class Fit:
    """one garment on one hero: X = welded points, JI + JW = bones and weights"""


AWAY = dict(Upper=("Head",), Lower=("Head", "Arm", "ForeArm", "Hand"), Feet=("Head", "Arm", "ForeArm", "Hand", "Spine", "Hips"), Hands=("Head", "Leg", "UpLeg", "Foot", "Spine", "Hips"))


def solid(h, slot):
    """the part of the hero this garment must stay outside of: a collar ignores hair and beard, a skirt ignores the hands"""
    man = mannequin()
    if not hasattr(h, "surface"):
        i = cKDTree(h.T).query(h.Vw)[1]
        h.surface, h.near, h.nearpart, h.own = {}, man.W[i].argmax(1), man.part[i], h.Ww.argmax(1)
    if slot not in h.surface:
        off = [i for i, b in enumerate(BONES) if any(b.endswith(w) if w != "Spine" else b.startswith(w) for w in AWAY.get(slot, ()))]
        off += [i for i, b in enumerate(BONES) if slot == "Feet" and b.endswith("UpLeg")]
        h.surface[slot] = Surface(h.Vw, h.Fgood, 120000, keep=~(np.isin(h.near, off) | np.isin(h.own, off))[h.Fgood].any(1))
    return h.surface[slot]


def below_bone(S, k):
    """a bone and everything that hangs on it"""
    out = [k]
    for i in range(len(S.names)):
        if S.parent[i] in out:
            out.append(i)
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
        bone = BONES[int(g.W[0].argmax())]
        f.JI = np.zeros((len(g.X), 4), int)
        f.JI[:, 0] = h.found[bone] if bone in h.found else h.S.parent[h.found["Neck"]]
        f.JW = np.eye(4)[np.zeros(len(g.X), int)]
        return f
    f.X = base + g.cloth.drape(at(h.T - h.base))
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
    f.JI = np.argsort(-W, 1)[:, :4]
    f.JW = np.take_along_axis(W, f.JI, 1)
    f.JW[f.JW < 0.01] = 0
    f.JW /= np.maximum(f.JW.sum(1, keepdims=True), 1e-9)
    return f
