"""Clothes: reads a raw Meshy garment and puts it on the mannequin without help.

A raw garment has no real size, its arms or legs point somewhere, and its openings are closed with lids. The mannequin is moved, sized and posed
inside the garment until it fills it best. Then both go back to the rest pose together, and everything the body passes through is cut open."""
from pathlib import Path

import re

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components, dijkstra

from . import glb, simplify
from .geo import *
from .hero import BONES, PARTS, mannequin, skin

SLOTS = ("Upper", "Lower", "Feet", "Hands")                             # finished
BETA = ("Head", "Back", "Waist")                                        # may work, no promises
HEAVY, LIGHT = 16000, 12000                                             # models with more triangles than HEAVY are simplified to LIGHT
GAP = 0.008                                                             # metres of air between skin and cloth the placement aims for
WORDS = dict(Upper=("upper", "top", "shirt", "tshirt", "coat", "jacket", "vest", "hoodie", "sweater", "armor", "chest", "torso", "robe", "tunic", "dress"), Lower=("lower", "bottom", "pants", "trousers", "jeans", "shorts", "skirt", "leggings", "legs"),
             Feet=("feet", "foot", "boots", "boot", "shoes", "shoe", "sneakers", "sandals", "flippers", "greaves", "greave"), Hands=("hands", "hand", "gloves", "glove", "gauntlets", "gauntlet", "mittens", "bracers", "bracer", "vambraces", "vambrace", "wristbands"),
             Head=("head", "hat", "cap", "helmet", "hair", "hood", "mask", "goggles", "glasses"), Back=("back", "backpack", "pack", "cape", "wings"), Waist=("waist", "belt", "pouch", "hip", "bag"))


def slot_of(name):
    """the slot is the first word of the file name: Upper_Red_Coat -> Upper"""
    words = name.replace("-", "_").replace(" ", "_").lower().split("_")
    for w in words[:1] + words:
        for slot, known in WORDS.items():
            if w in known:
                return slot
    return None


class Garment:
    """V, F, UV, mat, materials as in the file; X = the welded points where they are now, Fw = triangles of the welded points"""


def views(m):
    """Meshy sometimes draws a garment twice, from the front and from the back, and makes two garments side by side out of it.
    Gives the number of the garment for every face, counted from the left in a front view, and how many there are"""
    first, inv = weld(m.V, 1e-6 * np.ptp(m.V, axis=0).max())
    F = inv[m.F]
    n, lab = components(len(first), F)
    lab = lab[F[:, 0]]
    share = np.bincount(lab, np.linalg.norm(face_normals(m.V, m.F, unit=False), axis=1), n)
    share, x = share / share.sum(), m.V[m.F][:, :, 0]
    low, high = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(low, lab, x.min(1)), np.maximum.at(high, lab, x.max(1))
    groups = []
    for k in np.argsort(low):
        if share[k] < 0.01:
            continue
        if groups and low[k] <= groups[-1][1]:
            groups[-1][1], groups[-1][2] = max(groups[-1][1], high[k]), groups[-1][2] + share[k]
        else:
            groups.append([low[k], high[k], share[k]])
    big = [g for g in groups if g[2] > 0.15]
    borders = [(a[1] + b[0]) / 2 for a, b in zip(big, big[1:])]
    return np.searchsorted(borders, (low + high) / 2)[lab], max(len(big), 1)


def load(path, slot=None, turn=0, piece=None):
    m = glb.read(path)
    if m.skin is not None:
        raise glb.ModelError("this model has a skeleton, so it looks like a hero. Heroes belong into the folder heroes, and clothes are not rigged in Meshy")
    notes = []
    number, count = views(m)
    sizes = np.bincount(number, minlength=count).tolist()
    if piece:                                                                                            # only one of several garments in the file
        if not 1 <= piece <= count:
            raise glb.ModelError(f"there is no piece {piece}: this file holds {count} separate garment(s) side by side")
        m.F, m.mat = m.F[number == piece - 1], m.mat[number == piece - 1]
        used = np.unique(m.F)
        new = np.zeros(len(m.V), int)
        new[used] = np.arange(len(used))
        m.V, m.UV, m.JI, m.JW, m.F = m.V[used], m.UV[used], m.JI[used], m.JW[used], new[m.F]
    if len(m.F) > HEAVY:
        n = simplify.simplify(m, LIGHT)
        notes.append(f"the model had {n:,} triangles, it was made lighter: {len(m.F):,}")
    if turn:                                                                                             # the model does not look to the front
        m.V = m.V @ axis_angle((0, 0, 1), turn).T
    g = Garment()
    g.name, g.path = Path(path).stem, Path(path)
    g.slot = slot or slot_of(g.name)
    if g.slot is None:
        raise glb.ModelError(f"{g.name}: I cannot tell what this is. Start the file name with Upper_, Lower_, Feet_ or Hands_, for example Upper_{g.name}.glb")
    g.V, g.F, g.UV, g.mat, g.materials = m.V, m.F, m.UV, m.mat, m.materials
    mid = (g.V.max(0) + g.V.min(0)) / 2
    g.unit = 1.0 / np.ptp(g.V, axis=0).max()
    g.V = (g.V - mid) * g.unit                                                                           # longest side = 1, middle = 0
    g.first, g.inv = weld(g.V, 1e-6)
    g.X, g.Fw = g.V[g.first], g.inv[g.F]
    ok = (g.Fw[:, 0] != g.Fw[:, 1]) & (g.Fw[:, 1] != g.Fw[:, 2]) & (g.Fw[:, 0] != g.Fw[:, 2])
    g.F, g.Fw, g.mat = g.F[ok], g.Fw[ok], g.mat[ok]
    g.notes, g.count, g.sizes = notes, count, sizes
    return g


# ------------------------------------------------------------------ the mannequin takes the pose of the garment

def pose_matrices(arm=0.0, elbow=0.0, leg=0.0, forward=0.0, follow=None, stand=None):
    """degrees: arm = lifted sideways, elbow = forearm lifted further, leg = legs apart, forward = arms to the front.
    follow = for the left and the right arm: how upper arm and forearm turn on top of that, to lie in the middle of a sleeve (axis times degrees, three numbers each). stand = the same for thigh and shin"""
    man, E = mannequin(), np.eye(3)
    A = {b: np.c_[E, np.zeros(3)] for b in BONES}
    for i, (s, k) in enumerate((("Left", -1), ("Right", 1))):
        turn = lambda R, p: np.c_[R, p - R @ p]
        join = lambda a, b: np.c_[a[:, :3] @ b[:, :3], a[:, :3] @ b[:, 3] + a[:, 3]]
        a = turn(axis_angle((1, 0, 0), -forward) @ axis_angle((0, 1, 0), k * arm), man.J[s + "Arm"])
        half = turn(axis_angle((0, 1, 0), k * max(arm - 20, 0) * 0.25), man.J[s + "Shoulder"])
        a = join(half, a) if arm > 20 else a
        fore = join(a, turn(axis_angle((0, 1, 0), k * elbow), man.J[s + "ForeArm"]))
        for v, b in ((follow[i][:3], "Arm"), (follow[i][3:], "ForeArm")) if follow else ():
            if np.linalg.norm(v) > 0:
                more = turn(axis_angle(v, np.linalg.norm(v)), fore[:, :3] @ man.J[s + b] + fore[:, 3] if b == "ForeArm" else a[:, :3] @ man.J[s + b] + a[:, 3])
                a, fore = join(more, a) if b == "Arm" else a, join(more, fore)
        A[s + "Shoulder"], A[s + "Arm"] = half, a
        A[s + "ForeArm"] = A[s + "Hand"] = fore
        thigh = turn(axis_angle((0, 1, 0), k * leg), man.J[s + "UpLeg"])
        shin = thigh
        for v, b in ((stand[i][:3], "UpLeg"), (stand[i][3:], "Leg")) if stand else ():
            if np.linalg.norm(v) > 0:
                more = turn(axis_angle(v, np.linalg.norm(v)), thigh[:, :3] @ man.J[s + b] + thigh[:, 3])
                thigh, shin = join(more, thigh) if b == "UpLeg" else thigh, join(more, shin)
        A[s + "UpLeg"] = thigh
        A[s + "Leg"] = A[s + "Foot"] = A[s + "ToeBase"] = shin
    return np.stack([A[b] for b in BONES])


def skin_samples():
    """9000 spots spread evenly over the mannequin; the anchors of all garments are numbers of these spots"""
    if "s" not in Body.cache:
        man = mannequin()
        S = Surface(man.V, man.F, 9000, seed=3)
        Body.cache["s"] = S, np.einsum("ij,ijb->ib", S.bar, man.W[man.F[S.tri]]), man.part[man.F[S.tri]].max(1)
    return Body.cache["s"]


class Body:
    """samples of the posed mannequin; the parts the garment does not belong to are left out"""
    cache = {}

    def __init__(self, parts, matrices=None, **pose):
        man = mannequin()
        S, W, part = skin_samples()
        keep = np.isin(part, [PARTS.index(p) for p in parts])
        A = pose_matrices(**pose) if matrices is None else matrices
        self.index = np.where(keep)[0]
        self.rest, self.W, self.part = S.p[keep], W[keep], part[keep]
        self.p = skin(self.rest, self.W, A)
        n = np.einsum("vb,bij,vj->vi", self.W, A[:, :, :3], S.n[keep])
        self.n = n / np.linalg.norm(n, axis=1, keepdims=True)
        self.tree = cKDTree(self.p)

    def cut(self, keep):
        self.rest, self.W, self.part, self.p, self.n, self.index = [x[keep] for x in (self.rest, self.W, self.part, self.p, self.n, self.index)]
        self.tree = cKDTree(self.p)


def misfit(q, qn, tree, B, cover, s, t):
    """how badly the body fits into the garment, in centimetres (0 = the cloth lies everywhere just above the skin)"""
    y = q * s + t
    d, j = B.tree.query(y, distance_upper_bound=0.5)
    j = np.minimum(j, len(B.p) - 1)
    d = np.minimum(d, 0.5) * np.where(np.einsum("ij,ij->i", y - B.p[j], B.n[j]) < 0, -1, 1)
    a = np.where(d < GAP, np.minimum(GAP - d, 0.05) * 3, np.minimum(d - GAP, 0.08)).mean()
    b = np.minimum(tree.query((B.p[cover] - t) / s)[0] * np.mean(s), 0.08).mean() if len(cover) else 0
    return 100 * (a + 0.7 * b)


def samples(g, count=2600, keep=None):
    S = Surface(g.X, g.Fw, count, keep=keep, seed=5)
    fn = face_normals(g.X, g.Fw)
    return S.p, fn[S.tri]


def search(q, qn, body, starts, free, prior=None, lean=lambda x: 0.0):
    """coarse search over many starts, then a fine one from the best few. body(pose) -> Body and the points that must be covered.
    lean(x) decides between solutions that fit equally well, it does not move them"""
    tree = cKDTree(q)
    made = {}

    def get(pose):
        key = tuple(np.round(list(pose.values()), 1))
        if key not in made:
            made[key] = body(**pose)
        return made[key]

    def cost(x):
        s, t, pose = free(x)
        B, cover = get({k: round(float(v), 1) for k, v in pose.items()})
        return misfit(q, qn, tree, B, cover, s, t) + (prior(x, s, t) if prior else 0)

    scored = sorted(((cost(np.array(x)) + lean(x), tuple(x)) for x in starts), key=lambda c: c[0])
    best, tried = None, []
    for c, x in scored:
        if len(tried) == 4:
            break
        if any(np.abs((np.array(x) - np.array(y)) / STEP[:len(x)]).max() < 1.5 for y in tried):
            continue
        tried.append(x)
        x = np.array(x, float)
        simplex = np.vstack([x] + [x + np.eye(len(x))[i] * STEP[i] for i in range(len(x))])
        r = minimize(cost, x, method="Nelder-Mead", options=dict(initial_simplex=simplex, maxfev=260, xatol=1e-3, fatol=2e-3))
        if best is None or r.fun + lean(r.x) < best.fun + lean(best.x):
            best = r
    return best


STEP = np.array([0.08, 0.02, 0.03, 8.0, 0.06, 0.06, 6.0])               # size (log), depth, height, angle, width (log), depth size (log), second angle


def place(g, log=print):
    """puts the garment on the mannequin; g.X is then in metres in the rest pose"""
    dict(Upper=place_upper, Lower=place_lower, Feet=place_feet, Hands=place_hands).get(g.slot, place_beta)(g)
    return g


def sideways(g):
    """tops and trousers are wider than deep. If not, the model looks to the side"""
    wide, deep = np.ptp(g.V[:, 0]), np.ptp(g.V[:, 1])
    return g.slot in ("Upper", "Lower") and wide < (0.92 if g.slot == "Upper" else 0.8) * deep


def ready(path, name, slot=None, turn=None, piece=None, keep_feet=False, swap=False):
    """reads a garment and puts it on the mannequin. turn=None: a model that looks to the side is turned to the front.
    piece=None: of several garments side by side, the one that fits and has the most detail is taken"""
    g = put_on(path, name, slot, turn, piece, swap)
    if piece is None and g.count > 1 and g.slot in ("Upper", "Lower"):                                   # two trouser legs without a belt are one garment: there the whole fits better than a part
        count, whole, each = g.count, g.fit["misfit"], {}
        for k in map(int, np.argsort(-np.array(g.sizes))):                                                         # the one with the most detail first
            each[k] = put_on(path, name, slot, turn, k + 1, swap)
            if each[k].fit["misfit"] < min(0.75 * whole, 5.0):
                break
        best = min(x.fit["misfit"] for x in each.values())
        if best < 0.75 * whole:
            k = max((k for k in each if each[k].fit["misfit"] < 1.3 * best), key=lambda k: len(each[k].F))
            other = max((i for i in range(count) if i != k), key=lambda i: g.sizes[i])
            g = each[k]
            g.fit["piece"] = k + 1
            g.fit.setdefault("asks", []).append((f"The model holds {count} garments side by side, because Meshy drew it from several sides. A new model with only one in it would have more detail. "
                                                 f"The hero wears number {k + 1} from the left: is it the right one?", f"onecoat adjust {{project}} {{name}} --piece {other + 1} --build"))
    if g.slot == "Lower" and not keep_feet and take_off_feet(g):
        g.notes.append("the trousers came with feet or shoes in them. They were taken off, so that every pair of shoes goes with these trousers. To keep them: {adjust} --keep-feet --build")
    if g.fit.get("misfit", 0) > ODD.get("Skirt" if getattr(g, "skirt", False) else g.slot, np.inf):
        g.fit.setdefault("asks", []).append(("This model does not sit like one empty garment. It has to be a single one, upright, with nobody in it. Does it look right in the picture?", "onecoat look {project} --model {name} -o download.png"))
    return g


ODD = dict(Upper=6.5, Lower=6.5, Skirt=11.0, Feet=10.0)                 # a garment that fits the mannequin this badly (in centimetres) is probably not what its name says


def put_on(path, name, slot, turn, piece, swap):
    def one(turn):
        g = load(path, slot, turn, piece)
        g.name, g.swap = name, swap
        return place(g)
    g = load(path, slot, turn or 0, piece)
    g.name, g.swap = name, swap
    if turn is not None or not sideways(g):
        place(g)
    else:
        t, g = min(((t, one(t)) for t in (-90, 90)), key=lambda x: x[1].fit["misfit"])
        g.fit["to_front"] = t
        g.notes.append(f"the model looks to the side, so it was turned by {t} degrees. If it is worn back to front now: {{adjust}} --turn {-t} --build")
    return g


def hollow(g, q, up=(0.25, 0.4, 0.55)):
    """inner radius of a hat or a belt: from the middle axis outwards to the first surface. None if there is no hollow"""
    R, out = Rays(g.X, g.Fw), []
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    d = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    low, high = q[:, 2].min(), q[:, 2].max()
    for u in up:
        t = R.hit(np.repeat([[0.0, 0.0, low + u * (high - low)]], len(a), 0), d, 2.0)[0]
        if np.isfinite(t).mean() > 0.6:
            out.append(np.median(t[np.isfinite(t)]))
    return max(out) if out else None


def loop(q):
    """centre and radius of the widest opening seen from above that is closed all around. None if there is none"""
    p, best = q[:, :2], None
    for x in np.linspace(p[:, 0].min(), p[:, 0].max(), 25)[3:-3]:
        for y in np.linspace(p[:, 1].min(), p[:, 1].max(), 25)[3:-3]:
            d = p - [x, y]
            far = np.linalg.norm(d, axis=1)
            seen = np.bincount(((np.arctan2(d[:, 1], d[:, 0]) + np.pi) / (2 * np.pi) * 15.999).astype(int), minlength=16) > 0
            if seen.sum() >= 14 and far.min() > 0.12 and (best is None or far.min() > best[2]):
                best = x, y, far.min()
    return best


def looks(count=420):
    """directions from the middle of a head, evenly spread, not steeply down"""
    i = np.arange(count) + 0.5
    z, a = 1 - 2 * i / count, np.pi * (1 + 5 ** 0.5) * i
    d = np.stack([np.cos(a) * np.sqrt(1 - z * z), np.sin(a) * np.sqrt(1 - z * z), z], 1)
    return d[z > -0.5]


def eyes(R, c, up, size):
    """height of the eyes. The nose is the only narrow ridge in a face, and it begins between the eyes. None if there is no nose"""
    z = np.arange(c[2] + up - 0.03 * size, c[2] + up - 0.24 * size, -0.003)
    front = lambda x: 1 - R.hit(np.c_[np.full(len(z), c[0] + x * size), np.full(len(z), c[1] - 1), z], np.array([[0, 1.0, 0]]))[0]
    mid, side = np.max([front(-0.004), front(0.0), front(0.004)], 0), np.minimum(front(0.024), front(-0.024))
    ridge = np.where(mid > 0.02, np.clip(mid - np.maximum(side, 0), 0, 0.05 * size), 0)
    ridge = np.convolve(ridge, [0.05, 0.25, 0.4, 0.25, 0.05], "same")
    for _ in range(4):
        tip = int(ridge.argmax())
        low = np.where(ridge < 0.4 * ridge[tip])[0]
        above, below = max(low[low < tip], default=0), min(low[low > tip], default=len(z))
        if ridge[tip] < 0.008 * size:
            return None
        if ridge[tip] < 0.036 * size and z[0] - z[tip] > 0.075 * size:
            return z[above] - 0.28 * (z[above] - z[tip])
        ridge[above:below + 1] = 0                                                                            # a tuft of hair or the edge of the chin
    return None


def skull(V, F, joint, size=1.0):
    """a head with its hair as a helmet sees it: its middle, how far it reaches in every direction of looks(), and how high the eyes are above the middle"""
    R, c = Rays(V, F), np.array(joint, float)
    reach = lambda d: np.maximum(1 - R.hit(c + d, -d)[0], 0)
    c[2] += 0.05
    for _ in range(5):
        left, right, front, back, up = reach(np.array([[1.0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, 1]]))
        c += [(left - right) / 2, (back - front) / 2, up - 0.575 * (left + right)]
    z = eyes(R, c, reach(np.array([[0, 0, 1.0]]))[0], size)
    return c, reach(looks()), (z - c[2] if z is not None else -0.025 * size)


def eye_gap(far, turns, tilts):
    """the gap in a helmet one looks through: height of its upper and lower edge over the middle (None = no such edge). far: distances for every turn (left, right) and every tilt from the top down"""
    high, low = [], []
    for t in far:
        gap = ~np.isfinite(t)
        k = np.where(gap[1:-1] & gap[2:] & ~gap[:-2])[0]
        if gap[0] or not len(k):
            continue
        i = k[0] + 1
        high.append(t[i - 1] * np.sin(tilts[i - 1]))
        j = np.where(~gap[i:])[0]
        if len(j):
            low.append(t[i + j[0]] * np.sin(tilts[i + j[0]]))
    n = len(turns)
    return np.median(high) if len(high) > n / 2 else None, np.median(low) if len(low) > n / 2 else None


def slip_on(X, F, head):
    """where a head sits in a helmet, a hat or in hair, and how big that has to be: (place in the item, size). It just fits all around, touches at the top or leaves room there, and nothing hangs in front of the eyes. None if there is no hollow"""
    (reach, eye), d, found, R, N = head[1:], looks(), [], Rays(X, F), face_normals(X, F)
    N = N * np.sign(np.einsum("ij,ij->i", X[F[:, 0]] - X.mean(0), face_normals(X, F, unit=False)).sum())       # the normals look out of the material
    (low, high) = np.percentile(X, [0, 100], axis=0)
    top, side = d[:, 2] > 0.95, (d[:, 2] < 0.85) & (reach > 0)
    parts = [(x > 0.6) & (d[:, 2] > 0.25) for x in (d[:, 0], -d[:, 0], d[:, 1])] + [(d[:, 1] < -0.5) & (d[:, 2] > 0.35)]        # left, right, back, forehead
    turns, tilts = np.radians([-26, -22, -18, -14, -10, 10, 14, 18, 22, 26]), np.radians(np.arange(60, -46, -3))
    fan = np.stack([np.outer(np.sin(turns), np.cos(tilts)), -np.outer(np.cos(turns), np.cos(tilts)), np.tile(np.sin(tilts), (len(turns), 1))], 2).reshape(-1, 3)
    way = np.concatenate([d, fan])
    for y in np.linspace(low[1], high[1], 21)[2:-2]:
        for z in np.linspace(low[2] - 0.4 * (high[2] - low[2]), high[2], 48)[:-1]:
            p = np.array([(low[0] + high[0]) / 2, y, z])
            far, k = R.hit(np.tile(p, (len(way), 1)), way)
            empty = (np.einsum("ij,ij->i", N[k[:len(d)]], d) < 0)[np.isfinite(far[:len(d)])]                  # inside a solid plume one looks at the backs of its triangles
            far, view = far[:len(d)], far[len(d):].reshape(len(turns), -1)
            hit = np.isfinite(far)
            if (hit & top).sum() < 5 or min(hit[k].mean() for k in parts[:3]) < 0.5:                          # a head is enclosed from the left, the right and behind
                continue
            t = 1.05 * np.median((reach / far)[hit & top])
            around = [(reach / far)[hit & k] for k in parts if hit[k].mean() >= 0.5]
            room = [np.median(x) for x in around]
            s = max(t, 1.05 * np.percentile((reach / far)[hit & side], 85), *(1.03 * np.percentile(x, 85) for x in around))
            score = 0.1 * np.log(s) + 2 * np.log(max(room) / min(room)) + 0.8 * np.log(s / t)
            even = max(room) / min(room) < 1.6
            up, down = eye_gap(view, turns, tilts)
            if up is not None:
                off = (up + down) / 2 * s - eye if down is not None and (up - down) * s < 0.07 else min(up * s - eye - 0.012, 0)
                score += 0.2 * (off / 0.012) ** 2
            found.append((empty.mean() > 0.7, even, s, score, p))
    for real, even in ((True, True), (True, False), (False, True), (False, False)):                           # a hat made of a single layer has no real inside: only then the backs count
        kind = [x for x in found if x[0] == real and x[1] >= even]
        if kind:
            most = 1.4 * min(x[2] for x in kind)                                                              # the largest hollow, not a gap between two layers
            return min((x for x in kind if x[2] <= most), key=lambda x: x[3])[4:1:-2]
    return None


def place_beta(g):
    """BETA: hats and hair, backpacks, belts and pouches become stiff parts on one bone. Often they need size, up and forward by hand"""
    man, q = mannequin(), g.X
    if g.slot == "Head":
        head = man.V[man.part == PARTS.index("head")]
        c, low, top = head.mean(0), head[:, 2].min(), head[:, 2].max()
        r = np.ptp(head[:, 0]) / 2
        s = 2.5 * r / np.ptp(q[:, 0])
        if re.search(r"mask|goggle|glasses|visor", g.name.lower()):                                             # worn in front of the face, a strap goes around the head
            eyes = low + 0.56 * (top - low)
            ring = loop(q)
            wide = head[np.abs(head[:, 2] - eyes) < 0.02]
            if ring:
                s = (np.ptp(wide[:, 0]) + np.ptp(wide[:, 1])) / 4 * 1.1 / ring[2]
                move = np.array([c[0] - ring[0] * s, wide[:, 1].mean() - ring[1] * s, eyes])
            else:
                s = min(s, 2.3 * r / np.ptp(q[:, 0]))
                move = np.array([c[0], wide[:, 1].min() - 0.012 - q[:, 1].min() * s, eyes])
        else:
            head = skull(man.V, man.F[(man.W[:, BONES.index("Head")] > 0.5)[man.F].all(1)], man.J["Head"])
            head = head[0], head[1], 1.553 - head[0][2]                                                       # the mannequin has no nose
            found = slip_on(q, g.Fw, head)
            if found:
                (p, s), g.hollow = found, (*found, head[0])
            move = head[0] - p * s if found else np.array([c[0], c[1], low + 0.62 * (top - low) - q[:, 2].min() * s])
        bone = "Head"
    elif g.slot == "Back":
        s = 0.42 / max(np.ptp(q[:, 2]), 0.6)
        back = man.V[(man.part == 0) & (np.abs(man.V[:, 2] - 1.2) < 0.12) & (np.abs(man.V[:, 0]) < 0.1)][:, 1].max()
        move = np.array([0, back + 0.006 - q[:, 1].min() * s, 1.2])
        bone = "Spine2"
    else:
        waist = man.V[(man.part == 0) & (np.abs(man.V[:, 2] - 1.02) < 0.03)]
        inner = hollow(g, q, (0.35, 0.5, 0.65))
        if inner and np.ptp(q[:, 1]) > 0.4:                                                                   # a belt goes all around
            s = np.ptp(waist[:, 0]) / 2 * 1.02 / inner
            move = np.array([0, waist[:, 1].mean(), 1.02])
        else:
            s = 0.16
            move = np.array([waist[:, 0].max() - q[:, 0].min() * s, waist[:, 1].mean(), 0.96])
        bone = "Hips"
    g.X = g.raw = q * s + move
    g.W = np.zeros((len(g.X), len(BONES)))
    g.W[:, BONES.index(bone)] = 1
    g.anchor = skin_samples()[0].tree.query(g.X)[1]
    g.fit = dict(size=round(float(s), 3), move=np.round(move, 3).tolist(), bone=bone)
    g.notes.append(("BETA: it is put on every head in the right size, but it is not checked for clipping." if hasattr(g, "hollow") else "BETA: this kind of item is attached to one bone and is not fitted.") + " Move it with size, up, forward and left.")


def top_height(q, width=0.10):
    c = q[np.abs(q[:, 0]) < width]
    return np.percentile(c[:, 2], 98) if len(c) else q[:, 2].max()


def place_upper(g):
    man = mannequin()
    q, qn = samples(g)

    def body(arm, elbow):
        B = Body(("torso", "armL", "armR", "legL", "legR"), arm=arm, elbow=elbow)
        r = B.rest
        return B, np.where((B.part == 0) & (r[:, 2] > 1.10) & (r[:, 2] < 1.40))[0]

    top, wide = top_height(q), np.ptp(q[:, 0])
    starts = []
    for s in np.geomspace(0.42, 1.45, 14):
        for arm in (-12, 0, 14, 30, 48, 64):
            for dz in (0.0, 0.05, 0.10):
                starts.append((np.log(s), 0.0, 1.42 + dz - top * s, arm, 0.0, 0.0, 0.0))
    free = lambda x: (np.exp(x[0]) * np.exp([x[4], x[5], 0.0]), np.array([0, x[1], x[2]]), dict(arm=np.clip(x[3], -25, 75), elbow=np.clip(x[6], -30, 30)))
    prior = lambda x, s, t: 6 * (x[4] ** 2 + x[5] ** 2) + 0.0004 * x[6] ** 2 + 40 * max(0, abs(x[1]) - 0.03) + 30 * max(0, abs(x[4]) - 0.2)
    lean = lambda x: 0.00025 * max(0, x[3] - 5) ** 2                                                        # arms that hang down are more likely than lifted ones: they must not go through wide shoulder plates
    r = search(q, qn, body, starts, free, prior, lean)
    s, t, pose = free(r.x)
    g.X = g.X * s + t
    pose = {k: float(v) for k, v in pose.items()}
    turn, lines = into_sleeves(g, pose)
    loose = None
    if (q[:, 2] * s[2] + t[2] < 0.90).mean() > 0.1:                                                            # a coat or a dress that goes down over the hips: its skirt must not hang on to the hands
        if not lines:                                                                                         # no long sleeves: only the cloth above the waist knows where the arms were
            pose["arm"], pose["elbow"] = upper_arms(q, qn, s, t), 0.0
        loose = np.ones(len(g.X), bool)
        for line, wide in lines:
            d, k = cKDTree(line).query(g.X, workers=-1)
            loose &= d > 1.5 * wide[k] + 0.01
    arms = which_sleeve(g.X, g.Fw, lines) if lines else None
    if loose is not None and arms is not None:
        loose &= arms == 0
    pose |= turn
    g.fit = dict(size=np.round(s, 3).tolist(), move=np.round(t, 3).tolist(), misfit=round(float(r.fun), 2), **{k: np.round(v, 1).tolist() for k, v in pose.items()})
    unpose(g, ("torso", "armL", "armR", "legL", "legR"), pose, loose=loose, arms=arms)
    return g


def upper_arms(q, qn, s, t):
    """how far the arms were lifted, judged by the cloth above the waist and without forearms"""
    top = q[:, 2] * s[2] + t[2] > 1.0
    best = None
    for arm in range(-20, 77, 4):
        B = Body(("torso", "armL", "armR"), arm=float(arm))
        B.cut(~forearms(B))
        c = misfit(q[top], qn[top], None, B, [], s, t) + 0.00025 * max(0, arm - 5) ** 2
        if best is None or c < best[0]:
            best = c, float(arm)
    return best[1]


def forearms(B):
    return B.W[:, [BONES.index(x + b) for x in ("Left", "Right") for b in ("ForeArm", "Hand")]].sum(1) > 0.5


def middle_line(rays, p, u, step=0.012, reach=0.11, count=24):
    """follows a sleeve from the spot p in the direction u: the middles of the rings of cloth and how wide they are, until there is no closed ring any more"""
    line, wide = [], []
    while len(line) < 80:
        x = np.cross(u, [0.3, 0.5, 0.8])
        x /= np.linalg.norm(x)
        w = np.linspace(0, 2 * np.pi, count, endpoint=False)
        d = np.cos(w)[:, None] * x + np.sin(w)[:, None] * np.cross(u, x)
        t = rays.hit(np.repeat(p[None], count, 0), d, reach)[0]
        ok = np.isfinite(t)
        if ok.mean() < 0.8:
            break
        line.append(p + (d * np.where(ok, t, np.median(t[ok]))[:, None]).mean(0))
        wide.append(np.median(t[ok]))
        if len(line) > 4:
            way = line[-1] - line[-5]
            u = u * 0.6 + way / np.linalg.norm(way) * 0.4
            u /= np.linalg.norm(u)
        p = line[-1] + u * step
    return np.array(line).reshape(-1, 3), np.array(wide)


def into_sleeves(g, pose, off=0.012):
    """Meshy often bends sleeves as if the arms were relaxed, and left and right differ. Each arm then follows the middle of its sleeve down to the cuff.
    Arms that already lie in the middle, and garments without sleeves over the elbow, stay as they are. Also returns the sleeves below the elbow (middle line, width)"""
    man, rays, lines = mannequin(), Rays(g.X, g.Fw), []
    follow, unit = np.zeros((2, 6)), lambda v: v / np.linalg.norm(v)

    def toward(a, b):
        """the turn that takes the direction a to the direction b (axis times degrees)"""
        axis = np.cross(unit(a), unit(b))
        return unit(axis) * np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1))) if np.linalg.norm(axis) > 1e-6 else np.zeros(3)

    for i, side in enumerate(("Left", "Right")):
        def joints():
            A = pose_matrices(**pose, follow=follow.tolist())
            return [A[BONES.index(side + b)][:, :3] @ man.J[side + b] + A[BONES.index(side + b)][:, 3] for b in ("Arm", "ForeArm", "Hand")]

        a, b, c = joints()
        for u in (0.45, 0.6, 0.75, 0.9):
            line, wide = middle_line(rays, a + u * (b - a), unit(b - a))
            if len(line) > 5:
                break
        else:
            continue
        far = np.linalg.norm(line - a, axis=1)
        long = np.linalg.norm(b - a)
        if far.max() > long * 0.95:                                                                           # the sleeve reaches the elbow: is the elbow in its middle?
            at = line[np.abs(far - long).argmin()]
            if off < np.linalg.norm(at - b) < 0.12:
                follow[i, :3] = toward(b - a, at - a)
                a, b, c = joints()
        end = line[-3:].mean(0)
        below = (line - b) @ unit(end - b) > -0.02
        if below.any() and far.max() > long * 0.95:
            lines.append((line[below], wide[below]))
        if (end - b) @ unit(line[-1] - line[-5]) > 0.06:                                                      # and it goes on over the forearm: does the arm come out in the middle of the cuff?
            miss = np.linalg.norm(np.cross(end - b, unit(c - b)))
            turn = toward(c - b, end - b)
            if miss > off and np.linalg.norm(turn) < 110:
                follow[i, 3:] = turn
    return dict(follow=np.round(follow, 1).tolist()) if follow.any() else {}, lines


def into_legs(g, pose, off=0.015):
    """the same for trousers: each leg follows the middle of its trouser leg down to the ankle"""
    man, rays, stand = mannequin(), Rays(g.X, g.Fw), np.zeros((2, 6))
    unit = lambda v: v / np.linalg.norm(v)

    def toward(a, b):
        axis = np.cross(unit(a), unit(b))
        return unit(axis) * np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1))) if np.linalg.norm(axis) > 1e-6 else np.zeros(3)

    for i, side in enumerate(("Left", "Right")):
        def joints():
            A = pose_matrices(**pose, stand=stand.tolist())
            return [A[BONES.index(side + b)][:, :3] @ man.J[side + b] + A[BONES.index(side + b)][:, 3] for b in ("UpLeg", "Leg", "Foot")]

        a, b, c = joints()
        for u in (0.35, 0.5, 0.65, 0.8):
            line, _ = middle_line(rays, a + u * (b - a), unit(b - a), reach=0.16)
            if len(line) > 5:
                break
        else:
            continue
        far, long = np.linalg.norm(line - a, axis=1), np.linalg.norm(b - a)
        if far.max() < long * 0.95:                                                                           # shorts
            continue
        at = line[np.abs(far - long).argmin()]
        if off < np.linalg.norm(at - b) < 0.12:
            stand[i, :3] = toward(b - a, at - a)
            a, b, c = joints()
        far, long = np.linalg.norm(line - b, axis=1) * np.sign((line - b) @ unit(c - b)), np.linalg.norm(c - b)
        if far.max() > long * 0.5:
            at = line[np.abs(far - min(long * 0.9, far.max())).argmin()]
            turn = toward(c - b, at - b)
            if np.linalg.norm(np.cross(at - b, unit(c - b))) > off and np.linalg.norm(turn) < 35:
                stand[i, 3:] = turn
    return dict(stand=np.round(stand, 1).tolist()) if stand.any() else {}


def waist(q, s, t, bins=12):
    """how wide the upper edge of trousers or a skirt is, compared with the body there (1 = it lies on the skin all around)"""
    y, S = q * s + t, skin_samples()[0].p
    top = np.percentile(y[:, 2], 99.7)
    out = []
    for p in (y[y[:, 2] > top - 0.02], S[(np.abs(S[:, 2] - top + 0.01) < 0.025) & (skin_samples()[2] == 0)]):
        a, r = ((np.arctan2(p[:, 1], p[:, 0]) + np.pi) / (2 * np.pi) * (bins - 1e-6)).astype(int), np.hypot(p[:, 0], p[:, 1])
        far = np.zeros(bins)
        np.maximum.at(far, a, r)
        out.append(far)
    k = (out[0] > 0) & (out[1] > 0)
    return float(np.sort(out[0][k] / out[1][k])[: bins // 4].mean()) if k.sum() > bins / 2 else 1.0


def one_ring(F, X, z=0.70):
    """a skirt: below the crotch the cloth runs once around both legs. Trousers have a gap there, open to the front and to the back. Shorts under a skirt count as trousers: they have cloth between the legs"""
    low, rays = X[:, 2].min(), Rays(X, F)
    z = max(z, low + 0.04)
    w = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    t = rays.hit(np.repeat([[0.0, 0.0, z]], 32, 0), np.stack([np.cos(w), np.sin(w), 0 * w], 1), 0.6)[0]
    if np.isfinite(t).mean() < 0.85 or np.median(t[np.isfinite(t)]) < 0.1:
        return False
    p = np.array([[0.0, y, h] for h in np.linspace(low + 0.02, z, 7) for y in (-0.04, 0.0, 0.04)])
    legs = []
    for side in ([1.0, 0, 0], [-1.0, 0, 0]):
        way = np.repeat([side], len(p), 0)
        inner, outer = rays.hit(p, way, 1.0)[0], 1.0 - rays.hit(p + way, -way, 1.0)[0]                         # from the middle outwards, and from outside
        k = np.isfinite(inner) & np.isfinite(outer)
        legs.append((inner[k] < 0.6 * outer[k]).sum() / len(p))
    return min(legs) < 0.5


def place_lower(g):
    q, qn = samples(g)

    def body(leg):
        B = Body(("torso", "legL", "legR", "footL", "footR"), leg=leg)
        r = B.rest
        return B, np.where((r[:, 2] > 0.78) & (r[:, 2] < 1.02))[0]

    top = top_height(q, 0.2)
    starts = [(np.log(s), 0.0, 1.045 + dz - top * s, leg, 0.0, 0.0) for s in np.geomspace(0.35, 1.3, 20) for leg in (-3, 3, 9, 16) for dz in (-0.03, 0.02)]
    free = lambda x: (np.exp(x[0]) * np.exp([x[4], x[5], 0.0]), np.array([0, x[1], x[2]]), dict(leg=np.clip(x[3], -8, 40)))
    prior = lambda x, s, t: 6 * (x[4] ** 2 + x[5] ** 2) + 25 * max(0, abs(top * s[2] + t[2] - 1.05) - 0.03) + 40 * max(0, abs(x[1]) - 0.04) + 30 * max(0, abs(x[4]) - 0.2)
    r = search(q, qn, body, starts, free, prior)
    edge = np.concatenate([q, g.X])
    edge = edge[edge[:, 2] > edge[:, 2].max() - 0.25 * np.ptp(edge[:, 2])]
    s, t, pose = free(r.x)
    g.skirt = skirt = one_ring(g.Fw, g.X * s + t)
    long = not skirt and q[:, 2].min() * s[2] + t[2] < 0.12                                                   # trousers that reach the ankles have the right size, even with a very slim waist
    if waist(edge, s, t) < 0.9 and not long or skirt and pose["leg"] > 5:                                     # a wide skirt fits better the smaller it is and the wider the legs stand, until nobody gets into it
        most = 4 if skirt else 40
        free = lambda x: (np.exp(x[0]) * np.exp([x[4], x[5], 0.0]), np.array([0, x[1], x[2]]), dict(leg=np.clip(x[3], -8, most)))
        starts = [x for x in starts if x[3] <= most]
        r = search(q, qn, body, starts, free, lambda x, s, t: prior(x, s, t) + 40 * max(0, 1.0 - waist(edge, s, t)) + 8 * max(0, waist(edge, s, t) - 1.2))
    s, t, pose = free(r.x)
    g.X = g.X * s + t
    pose, better = {k: float(v) for k, v in pose.items()}, 0.0
    if not skirt:
        more, tree, parts = into_legs(g, pose), cKDTree(q), ("torso", "legL", "legR", "footL", "footR")
        if more:
            cover = lambda B: np.where((B.rest[:, 2] > 0.2) & (B.rest[:, 2] < 1.02))[0][::3]
            old, new = (misfit(q, qn, tree, B, cover(B), s, t) for B in (Body(parts, **pose), Body(parts, **pose, **more)))
            if new < old:
                pose, better = pose | more, old - new
    g.fit = dict(size=np.round(s, 3).tolist(), move=np.round(t, 3).tolist(), misfit=round(float(r.fun - better), 2), waist=round(waist(edge, s, t), 2), **{k: np.round(v, 1).tolist() for k, v in pose.items()})
    unpose(g, ("torso", "legL", "legR"), pose, legs=None if skirt else which_leg(g.X, g.Fw))
    return g


def along_cloth(X, F, starts, keep=None):
    """how far every point is from each of these groups of points, counted along the cloth; and the number of the piece of cloth it belongs to"""
    n = len(X)
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    e = e if keep is None else e[keep[e].all(1)]
    A = sp.coo_matrix((np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1) + 1e-9, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    return [dijkstra(A, directed=False, indices=np.where(s)[0], min_only=True) if s.any() else np.full(n, np.inf) for s in starts], connected_components(A, directed=False)[1]


def which_sleeve(X, F, lines):
    """1 = hangs on the left sleeve below the elbow, -1 = on the right one, 0 = the rest. Counted along the cloth, because pockets and hips often touch a sleeve that hangs down"""
    out = np.zeros(len(X), int)
    for line, wide in lines:
        if len(line) < 4:
            continue
        side, way = np.sign(line[:, 0].mean()), (line[-1] - line[0]) / np.linalg.norm(line[-1] - line[0])
        d, k = cKDTree(line).query(X, workers=-1)
        below = (X - line[0]) @ way > 0
        outer = below & (np.abs(d - wide[k]) < 0.35 * wide[k]) & ((X[:, 0] - line[k, 0]) * side > 0.3 * wide[k])
        body = below & (X[:, 0] * side < line[k, 0] * side - 1.5 * wide[k] - 0.01)
        (a, b), part = along_cloth(X, F, (outer, body), below)
        near = below & (a < b)
        for p in np.unique(part[below & ~np.isfinite(np.minimum(a, b))]):                                    # a strap or a button that is not joined to the cloth
            q = below & (part == p)
            near[q] = (d[q] < 1.4 * wide[k[q]] + 0.005).mean() > 0.6
        out[near] = side
    return out


def which_leg(X, F, low=0.5, high=0.62):
    """the leg every point below the crotch hangs on: 1 = left, -1 = right, 0 = unknown. Counted along the cloth from the thighs down, because wide cuffs often touch or cross in the middle"""
    out, legs = np.zeros(len(X), int), X[:, 2] < high
    far, part = along_cloth(X, F, [legs & (X[:, 2] > low) & (X[:, 0] * side > 0.01) for side in (1, -1)], legs)
    near = np.minimum(*far)
    out[legs & np.isfinite(near)] = np.where(far[0] < far[1], 1, -1)[legs & np.isfinite(near)]
    lost = legs & ~np.isfinite(near)                                                                          # a cuff that is not joined to its trouser leg
    for k in np.unique(part[lost]):
        x = X[lost & (part == k), 0]
        if len(x) > 2 and abs(np.mean(x)) > 0.25 * np.ptp(x):
            out[lost & (part == k)] = np.sign(np.mean(x))
    return out


def unpose(g, parts, pose, matrices=None, pick=None, loose=None, legs=None, arms=None):
    """garment and mannequin go back to the rest pose together. Every point also remembers its anchor, the spot of the skin it belongs to.
    loose = points that cannot belong to a forearm, because there is no sleeve. legs, arms = the leg or the sleeve each point hangs on (see which_leg, which_sleeve)"""
    pick = np.ones(len(g.X), bool) if pick is None else pick
    B = Body(parts, matrices, **pose)
    N = vertex_normals(g.X, g.Fw)
    d, i = B.tree.query(g.X[pick], k=24)
    if loose is not None and loose[pick].any():
        rest = np.where(~forearms(B))[0]
        d[loose[pick]], k = cKDTree(B.p[rest]).query(g.X[pick][loose[pick]], k=24)
        i[loose[pick]] = rest[k]
    for side, other in ((1, "Right"), (-1, "Left")) if legs is not None else ():
        mine = legs[pick] == side
        if mine.any():
            rest = np.where(B.W[:, [BONES.index(other + b) for b in ("UpLeg", "Leg", "Foot", "ToeBase")]].sum(1) < 0.5)[0]
            d[mine], k = cKDTree(B.p[rest]).query(g.X[pick][mine], k=24)
            i[mine] = rest[k]
    for side, name in ((1, "Left"), (-1, "Right")) if arms is not None else ():
        mine = arms[pick] == side
        if mine.any():
            rest = np.where(B.W[:, [BONES.index(name + b) for b in ("Arm", "ForeArm", "Hand")]].sum(1) > 0.5)[0]
            d[mine], k = cKDTree(B.p[rest]).query(g.X[pick][mine], k=24)
            i[mine] = rest[k]
    ok = np.einsum("ijk,ik->ij", B.n[i], N[pick]) > 0.1
    j = i[np.arange(len(i)), np.where(ok.any(1) & (d[:, 0] < 0.12), ok.argmax(1), 0)]
    if not hasattr(g, "W"):
        g.W, g.anchor = np.zeros((len(g.X), len(BONES))), np.zeros(len(g.X), int)
    W = np.zeros_like(g.W)
    W[pick] = B.W[j]
    A = adjacency(len(g.X), g.Fw)
    W = smooth(W, A, 12, 0.6, pick)
    W[pick] /= np.maximum(W[pick].sum(1, keepdims=True), 1e-9)
    M = np.einsum("vb,bij->vij", W[pick], pose_matrices(**pose) if matrices is None else matrices)
    g.X = g.X.copy()
    g.X[pick] = np.einsum("vij,vj->vi", np.linalg.inv(M[:, :, :3]), g.X[pick] - M[:, :, 3])
    g.W[pick], g.anchor[pick] = W[pick], B.index[j]


# ------------------------------------------------------------------ boots and gloves: left and right are placed one after the other

def cut_length(X, F, u, at):
    """how much cloth the upright plane x*u = at goes through"""
    d = X @ u - at
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    f = F[(np.sign(d[F]).sum(1) % 3) != 0]
    if not len(f):
        return 0.0
    s = np.sign(d[f])
    lone = np.where(s[:, 0] == s[:, 1], 2, np.where(s[:, 0] == s[:, 2], 1, 0))                                # the corner that is alone on its side
    r = np.arange(len(f))
    p, a, b = f[r, lone], f[r, (lone + 1) % 3], f[r, (lone + 2) % 3]
    cross = lambda q: X[p] + (X[q] - X[p]) * (d[p] / (d[p] - d[q]))[:, None]
    return float(np.linalg.norm(cross(a) - cross(b), axis=1).sum())


def halves(g):
    """True for every point of the left half (the wearer's left, which is on the right in a front view). A single boot or glove gets a mirrored twin"""
    c = g.X[g.Fw].mean(1)
    area = np.linalg.norm(face_normals(g.X, g.Fw, unit=False), axis=1)
    best = None
    for angle in (0, 10, -10, 20, -20, 30, -30, 45, -45, 60, -60):                                           # the line between the two may be slanted
        u = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle)), 0])
        x = c @ u
        order = np.argsort(x)
        share = np.cumsum(area[order]) / area.sum()
        spots = np.searchsorted(share, np.linspace(0.34, 0.66, 17))
        middle = np.arange(spots[0], spots[-1])
        gap = middle[np.diff(x[order])[middle].argmax()]                                                     # and the widest gap
        for k in (gap, *spots):
            part, at = share[k], (x[order[k]] + x[order[k + 1]]) / 2
            cost = cut_length(g.X, g.Fw, u, at) + 0.0005 * abs(angle) + 0.1 * abs(part - 0.5)
            if best is None or cost < best[0]:
                best = cost, x > at
    if best[0] < 0.9:                                                                                        # a pair with a gap (or a narrow bridge) between the two. A single boot is cut through much more
        side = best[1]
        group = components(len(g.X), g.Fw)[1][g.Fw[:, 0]]                                                           # parts that hang together stay together, unless they are the bridge
        n = group.max() + 1
        on = np.bincount(group, weights=area * side, minlength=n) / np.maximum(np.bincount(group, weights=area, minlength=n), 1e-12)
        side = np.where(on[group] > 0.9, True, np.where(on[group] < 0.1, False, side))
        both = np.zeros(len(g.X), int)
        np.bitwise_or.at(both, g.Fw.ravel(), np.repeat(np.where(side, 1, 2), 3))
        if (both == 3).any():                                                                                 # joined in the middle: cut the bridge
            mixed = (both[g.Fw] == 3).any(1)
            drop_faces(g, ~mixed)
            side = side[~mixed]
            group = components(len(g.X), g.Fw)[1][g.Fw[:, 0]]                                                 # and what is left of it
            size = np.bincount(group, weights=area[~mixed])
            keep = size[group] > 0.002 * area.sum()
            drop_faces(g, keep)
            side = side[keep]
        left = np.zeros(len(g.X), bool)
        left[g.Fw[side]] = True
        return left
    k = len(g.X)
    mirrored = g.X * [-1, 1, 1]
    gap = 0.75 * np.ptp(g.X[:, 0])
    g.X = np.concatenate([g.X + [gap, 0, 0], mirrored - [gap, 0, 0]])
    g.Fw = np.concatenate([g.Fw, g.Fw[:, ::-1] + k])
    m = len(g.V)
    g.V, g.UV, g.inv = np.concatenate([g.V, g.V * [-1, 1, 1]]), np.concatenate([g.UV, g.UV]), np.concatenate([g.inv, g.inv + k])
    g.first = np.concatenate([g.first, g.first + m])
    g.F, g.mat = np.concatenate([g.F, g.F[:, ::-1] + m]), np.concatenate([g.mat, g.mat])
    g.notes.append("only one side found, the other one is its mirror image")
    return np.arange(2 * k) < k


def take_off_feet(g):
    """Meshy likes to put feet or shoes into trousers. Where a thin ankle comes out of a much wider hem, everything below the hem goes. True if something was taken off.
    Trousers whose boots are part of the design have no such jump and stay as they are"""
    from .fit import keep_faces, trim
    p, drop, tops = Surface(g.X, g.Fw, 400000, seed=1).p, np.zeros(len(g.Fw), bool), []
    heights = np.arange(0.01, 0.62, 0.005)
    for side in (1, -1):
        q = p[(p[:, 0] * side > 0) & (p[:, 2] < 0.65)]
        q = q[np.argsort(q[:, 2])]
        box = np.full((len(heights), 4), np.nan)                                                              # middle and size of the leg at every height
        for i, z in enumerate(heights):
            a = q[slice(*np.searchsorted(q[:, 2], [z - 0.004, z + 0.004])), :2]
            if len(a) > 30:
                low, high = np.percentile(a, [1.5, 98.5], axis=0)
                box[i] = *(low + high) / 2, *(high - low)
        area = box[:, 2] * box[:, 3]
        if np.isnan(area[:60]).any():                                                                         # nothing between floor and knee
            continue
        near = np.where((heights > 0.045) & (heights < 0.25))[0]
        ankle = near[area[near].argmin()]
        jump = [i for i in range(ankle, len(heights) - 6) if area[i + 3] > 1.6 * area[i] and area[i + 6] > 1.4 * area[i]]
        if not jump or np.nanmax(box[:7, 3]) < 1.5 * box[ankle, 3]:                                           # no hem above the ankle, or no foot below it
            continue
        i = jump[0]

        def sector(p):
            p = p - box[i, :2]
            return np.linalg.norm(p, axis=1), (np.degrees(np.arctan2(p[:, 1], p[:, 0])) // 15 % 24).astype(int)

        def radius(low, high, share):                                                                         # of the leg between two heights, in 24 directions
            r, a = sector(q[slice(*np.searchsorted(q[:, 2], [low, high])), :2])
            out = np.array([np.percentile(r[a == k], share) if (a == k).sum() > 5 else np.nan for k in range(24)])
            ok = np.where(~np.isnan(out))[0]
            return np.interp(np.arange(24), ok, out[ok], period=24)
        between = (radius(heights[i] - 0.01, heights[i] + 0.002, 25) + radius(heights[i + 5] - 0.006, heights[i + 5] + 0.006, 80)) / 2
        r, a = sector(q[:, :2])
        rim = np.full(24, heights[i])
        for k in range(24):                                                                                   # how far down the cuff hangs in this direction
            z = q[(a == k) & (r > between[k]) & (q[:, 2] > heights[i] - 0.05) & (q[:, 2] < heights[i + 5]), 2][::-1]
            if len(z) > 3:
                gap = np.where(-np.diff(z) > 0.006)[0]
                rim[k] = z[gap[0]] if len(gap) else z[-1]
        rim = np.minimum(rim, np.minimum(np.roll(rim, 1), np.roll(rim, -1)))
        r, a = sector(g.X[:, :2])
        z = g.X[:, 2]
        foot = (g.X[:, 0] * side > 0) & ((z < rim[a] - 0.006) | (z < heights[i] + 0.04) & (r < between[a]))
        drop |= foot[g.Fw].any(1)
        tops.append((side, heights[i] + 0.06))
    if not drop.any():
        return False
    g.X, keep = trim(g.X, g.Fw, ~drop)
    keep_faces(g, keep)
    rim = np.unique(border_edges(g.Fw))                                                                       # these openings stay open
    g.rim = rim[np.any([(g.X[rim, 0] * side > 0) & (g.X[rim, 2] < top) for side, top in tops], axis=0)]
    return True


def drop_faces(g, keep):
    g.F, g.Fw, g.mat = g.F[keep], g.Fw[keep], g.mat[keep]


def settle(cost, x, step, times, args=()):
    """the best place near x"""
    return minimize(cost, x, args=args, method="Nelder-Mead", options=dict(initial_simplex=np.vstack([x] + [x + np.eye(len(x))[i] * step[i] for i in range(len(x))]), maxfev=times, xatol=1e-3, fatol=2e-3))


def place_feet(g):
    man = mannequin()
    left = halves(g)
    if getattr(g, "swap", False):                                                                           # the two change places
        g.X = g.X + np.where(left, -1, 1)[:, None] * [np.ptp(g.X[:, 0]), 0, 0]
        left = ~left
    E = np.c_[np.eye(3), np.zeros(3)]
    A = np.stack([E] * len(BONES))
    for s in ("Left", "Right"):                                                                             # the shaft of a raw boot stands upright, so the shin does too
        R = rot_between(man.J[s + "Leg"] - man.J[s + "Foot"], np.array([0, 0, 1.0]))
        A[BONES.index(s + "Leg")] = A[BONES.index(s + "UpLeg")] = np.c_[R, man.J[s + "Foot"] - R @ man.J[s + "Foot"]]
    side = {}
    for pick, name in ((left, "Left"), (~left, "Right")):
        keep = pick[g.Fw].all(1)
        q, qn = samples(g, 1500, keep)
        B = Body(("foot" + name[0], "leg" + name[0]), A)
        B.cut(B.rest[:, 2] < 0.55)
        foot = np.where(B.part == PARTS.index("foot" + name[0]))[0][::4]
        z0 = q[:, 2].min()
        base = q[q[:, 2] < z0 + 0.12 * np.ptp(q[:, 2])]
        mid = np.r_[(base[:, :2].max(0) + base[:, :2].min(0)) / 2, z0]
        F = g.Fw[keep]
        side[name] = dict(pick=pick, q=q - mid, B=B, foot=foot, rays=Rays(g.X - mid, F), mid=mid, ankle=man.J[name + "Foot"], toe=man.J[name + "ToeBase"], size=np.linalg.norm(np.ptp(base[:, :2], axis=0)))

    def free(x, d, size=None):
        s = np.exp(x[0] if size is None else size[0]) * np.exp([0, 0, x[4]])
        R = axis_angle((0, 0, 1), x[3])
        return s, R, np.array([d["centre"][0] + x[1], d["centre"][1] + x[2], 0.001])

    def cost(x, d, size=None):
        s, R, t = free(x, d, size)
        B = d["B"]
        y = (d["q"] * s) @ R.T + t
        dist, j = B.tree.query(y)
        dist = dist * np.where(np.einsum("ij,ij->i", y - B.p[j], B.n[j]) < 0, -1, 1)
        a = np.where(dist < GAP, np.minimum(GAP - dist, 0.05) * 3, np.minimum(dist - GAP, 0.08)).mean()
        o, w = (B.p[d["foot"]] - t) @ R / s, B.n[d["foot"]] @ R / s                                           # is there boot in front of every spot of the foot?
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        bare = ~np.isfinite(d["rays"].hit(o, w, 0.12 / s[0])[0])
        turn = (x[3] + 180) % 360 - 180
        return 100 * (a + 0.09 * bare.mean()) + 0.004 * abs(turn) + 8 * x[4] ** 2

    step = np.array([0.08, 0.012, 0.02, 10.0, 0.08])
    for d in side.values():
        p = d["B"].p[d["B"].part >= 8][:, :2]
        d["centre"] = (p.max(0) + p.min(0)) / 2
        long = np.linalg.norm(np.ptp(p, axis=0))
        starts = [np.array([np.log(long * f / d["size"]), 0, y, a, 0]) for f in (0.95, 1.1, 1.3, 1.6, 2.1) for y in (-0.03, 0.02) for a in (0, 25, -25, 50, -50, 80, -80, 120, -120, 180)]
        d["tries"] = [settle(cost, x, step, 220, (d,)) for x in sorted(starts, key=lambda x: cost(x, d))[:4]]
    L, R = side["Left"], side["Right"]                                                                        # a pair is worn alike: what fits one foot best is also tried on the other
    for d, o in ((L, R), (R, L)):
        x, own = min(o["tries"], key=lambda r: r.fun).x, min(d["tries"], key=lambda r: r.fun).x
        d["more"] = settle(cost, np.r_[x[0], -x[1], x[2], own[3], x[4]], step * 0.5, 160, (d,))
    for d in (L, R):
        d["tries"].append(d["more"])
    L["best"], R["best"] = min(((a, b) for a in L["tries"] for b in R["tries"]), key=lambda p: p[0].fun + p[1].fun + 25 * abs(p[0].x[2] - p[1].x[2]) + 4 * abs(p[0].x[0] - p[1].x[0]))
    size = np.array([np.mean([d["best"].x[0] for d in side.values()])])                                       # both boots get the same size
    X = g.X.copy()
    for d in side.values():
        x = d["best"].x
        r = settle(cost, x, step * 0.5, 160, (d, size))
        s, R, t = free(r.x, d, size)
        X[d["pick"]] = ((g.X[d["pick"]] - d["mid"]) * s) @ R.T + t
        d["fun"], d["turn"] = float(r.fun), float((r.x[3] + 180) % 360 - 180)
    g.X = X
    g.fit = dict(size=round(float(np.exp(size[0])), 3), misfit=round(float(np.mean([d["fun"] for d in side.values()])), 2), turned=[round(d["turn"]) for d in side.values()])
    if min(abs(t) for t in g.fit["turned"]) > 45:
        g.notes.append("the toes did not point to the front in the model, so the program turned the pair. Look at the picture: does each shoe sit on the right foot? If not: {adjust} --swap --build")
    unpose(g, ("footL", "legL"), {}, A, left)
    unpose(g, ("footR", "legR"), {}, A, ~left)


def rings(X, F, h, at):
    """the plane h = at cuts the surface in closed lines: for each its length, the middles of its pieces and their lengths"""
    up = h[F] > at
    f = F[up.any(1) & ~up.all(1)]
    if not len(f):
        return []
    e = np.stack([f, np.roll(f, -1, 1)], 2)                                                                  # three edges per triangle, two of them go through the plane
    goes = (h[e[..., 0]] > at) != (h[e[..., 1]] > at)
    a, b = e[..., 0][goes], e[..., 1][goes]
    p = X[a] + (X[b] - X[a]) * ((at - h[a]) / (h[b] - h[a]))[:, None]
    long, mid = np.linalg.norm(p[::2] - p[1::2], axis=1), (p[::2] + p[1::2]) / 2
    edge = np.unique(np.minimum(a, b) * len(X) + np.maximum(a, b), return_inverse=True)[1].ravel()
    face = np.repeat(np.arange(len(f)), 2)
    lab = connected_components(sp.coo_matrix((np.ones(len(face)), (face, len(f) + edge)), shape=(len(f) + edge.max() + 1,) * 2), directed=False)[1][:len(f)]
    return [(long[lab == i].sum(), mid[lab == i], long[lab == i]) for i in np.unique(lab)]


def finger_end(X, F, u):
    """1 if the fingers are at the end u points to, -1 if they are at the other end, 0 if it cannot be seen. A cuff ends bluntly, fingers run out into tips, and a cut across the fingers gives several rings"""
    h = X @ u
    low, length = h[F].min(), np.ptp(h[F])
    p = Surface(X, F, 60000, seed=5).p
    k, flat = p @ u, p @ np.linalg.svd(np.eye(3) - np.outer(u, u))[0][:, :2]

    def thick(part):
        q = flat[np.abs(k - low - part * length) < 0.012 * length]
        if len(q) < 10:
            return 1e-3
        q = (q - q.mean(0)) @ np.linalg.svd(q - q.mean(0), full_matrices=False)[2].T
        return max(np.prod(np.ptp(np.percentile(q, [2, 98], axis=0), axis=0)) / length ** 2, 1e-3)
    count = lambda part: sum(r[0] > 0.1 * length for r in rings(X, F, h, low + part * length))
    parts = np.arange(0.04, 0.4, 0.03)
    blunt = np.log((thick(0.02) + thick(0.04)) / (thick(0.98) + thick(0.96)))
    sure = blunt + 0.2 * np.clip(max(map(count, 1 - parts)) - max(map(count, parts)), -3, 3)
    return 0 if abs(sure) < 0.35 else int(np.sign(sure))


def thumb(X, F, u):
    """u points to the fingertips. Direction from the palm to the thumb, and whether this is a left (+) or a right (-) hand: the thumb stands beside the palm and a little in front of it. (None, 0) if no thumb can be seen"""
    h = X @ u
    low, length, run, best = h[F].min(), np.ptp(h[F]), [], []
    for part in np.arange(0.2, 0.7, 0.02):                                                                    # the plane moves from the fingertips to the wrist
        r = sorted((r for r in rings(X, F, h, low + (1 - part) * length) if r[0] > 0.12 * length), key=lambda r: -r[0])
        if len(r) != 2 or not 1.5 < r[0][0] / r[1][0] < 8:
            run = []
            continue
        palm, tip = (np.average(p, axis=0, weights=w) for _, p, w in r)
        q = r[0][1] - palm
        q = q - np.outer(q @ u, u)
        wide, thin = np.linalg.svd(q * np.sqrt(r[0][2])[:, None], full_matrices=False)[2][:2]
        T = tip - palm - ((tip - palm) @ u) * u
        front = T @ thin / np.ptp(q @ thin)
        T = T / np.linalg.norm(T)
        if abs(T @ wide) < 0.5:
            run = []
            continue
        if run and run[-1][0] @ T < 0.85:
            run = []
        run.append((T, np.cross(u, T) @ thin * front))
        if len(run) > len(best):
            best = run[:]
    if not best:
        return None, 0.0
    T = sum(t for t, _ in best)
    return T / np.linalg.norm(T), float(np.mean([s for _, s in best]) * min(1, len(best) / 3))


def named(g, *words):
    """does the file name say one of these words?"""
    return any(w in g.name.lower().replace("_", "").replace("-", "").replace(" ", "") for w in words)


def tube(X, F):
    """the direction a tube runs in: the one its walls never face"""
    n = face_normals(X, F, unit=False)
    area = np.linalg.norm(n, axis=1)
    n = n / np.maximum(area, 1e-12)[:, None]
    u = np.linalg.eigh((n * area[:, None]).T @ n)[1][:, 0]
    return u if u[2] < 0 else -u


def see_through(X, F, u):
    """can one look through it from end to end? Yes with a bracer, no with a glove"""
    p = Surface(X, F, 4000, seed=5).p
    c = (np.percentile(p, 98, axis=0) + np.percentile(p, 2, axis=0)) / 2
    x, y = np.linalg.svd(np.eye(3) - np.outer(u, u))[0][:, :2].T
    r = 0.25 * min(np.ptp((p - c) @ x), np.ptp((p - c) @ y))
    a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    o = np.r_[[c], c + r * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y), c + r / 2 * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y)]
    R = Rays(X, F)
    return float((~np.isfinite(R.hit(o, np.tile(u, (len(o), 1)))[0]) & ~np.isfinite(R.hit(o, np.tile(-u, (len(o), 1)))[0])).mean())


def slit(X, F, u, low=0.08, high=0.8):
    """the side where a bracer is laced or buckled: seen from its middle line there is the least wall. Direction, and how clear it is (0 to 1)"""
    p = Surface(X, F, 6000, seed=5).p
    x, y = np.linalg.svd(np.eye(3) - np.outer(u, u))[0][:, :2].T
    h = p @ u
    start, long = np.percentile(h, 0.5), np.ptp(np.percentile(h, [0.5, 99.5]))
    a = np.radians(np.arange(0, 360, 10))
    d = np.cos(a)[:, None] * x + np.sin(a)[:, None] * y
    o = []
    for part in np.linspace(low, high, 25):                                                                   # the end near the elbow is often cut out, that says nothing
        q = p[np.abs(h - start - part * long) < 0.03 * long]
        if len(q) > 20:
            o.append(((np.percentile(q @ x, 97) + np.percentile(q @ x, 3)) / 2) * x + ((np.percentile(q @ y, 97) + np.percentile(q @ y, 3)) / 2) * y + (start + part * long) * u)
    if not o:
        return x, 0.0
    o = np.array(o)
    wall = np.isfinite(Rays(X, F).hit(np.repeat(o, len(d), 0), np.tile(d, (len(o), 1)))[0]).reshape(len(o), len(d)).mean(0)
    gap = ((1 - wall)[:, None] * d).sum(0)
    return gap / max(np.linalg.norm(gap), 1e-9), float(np.linalg.norm(gap) / max((1 - wall).sum(), 1.0) * (1 - wall).max())


def on_forearm(g, left):
    """bracers have no hand in them. The name says it, otherwise the shape: open at both ends and no thumb"""
    if named(g, "bracer", "vambrace", "armguard", "wristband"):
        return True
    if named(g, "glove", "gauntlet", "mitten"):
        return False
    for pick in (left, ~left):
        F = g.Fw[pick[g.Fw].all(1)]
        u = tube(g.X, F)
        if see_through(g.X, F, u) < 0.6 or thumb(g.X, F, u)[0] is not None:
            return False
    g.fit = getattr(g, "fit", {})
    g.fit.setdefault("asks", []).append(("This pair is open at both ends and has no thumbs, so it is worn on the forearms, like bracers. Is that right?", "give the file a name that says it, for example Hands_Gloves.glb"))
    return True


def place_bracers(g, left):
    """The narrow end goes to the wrist, laces and buckles to the inside of the arm. A bracer without a slit shows its front on the outside, where the back of the hand is"""
    man, X, jobs = mannequin(), g.X.copy(), {}
    for pick, side, k in ((left, "Left", 1), (~left, "Right", -1)):
        keep = pick[g.Fw].all(1)
        q = samples(g, 1800, keep)[0]
        u, p = tube(g.X, g.Fw[keep]), Surface(g.X, g.Fw[keep], 9000, seed=5).p
        x, y = np.linalg.svd(np.eye(3) - np.outer(u, u))[0][:, :2].T
        h = p @ u
        low, long = np.percentile(h, 0.5), np.ptp(np.percentile(h, [0.5, 99.5]))
        wide = [sum(np.ptp(np.percentile(p[(h > low + a * long) & (h < low + b * long)] @ d, [2, 98])) for d in (x, y)) for a, b in ((0.04, 0.24), (0.76, 0.96))]
        if wide[0] < 0.94 * wide[1]:                                                                          # u points down, but the wide end is there: this one stands on its head
            u = -u
        inner, clear = slit(g.X, g.Fw[keep], u)
        front = -inner if clear > 0.25 else np.array([0, -1.0, 0])
        front = front - (front @ u) * u
        front /= np.linalg.norm(front)
        elbow, wrist = man.J[side + "ForeArm"], man.J[side + "Hand"]
        arm = np.linalg.norm(wrist - elbow)
        ax = (wrist - elbow) / arm
        T = thumb_of_mannequin(side)
        back = k * np.cross(T - (T @ ax) * ax, ax)
        back /= np.linalg.norm(back)
        turn = np.stack([ax, back, np.cross(ax, back)], 1) @ np.stack([u, front, np.cross(u, front)])
        B = Body(("arm" + side[0], "hand" + side[0]))
        B.cut(((B.rest - elbow) @ ax > -0.04) & ((B.rest - wrist) @ ax < 0.06))
        c = np.median(p, 0)
        c = c + ((np.percentile(h, 99.5) - c @ u)) * u                                                        # the middle of the end that goes to the wrist
        ends = np.percentile((q - c) @ u, [1, 99])
        jobs[side] = dict(pick=pick, q=(q - c) @ turn.T, c=c, turn=turn, B=B, ax=ax, wrist=wrist, arm=arm, ends=ends, clear=clear)

    def free(x, d, size=None):
        s, more = x[0] if size is None else size[0], x[7] if size is None else size[1]
        S = np.exp(s) * (np.eye(3) + (np.exp(more) - 1) * np.outer(d["ax"], d["ax"]))                          # as long as the arm needs it
        return S @ np.eye(3), Rotation_xyz(x[4:7]), d["wrist"] + x[1:4]

    def cost(x, d, size=None):
        S, R, t = free(x, d, size)
        B, y = d["B"], (d["q"] @ S) @ R.T + t
        far, j = B.tree.query(y)
        far = far * np.where(np.einsum("ij,ij->i", y - B.p[j], B.n[j]) < 0, -1, 1)
        a = np.where(far < GAP, np.minimum(GAP - far, 0.05) * 3, np.minimum(far - GAP, 0.08)).mean()
        along = d["ends"] * np.exp((x[0] + x[7]) if size is None else size.sum()) + x[1:4] @ d["ax"]              # where the two ends are, seen from the wrist
        aside = np.linalg.norm(x[1:4] - (x[1:4] @ d["ax"]) * d["ax"])
        more = x[7] if size is None else size[1]
        return 100 * a + 40 * abs(along[1] + 0.012) + 120 * max(0.035 - (d["arm"] + along[0]), 0) + 250 * aside ** 2 + 0.002 * (x[4:7] ** 2).sum() + 6 * more ** 2

    step = np.array([0.08, 0.01, 0.01, 0.01, 5.0, 5.0, 5.0, 0.08])
    for d in jobs.values():
        girth = np.median(np.linalg.norm(d["q"] - (d["q"] @ d["ax"])[:, None] * d["ax"], axis=1))
        starts = [np.r_[np.log(r / girth), 0, 0, 0, 0, 0, 0, z] for r in (0.045, 0.052, 0.06, 0.07) for z in (0, -0.2, 0.15)]
        d["best"] = min((settle(cost, x, step, 420, (d,)) for x in sorted(starts, key=lambda x: cost(x, d))[:3]), key=lambda r: r.fun)
    size = np.mean([d["best"].x[[0, 7]] for d in jobs.values()], 0)                                            # both get the same size
    for d in jobs.values():
        r = settle(cost, d["best"].x, step * 0.5, 300, (d, size))
        S, R, t = free(r.x, d, size)
        X[d["pick"]] = (((g.X[d["pick"]] - d["c"]) @ d["turn"].T) @ S) @ R.T + t
        d["fun"] = float(r.fun)
    g.X, E = X, np.stack([np.c_[np.eye(3), np.zeros(3)]] * len(BONES))
    g.fit = getattr(g, "fit", {}) | dict(size=round(float(np.exp(size[0])), 3), longer=round(float(np.exp(size[1])), 2), misfit=round(float(np.mean([d["fun"] for d in jobs.values()])), 2), worn="forearm", slit=round(min(d["clear"] for d in jobs.values()), 2))
    unpose(g, ("handL", "armL"), {}, E, left)
    unpose(g, ("handR", "armR"), {}, E, ~left)


def place_hands(g):
    """The fingers of a raw pair of gloves point down or up. A pair that points up can show its palms or its backs: the thumbs tell which one belongs to the left hand"""
    left, raw, flip = halves(g), g.X, np.diag([1.0, -1.0, -1.0])
    if on_forearm(g, left):
        return place_bracers(g, left ^ bool(getattr(g, "swap", False)))
    ends, hand, T = 0, 0.0, []
    for pick, k in ((left, 1), (~left, -1)):
        F = g.Fw[pick[g.Fw].all(1)]
        p = Surface(raw, F, 9000, seed=5).p
        u = np.linalg.svd(p - p.mean(0), full_matrices=False)[2][0]
        u = u if u[2] < 0 else -u
        end = finger_end(raw, F, u)
        t, side = thumb(raw, F, u * (end or 1))
        ends, hand = ends + end, hand + k * side
        T.append(t)
    T = [a if a is not None else None if b is None else b * [-1, 1, 1] for a, b in (T, T[::-1])]              # a pair is alike
    tries = []                                                                                                # (gloves, which one is the left one, thumbs, handicap)
    if ends >= 0:
        tries.append((raw, left, None, 1.0))
    if ends <= 0:
        up = raw @ flip, [t if t is None else t @ flip for t in T]
        if hand > -0.25:
            tries.append((up[0], left, up[1], 0.95 if ends else 0.8))
        if hand < 0.25:
            tries.append((up[0], ~left, up[1][::-1], 1.0 if ends else 0.76))

    def put(X, who, T, much):
        g.X = X
        return put_gloves(g, who, T) | dict(raw=X, left=who, T=T, much=much)
    best = min((put(*t) for t in tries), key=lambda t: t["cost"] / t["much"])
    if getattr(g, "swap", False):
        T = best["T"]
        best = put(best["raw"], ~best["left"], T[::-1] if T else [None, None], 1.0)
    g.X, g.fit = best["X"], getattr(g, "fit", {}) | best["fit"]
    if best["raw"] is not raw:
        g.fit["fingers"] = "up"
        if abs(hand) < 0.5 and not getattr(g, "swap", False):
            g.fit.setdefault("asks", []).append(("The gloves point upwards in the model, so the program turned them over. Look at the picture: are the thumbs where they belong, and are the palms inside?", "onecoat adjust {project} {name} --swap --build"))
    E = np.stack([np.c_[np.eye(3), np.zeros(3)]] * len(BONES))
    unpose(g, ("handL", "armL"), {}, E, best["left"])
    unpose(g, ("handR", "armR"), {}, E, ~best["left"])


def put_gloves(g, left, thumbs=None):
    """lays both gloves on the hands. thumbs: where the thumb of the left and of the right glove is, for gloves that may be turned in any direction around the fingers"""
    man, X, fit, out = mannequin(), g.X.copy(), {}, {}
    for pick, side, k in ((left, "Left", 1), (~left, "Right", -1)):
        q, qn = samples(g, 1600, pick[g.Fw].all(1))
        B = Body(("hand" + side[0], "arm" + side[0]))
        elbow, wrist = man.J[side + "ForeArm"], man.J[side + "Hand"]
        ax = (wrist - elbow) / np.linalg.norm(wrist - elbow)
        B.cut((B.rest - elbow) @ ax > 0.02)
        hand = B.p[(B.p - wrist) @ ax > 0.0]
        c = q.mean(0)
        u = np.linalg.svd(q - c, full_matrices=False)[2][0]
        u = u if u[2] < 0 else -u                                                                             # here the fingers point down
        length = np.ptp((q - c) @ u)
        T = cKDTree(q)
        turns = [0.0]                                                                                         # around the fingers, before the fine adjustment
        if thumbs is not None:
            goal, now = thumb_of_mannequin(side), thumbs[0 if k == 1 else 1]
            if goal is None or now is None:
                turns = range(-180, 180, 30)
            else:
                now = rot_between(u, ax) @ now
                turns = [np.degrees(np.arctan2(ax @ np.cross(now, goal), now @ goal - (now @ ax) * (goal @ ax)))]

        def free(x, turn):
            R = Rotation_xyz(x[4:7]) @ axis_angle(ax, turn) @ rot_between(u, ax)
            return np.exp(x[0]), R, wrist + x[1:4]

        def cost(x, turn):
            s, R, t = free(x, turn)
            y = ((q - c) * s) @ R.T + t
            d, j = B.tree.query(y)
            d = d * np.where(np.einsum("ij,ij->i", y - B.p[j], B.n[j]) < 0, -1, 1)
            a = np.where(d < GAP, np.minimum(GAP - d, 0.04) * 3, np.minimum(d - GAP, 0.08)).mean()
            b = np.minimum(T.query((hand[::2] - t) @ R / s + c)[0] * s, 0.06).mean()
            return 100 * (a + 0.7 * b) + 0.0006 * (x[4:7] ** 2).sum()

        if k == 1 or thumbs is not None:
            starts = [(np.r_[np.log(l / length), ax * m, 0, 0, z], turn) for l in (0.22, 0.28, 0.34, 0.42) for m in (0.06, 0.0, -0.06) for z in ((-60, -25, 0, 25, 60) if len(turns) == 1 else (0,)) for turn in turns]
        else:                                                                                               # the right glove starts as the mirror image of the left one
            x = out["Left"]
            starts = [(np.r_[x[0], x[1:4] * [-1, 1, 1], x[4], -x[5], -x[6]], 0.0)]
        best = None
        for x, turn in sorted(starts, key=lambda s: cost(*s))[:4 if len(turns) == 1 else 6]:
            r = minimize(cost, x, args=(turn,), method="Nelder-Mead", options=dict(initial_simplex=np.vstack([x] + [x + np.eye(7)[i] * [.08, .015, .015, .015, 12, 12, 12][i] for i in range(7)]), maxfev=320, xatol=1e-3, fatol=2e-3))
            best = (r, turn) if best is None or r.fun < best[0].fun else best
        s, R, t = free(best[0].x, best[1])
        out[side] = best[0].x
        X[pick] = ((g.X[pick] - c) * s) @ R.T + t
        fit[side] = dict(size=round(float(s), 3), misfit=round(float(best[0].fun), 2))
    return dict(X=X, fit=fit, cost=fit["Left"]["misfit"] + fit["Right"]["misfit"])


def thumb_of_mannequin(side):
    """direction from the palm to the thumb of the mannequin"""
    if side not in _thumbs:
        man = mannequin()
        ax = man.J[side + "Hand"] - man.J[side + "ForeArm"]
        ax = ax / np.linalg.norm(ax)
        F = man.F[np.isin(man.part[man.F].max(1), [PARTS.index("hand" + side[0]), PARTS.index("arm" + side[0])])]
        _thumbs[side] = thumb(man.V, F[(man.V[F].mean(1) - man.J[side + "Hand"]) @ ax > -0.05], ax)[0]
    return _thumbs[side]


_thumbs = {}


def Rotation_xyz(a):
    return axis_angle((0, 0, 1), a[2]) @ axis_angle((0, 1, 0), a[1]) @ axis_angle((1, 0, 0), a[0])


# ------------------------------------------------------------------ wishes of the user (onecoat.json)

def adjust(g, wish):
    """size (1.05 = 5 % larger, or [width, depth, height]), up, forward, left (millimetres), on top of the automatic placement"""
    size = np.broadcast_to(np.asarray(wish.get("size", 1.0), float), 3)
    move = np.array([wish.get("left", 0), -wish.get("forward", 0), wish.get("up", 0)], float) / 1000
    if (size == 1).all() and not move.any():
        return g
    man, E = mannequin(), np.stack([np.c_[np.eye(3), np.zeros(3)]] * len(BONES))
    if g.slot in BETA:
        c = (g.X.max(0) + g.X.min(0)) / 2
        g.X = c + (g.X - c) * size + move
    elif g.slot in ("Feet", "Hands"):
        for s, k in (("Left", 1), ("Right", -1)):
            pick = g.X[:, 0] * k > 0
            c = man.J[s + ("Foot" if g.slot == "Feet" else "Hand")] * ([1, 1, 0] if g.slot == "Feet" else [1, 1, 1])
            g.X[pick] = c + (g.X[pick] - c) * size + move * [k, 1, 1]
            unpose(g, (("foot" if g.slot == "Feet" else "hand") + s[0], ("leg" if g.slot == "Feet" else "arm") + s[0]), {}, E, pick)
    else:
        c = np.array([0, 0, 1.44]) if g.slot == "Upper" else np.array([0, 0, 1.05])                           # the neck and the waist stay where they are
        g.X = c + (g.X - c) * size + move
        unpose(g, ("torso", "armL", "armR", "legL", "legR") if g.slot == "Upper" else ("torso", "legL", "legR"), {}, E)
    return g
