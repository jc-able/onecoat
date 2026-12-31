"""Clothes: reads a raw Meshy garment and puts it on the mannequin without help.

A raw garment has no real size, its arms or legs point somewhere, and its openings are closed with lids. The mannequin is moved, sized and posed
inside the garment until it fills it best. Then both go back to the rest pose together, and everything the body passes through is cut open."""
from pathlib import Path

import re

import numpy as np
from scipy.optimize import minimize

from . import glb, simplify
from .geo import *
from .hero import BONES, PARTS, mannequin, skin

SLOTS = ("Upper", "Lower", "Feet", "Hands")                             # finished
BETA = ("Head", "Back", "Waist")                                        # may work, no promises
HEAVY, LIGHT = 16000, 12000                                             # models with more triangles than HEAVY are simplified to LIGHT
GAP = 0.008                                                             # metres of air between skin and cloth the placement aims for
WORDS = dict(Upper=("upper", "top", "shirt", "tshirt", "coat", "jacket", "vest", "hoodie", "sweater", "armor", "chest", "torso", "robe", "tunic", "dress"), Lower=("lower", "bottom", "pants", "trousers", "jeans", "shorts", "skirt", "leggings", "legs"),
             Feet=("feet", "foot", "boots", "boot", "shoes", "shoe", "sneakers", "sandals", "flippers"), Hands=("hands", "hand", "gloves", "glove", "gauntlets", "gauntlet", "mittens", "bracers"),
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


def load(path, slot=None, turn=0):
    m = glb.read(path)
    if m.skin is not None:
        raise glb.ModelError("this model has a skeleton, so it looks like a hero. Heroes belong into the folder heroes, and clothes are not rigged in Meshy")
    notes = []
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
    g.notes = notes
    return g


# ------------------------------------------------------------------ the mannequin takes the pose of the garment

def pose_matrices(arm=0.0, elbow=0.0, leg=0.0, forward=0.0, follow=None):
    """degrees: arm = lifted sideways, elbow = forearm lifted further, leg = legs apart, forward = arms to the front.
    follow = for the left and the right arm: how upper arm and forearm turn on top of that, to lie in the middle of a sleeve (axis times degrees, three numbers each)"""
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
        A[s + "UpLeg"] = A[s + "Leg"] = A[s + "Foot"] = A[s + "ToeBase"] = turn(axis_angle((0, 1, 0), k * leg), man.J[s + "UpLeg"])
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


def ready(path, name, slot=None, turn=None):
    """reads a garment and puts it on the mannequin. turn=None: a model that looks to the side is turned to the front"""
    def one(turn):
        g = load(path, slot, turn)
        g.name = name
        return place(g)
    g = load(path, slot, turn or 0)
    g.name = name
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


def place_beta(g):
    """BETA: hats and hair, backpacks, belts and pouches become stiff parts on one bone. Often they need size, up and forward by hand"""
    man, q = mannequin(), g.X
    if g.slot == "Head":
        head = man.V[man.part == PARTS.index("head")]
        c, low, top = head.mean(0), head[:, 2].min(), head[:, 2].max()
        r = np.ptp(head[:, 0]) / 2
        inner = hollow(g, q)
        s = r * 1.12 / inner if inner and inner > 0.12 else 2.5 * r / np.ptp(q[:, 0])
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
            move = np.array([c[0], c[1], low + 0.62 * (top - low) - q[:, 2].min() * s])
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
    g.X = q * s + move
    g.W = np.zeros((len(g.X), len(BONES)))
    g.W[:, BONES.index(bone)] = 1
    g.anchor = skin_samples()[0].tree.query(g.X)[1]
    g.fit = dict(size=round(float(s), 3), move=np.round(move, 3).tolist(), bone=bone)
    g.notes.append("BETA: this kind of item is attached to one bone and is not fitted. Move it with size, up, forward and left.")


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
    pose |= turn
    g.fit = dict(size=np.round(s, 3).tolist(), move=np.round(t, 3).tolist(), misfit=round(float(r.fun), 2), **{k: np.round(v, 1).tolist() for k, v in pose.items()})
    unpose(g, ("torso", "armL", "armR", "legL", "legR"), pose, loose=loose)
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
    """a skirt: below the crotch the cloth runs once around both legs. Trousers have a gap there, open to the front and to the back"""
    z = max(z, X[:, 2].min() + 0.04)
    w = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    t = Rays(X, F).hit(np.repeat([[0.0, 0.0, z]], 32, 0), np.stack([np.cos(w), np.sin(w), 0 * w], 1), 0.6)[0]
    return bool(np.isfinite(t).mean() > 0.85 and np.median(t[np.isfinite(t)]) > 0.1)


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
    if waist(edge, s, t) < 0.9 or skirt and pose["leg"] > 5:                                                  # a wide skirt fits better the smaller it is and the wider the legs stand, until nobody gets into it
        most = 4 if skirt else 40
        free = lambda x: (np.exp(x[0]) * np.exp([x[4], x[5], 0.0]), np.array([0, x[1], x[2]]), dict(leg=np.clip(x[3], -8, most)))
        starts = [x for x in starts if x[3] <= most]
        r = search(q, qn, body, starts, free, lambda x, s, t: prior(x, s, t) + 40 * max(0, 1.0 - waist(edge, s, t)) + 8 * max(0, waist(edge, s, t) - 1.2))
    s, t, pose = free(r.x)
    g.fit = dict(size=np.round(s, 3).tolist(), move=np.round(t, 3).tolist(), misfit=round(float(r.fun), 2), waist=round(waist(edge, s, t), 2), **{k: round(float(v), 1) for k, v in pose.items()})
    g.X = g.X * s + t
    unpose(g, ("torso", "legL", "legR"), pose)
    return g


def unpose(g, parts, pose, matrices=None, pick=None, loose=None):
    """garment and mannequin go back to the rest pose together. Every point also remembers its anchor, the spot of the skin it belongs to.
    loose = points that cannot belong to a forearm, because there is no sleeve"""
    pick = np.ones(len(g.X), bool) if pick is None else pick
    B = Body(parts, matrices, **pose)
    N = vertex_normals(g.X, g.Fw)
    d, i = B.tree.query(g.X[pick], k=24)
    if loose is not None and loose[pick].any():
        rest = np.where(~forearms(B))[0]
        d[loose[pick]], k = cKDTree(B.p[rest]).query(g.X[pick][loose[pick]], k=24)
        i[loose[pick]] = rest[k]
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


def drop_faces(g, keep):
    g.F, g.Fw, g.mat = g.F[keep], g.Fw[keep], g.mat[keep]


def settle(cost, x, step, times, args=()):
    """the best place near x"""
    return minimize(cost, x, args=args, method="Nelder-Mead", options=dict(initial_simplex=np.vstack([x] + [x + np.eye(len(x))[i] * step[i] for i in range(len(x))]), maxfev=times, xatol=1e-3, fatol=2e-3))


def place_feet(g):
    man = mannequin()
    left = halves(g)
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
    unpose(g, ("footL", "legL"), {}, A, left)
    unpose(g, ("footR", "legR"), {}, A, ~left)


def place_hands(g):
    man = mannequin()
    left = halves(g)
    out = {}
    X = g.X.copy()
    for pick, side, k in ((left, "Left", 1), (~left, "Right", -1)):
        q, qn = samples(g, 1600, pick[g.Fw].all(1))
        B = Body(("hand" + side[0], "arm" + side[0]))
        elbow, wrist = man.J[side + "ForeArm"], man.J[side + "Hand"]
        ax = (wrist - elbow) / np.linalg.norm(wrist - elbow)
        B.cut((B.rest - elbow) @ ax > 0.02)
        hand = B.p[(B.p - wrist) @ ax > 0.0]
        c = q.mean(0)
        u = np.linalg.svd(q - c, full_matrices=False)[2][0]
        u = u if u[2] < 0 else -u                                                                             # fingers of a raw glove point down
        length = np.ptp((q - c) @ u)
        T = cKDTree(q)
        end = (hand - wrist) @ ax

        def free(x):
            R = Rotation_xyz(x[4:7]) @ rot_between(u, ax)
            return np.exp(x[0]), R, wrist + x[1:4]

        def cost(x):
            s, R, t = free(x)
            y = ((q - c) * s) @ R.T + t
            d, j = B.tree.query(y)
            d = d * np.where(np.einsum("ij,ij->i", y - B.p[j], B.n[j]) < 0, -1, 1)
            a = np.where(d < GAP, np.minimum(GAP - d, 0.04) * 3, np.minimum(d - GAP, 0.08)).mean()
            b = np.minimum(T.query((hand[::2] - t) @ R / s + c)[0] * s, 0.06).mean()
            return 100 * (a + 0.7 * b) + 0.0006 * (x[4:7] ** 2).sum()

        if k == 1:
            starts = [np.r_[np.log(l / length), ax * m, 0, 0, z] for l in (0.22, 0.28, 0.34, 0.42) for m in (0.06, 0.0, -0.06) for z in (-60, -25, 0, 25, 60)]
        else:                                                                                               # the right glove starts as the mirror image of the left one
            x = out["Left"]
            starts = [np.r_[x[0], x[1:4] * [-1, 1, 1], x[4], -x[5], -x[6]]]
        best = None
        for x in sorted(starts, key=cost)[:4]:
            r = minimize(cost, x, method="Nelder-Mead", options=dict(initial_simplex=np.vstack([x] + [x + np.eye(7)[i] * [.08, .015, .015, .015, 12, 12, 12][i] for i in range(7)]), maxfev=320, xatol=1e-3, fatol=2e-3))
            best = r if best is None or r.fun < best.fun else best
        s, R, t = free(best.x)
        out[side] = best.x
        X[pick] = ((g.X[pick] - c) * s) @ R.T + t
        g.fit = getattr(g, "fit", {}) | {side: dict(size=round(float(s), 3), misfit=round(float(best.fun), 2))}
    g.X = X
    unpose(g, ("handL", "armL"), {}, np.stack([np.c_[np.eye(3), np.zeros(3)]] * len(BONES)), left)
    unpose(g, ("handR", "armR"), {}, np.stack([np.c_[np.eye(3), np.zeros(3)]] * len(BONES)), ~left)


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
