"""Heroes: reads a rigged Meshy hero and pulls the net of the neutral mannequin over it.

After that, point 4711 of the net is the same spot of the body on every hero. This map is what carries clothes from one body to the next."""
from importlib import resources
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra

from . import glb, simplify
from .geo import *

HEAVY, LIGHT = 45000, 35000                                             # heroes with more triangles than HEAVY are simplified to LIGHT
BONES = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"] + [s + b for s in ("Left", "Right") for b in ("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase")]
CHILD = {"Hips": "Spine", "Spine": "Spine1", "Spine1": "Spine2", "Spine2": "Neck", "Neck": "Head", "Head": None}
for _s in ("Left", "Right"):
    CHILD |= {_s + a: (_s + b if b else None) for a, b in zip(("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase"), ("Arm", "ForeArm", "Hand", None, "Leg", "Foot", "ToeBase", None))}
UP = {c: p for p, c in CHILD.items() if c} | {"LeftShoulder": "Spine2", "RightShoulder": "Spine2", "LeftUpLeg": "Hips", "RightUpLeg": "Hips"}


class Mannequin:
    """the neutral body every garment is placed on: net V, F, bone weights W (columns = BONES), joints J {name: point}"""

    def __init__(self):
        with resources.files("onecoat").joinpath("data/mannequin.npz").open("rb") as f:
            z = np.load(f)
            names = [str(b) for b in z["bones"]]
            self.V, self.F, self.tips = z["V"].astype(float), z["F"].astype(np.int64), z["tips"]
            self.W = z["W"].astype(float)[:, [names.index(b) for b in BONES]]
            self.W /= self.W.sum(1, keepdims=True)
            self.J = {b: z["J"][names.index(b)].astype(float) for b in BONES}
        self.N = vertex_normals(self.V, self.F)
        w = lambda *k: self.W[:, [i for i, b in enumerate(BONES) if any(x in b for x in k)]].sum(1)
        self.part = np.stack([w("Hips", "Spine", "Neck", "Shoulder"), w("Head"), self.W[:, BONES.index("LeftArm")] + self.W[:, BONES.index("LeftForeArm")], self.W[:, BONES.index("RightArm")] + self.W[:, BONES.index("RightForeArm")],
                              self.W[:, BONES.index("LeftHand")], self.W[:, BONES.index("RightHand")], self.W[:, BONES.index("LeftUpLeg")] + self.W[:, BONES.index("LeftLeg")], self.W[:, BONES.index("RightUpLeg")] + self.W[:, BONES.index("RightLeg")],
                              self.W[:, BONES.index("LeftFoot")] + self.W[:, BONES.index("LeftToeBase")], self.W[:, BONES.index("RightFoot")] + self.W[:, BONES.index("RightToeBase")]], 1).argmax(1)


PARTS = ["torso", "head", "armL", "armR", "handL", "handR", "legL", "legR", "footL", "footR"]
_mannequin = None


def mannequin():
    global _mannequin
    _mannequin = _mannequin or Mannequin()
    return _mannequin


def find_bones(s):
    """which bone of the skeleton is the hip, the left elbow ..."""
    low = [n.lower().split(":")[-1].replace("_", "").replace(" ", "").replace(".", "") for n in s.names]
    out = {}

    def side(n):
        for word, name in (("left", "Left"), ("right", "Right")):
            if word in n:
                return name, n.replace(word, "")
        if n[:1] in "lr" and n[1:] in ("shoulder", "clavicle", "arm", "upperarm", "forearm", "lowerarm", "hand", "upleg", "thigh", "leg", "calf", "shin", "foot", "toe", "toebase", "ball"):
            return {"l": "Left", "r": "Right"}[n[0]], n[1:]
        if n[-1:] in "lr" and n[:-1] in ("shoulder", "clavicle", "arm", "upperarm", "forearm", "lowerarm", "hand", "upleg", "thigh", "leg", "calf", "shin", "foot", "toe", "toebase", "ball"):
            return {"l": "Left", "r": "Right"}[n[-1]], n[:-1]
        return None, n

    words = {"shoulder": "Shoulder", "clavicle": "Shoulder", "arm": "Arm", "upperarm": "Arm", "forearm": "ForeArm", "lowerarm": "ForeArm", "hand": "Hand", "upleg": "UpLeg", "thigh": "UpLeg", "upperleg": "UpLeg", "leg": "Leg", "calf": "Leg", "shin": "Leg",
             "lowerleg": "Leg", "foot": "Foot", "toe": "ToeBase", "toebase": "ToeBase", "ball": "ToeBase"}
    for i, n in enumerate(low):
        sd, r = side(n)
        if sd and r in words:
            out.setdefault(sd + words[r], i)
        elif n in ("hips", "pelvis", "hip"):
            out.setdefault("Hips", i)
        elif n in ("neck", "neck01", "neck1"):
            out.setdefault("Neck", i)
        elif n == "head":
            out.setdefault("Head", i)
    missing = [b for b in BONES if b not in out and not b.startswith("Spine") and "ToeBase" not in b and "Shoulder" not in b]
    if missing:
        raise glb.ModelError("The skeleton has no " + ", ".join(missing) + ". Rig the hero with Meshy (skeleton template: mixamo) and use that file.")
    chain, k = [], s.parent[out["Neck"]]
    while k >= 0 and k != out["Hips"]:
        chain.insert(0, k)
        k = s.parent[k]
    return out, chain


class Hero:
    """V, F, UV ... of the hero, S = skeleton as Meshy made it, J = joints by our names, W = weights by our names, clips, and T = the net of the mannequin pulled over this hero"""


def load(folder_or_file, height=None):
    p = Path(folder_or_file)
    files = [p] if p.is_file() else sorted(p.rglob("*.glb"))
    if not files:
        raise glb.ModelError(f"No .glb file in {p}. Put the rigged hero from Meshy there.")
    models = []
    for f in files:
        try:
            m = glb.read(f)
        except glb.ModelError:
            continue
        if m.skin is not None:
            models.append(m)
    if not models:
        raise glb.ModelError(f"{p.name}: no file with a skeleton. Rig the hero in Meshy first (meshy rigging create) and put rigged_character.glb there.")
    best = max(models, key=lambda m: (m.materials != [] and m.materials[0]["base"] is not None, "rig" in m.name.lower(), len(m.F)))
    h = Hero()
    h.notes = []
    if len(best.F) > HEAVY:
        n = simplify.simplify(best, LIGHT)
        h.notes.append(f"the model had {n:,} triangles, it was made lighter: {len(best.F):,}")
    h.name, h.m, h.S = (p.stem if p.is_file() else p.name), best, glb.skeleton(best)
    h.V, h.F, h.UV, h.mat, h.materials = best.V, best.F, best.UV, best.mat, best.materials
    tall = np.ptp(h.V[:, 2])
    k = (height or (1.75 if not 0.4 < tall < 4 else tall)) / tall                                       # odd units (centimetres, unit cube) become metres
    if abs(k - 1) > 1e-3:
        h.V = h.V * k
        h.S.G[:, :3, 3] *= k
    h.scale, h.height = k, np.ptp(h.V[:, 2])
    h.V = h.V.copy()
    h.found, h.chain = find_bones(h.S)
    P = h.S.G[:, :3, 3] @ glb.TO_OURS.T
    h.J = {b: P[i] for b, i in h.found.items()}
    man = mannequin()
    line = np.array([h.J["Hips"]] + [P[i] for i in h.chain] + [h.J["Neck"]])
    if len(h.chain) == 3:
        h.J |= {b: P[i] for b, i in zip(("Spine", "Spine1", "Spine2"), h.chain)}
    else:                                                                                               # another number of spine bones: same heights as on the mannequin
        a = np.array([man.J[b] for b in ("Hips", "Spine", "Spine1", "Spine2", "Neck")])
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        h.J |= {b: np.array([np.interp(t[i + 1] / t[-1] * u[-1], u, line[:, x]) for x in range(3)]) for i, b in enumerate(("Spine", "Spine1", "Spine2"))}
    for s in ("Left", "Right"):
        h.J.setdefault(s + "Shoulder", h.J["Spine2"] * 0.4 + h.J[s + "Arm"] * 0.6)
        if s + "ToeBase" not in h.J:
            f = h.J[s + "Foot"]
            h.J[s + "ToeBase"] = np.array([f[0], f[1] - 0.075 * h.height, h.V[:, 2].min() + 0.02 * h.height])
    # weights by our names: every other bone (fingers, head end ...) counts for the closest bone above it
    own = {i: b for b, i in h.found.items()} | ({i: b for b, i in zip(("Spine", "Spine1", "Spine2"), h.chain)} if len(h.chain) == 3 else {})
    if len(h.chain) != 3:
        for i in h.chain:
            own[i] = min(("Spine", "Spine1", "Spine2"), key=lambda b: np.linalg.norm(h.J[b] - P[i]))
    col = []
    for i in range(len(h.S.names)):
        k = i
        while k >= 0 and k not in own:
            k = h.S.parent[k]
        col.append(BONES.index(own[k]) if k >= 0 else 0)
    h.column = np.array(col)
    JW = best.JW / np.maximum(best.JW.sum(1, keepdims=True), 1e-9)
    h.JI, h.JW = best.JI, JW
    top = np.argsort(-JW, 1)[:, :4]                                                                        # the four strongest bones, as many as every engine reads
    h.JI4, h.JW4 = np.take_along_axis(best.JI, top, 1), np.take_along_axis(JW, top, 1)
    h.JW4 = h.JW4 / np.maximum(h.JW4.sum(1, keepdims=True), 1e-9)
    h.W = np.zeros((len(h.V), len(BONES)))
    np.add.at(h.W, (np.arange(len(h.V))[:, None], h.column[h.JI]), JW)
    h.clips = {}
    for f in files:
        for n, G in glb.clips(f, h.S.names).items():
            if h.scale != 1:
                G[..., :3, 3] *= h.scale
            if len(G) < 8 or n in h.clips:
                continue
            h.clips[n] = in_place(G, h.found["Hips"])
    first, inv = weld(h.V)
    h.first, h.inv, h.Fw = first, inv, inv[h.F]
    ok = (h.Fw[:, 0] != h.Fw[:, 1]) & (h.Fw[:, 1] != h.Fw[:, 2]) & (h.Fw[:, 0] != h.Fw[:, 2])
    h.Vw, h.Ww = h.V[first], h.W[first]
    h.Fgood = h.Fw[ok]
    return h


def in_place(G, hips):
    """walking on the spot: the game moves the hero, so a steady drift is taken out"""
    p = G[:, hips, :3, 3]
    drift = p[-1] - p[0]
    drift[1] = 0
    if np.linalg.norm(drift) > 0.35:
        G = G.copy()
        G[..., :3, 3] -= (np.linspace(0, 1, len(G))[:, None] * drift)[:, None, :]
    return G


def move_matrices(J0, J1, size=None):
    """for every bone the movement that takes the body with joints J0 to the joints J1 (turn, stretch, size)"""
    ratio = [np.linalg.norm(J1[b] - J1[a]) / np.linalg.norm(J0[b] - J0[a]) for a, b in CHILD.items() if b and "Spine" not in a and "Shoulder" not in a and "Hips" not in a]
    s = np.median(ratio) if size is None else size
    A = {}
    for b in BONES:                                                                                      # parents come before children in this list
        c = CHILD[b]
        if c:
            a0, b0 = J0[c] - J0[b], J1[c] - J1[b]
            u = a0 / np.linalg.norm(a0)
            M = rot_between(a0, b0) @ (s * np.eye(3) + (np.linalg.norm(b0) / np.linalg.norm(a0) - s) * np.outer(u, u))
        elif b == "Head":
            M = s * np.eye(3)
        else:
            P = A[UP[b]][:, :3]                                                                          # hands and toes turn with the bone before them, but keep their shape
            U, _, Vt = np.linalg.svd(P)
            M = s * U @ Vt
        A[b] = np.c_[M, J1[b] - M @ J0[b]]
    return np.stack([A[b] for b in BONES])


def skin(V, W, A):
    return np.einsum("vb,bij,vj->vi", W, A, np.c_[V, np.ones(len(V))], optimize=True)


def wrap(h, log=print):
    """pulls the net over the hero: first the bones, then closer and closer to the skin while the net stays as smooth as possible"""
    man = mannequin()
    F, W, n = man.F, man.W, len(man.V)
    h.A = A = move_matrices(man.J, h.J)
    h.size = float(np.cbrt(np.abs(np.linalg.det(A[BONES.index("Head"), :, :3]))))
    for s in ("Left", "Right"):                                                                           # hands: same direction and length as the hero's hands
        i = BONES.index(s + "Hand")
        a, b = man.V[W[:, i] > 0.6], h.Vw[h.Ww[:, i] > 0.6]
        if len(b) < 12:
            continue
        da, db = a.mean(0) - man.J[s + "Hand"], b.mean(0) - h.J[s + "Hand"]
        M = rot_between(A[i, :, :3] @ da, db) @ A[i, :, :3] * np.clip(np.linalg.norm(db) / np.linalg.norm(A[i, :, :3] @ da), 0.6, 1.8)
        A[i] = np.c_[M, h.J[s + "Hand"] - M @ man.J[s + "Hand"]]
    X = skin(man.V, W, A)
    h.base = X.copy()                                                                                      # mannequin in the pose and with the limb lengths of the hero
    tips = find_fingertips(h)
    target, source = [], []
    if tips is not None:
        for k, s in enumerate(("Left", "Right")):
            q = W[:, BONES.index(s + "Hand")] > 0.3
            P = np.r_[X[man.tips[5 * k:5 * k + 5]], X[~q & (np.linalg.norm(X - h.J[s + "Hand"], axis=1) < 0.12 * h.size)][::9]]
            Q = P.copy()
            Q[:5] = h.Vw[tips[5 * k:5 * k + 5]]
            if np.linalg.norm(Q[:5] - P[:5], axis=1).max() > 0.09 * h.size:
                tips = None
                break
            X[q] = rbf_warp(P, Q, X[q], 0.002)
            source, target = np.r_[source, man.tips[5 * k:5 * k + 5]].astype(int), np.concatenate([target, Q[:5]]) if len(target) else Q[:5]
    S = Surface(h.Vw, h.Fgood, 150000)
    head = np.clip(W[:, BONES.index("Head")] * 1.2 - 0.1, 0, 1)
    hand = W[:, [BONES.index("LeftHand"), BONES.index("RightHand")]].sum(1) > 0.5
    stiff = sp.diags(1 + 25 * head + (0 if tips is not None else 12) * hand)

    def bending(X):
        L = laplacian(X, F, 0.5)
        return (L.T @ stiff @ L).tocsc()

    K, k = bending(X), h.size
    rng = np.random.default_rng(1)
    for it, (soft, reach, cos) in enumerate([(20, .12, 0), (8, .08, .1), (4, .06, .2), (2, .05, .3), (1, .04, .4), (.6, .03, .4), (.4, .025, .5), (.25, .015, .5)]):
        for _ in range(3):
            N = vertex_normals(X, F)
            d, j = S.closest(X, N, k=24, cos=cos)
            i = np.where(d < reach * k)[0]
            q, m = S.p[j[i]], S.n[j[i]]
            w = 1 - 0.6 * head[i]
            terms = [(i, w, m * np.einsum("ij,ij->i", q - X[i], m)[:, None]), (i, w * 0.08, q - X[i])]
            pick = rng.choice(len(S.p), 6000, replace=False)                                                # and the other way round: every spot of the hero pulls the net
            dd, jj = cKDTree(X).query(S.p[pick], k=6)
            good = np.einsum("ijk,ik->ij", N[jj], S.n[pick]) > cos
            v = np.where(good.any(1), jj[np.arange(len(jj)), good.argmax(1)], -1)
            g = (v >= 0) & (dd[:, 0] < reach * k)
            terms.append((v[g], np.full(g.sum(), 0.35), S.n[pick][g] * np.einsum("ij,ij->i", S.p[pick][g] - X[v[g]], S.n[pick][g])[:, None]))
            if len(source):
                terms.append((source, np.full(len(source), 4.0 if it < 6 else 0.5), target - X[source]))
            X = X + solve(K * soft, n, terms)
        if it in (2, 4):
            K = bending(X)
    h.T = X
    N = vertex_normals(X, F)
    d, j = S.closest(X, N, k=24, cos=0.3)
    body = head < 0.3
    miss = np.abs(np.einsum("ij,ij->i", X - S.p[j], S.n[j]))[body & np.isfinite(d)]
    e0, e1 = [np.linalg.norm(Y[F] - Y[np.roll(F, 1, 1)], axis=2) for Y in (h.base, X)]
    r = (e1 / np.maximum(e0, 1e-9))[body[F].all(1)]
    flipped = float((np.einsum("ij,ij->i", face_normals(h.base, F), face_normals(X, F)) < 0)[body[F].all(1)].mean())
    h.quality = dict(distance_mm=round(float(np.percentile(miss, 95) * 1000), 2), lost=round(float((~np.isfinite(d))[body].mean()), 4), flipped=round(flipped, 4), stretch=[round(float(x), 2) for x in np.percentile(r, [1, 99])], fingers=tips is not None)
    # weights of the hero, read at the points of the net
    _, j = S.closest(X, N, k=16, cos=0.2)
    h.TW = np.einsum("ij,ijb->ib", S.bar[j], full_weights(h)[h.first][h.Fgood[S.tri[j]]])
    return h


def full_weights(h):
    """weights of the hero as a table, one column for every bone of its own skeleton"""
    W = np.zeros((len(h.V), len(h.S.names)))
    np.add.at(W, (np.arange(len(h.V))[:, None], h.JI), h.JW)
    return W


def find_fingertips(h):
    """the five tips of each hand, thumb first, or None when the fingers are not separate (mittens, fists)"""
    V, F, W = h.Vw, h.Fgood, h.Ww
    e = edges(F)
    length = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    G = sp.coo_matrix((np.r_[length, length], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(V),) * 2).tocsr()
    out, k = [], h.size
    for s in ("Left", "Right"):
        wrist, elbow = h.J[s + "Hand"], h.J[s + "ForeArm"]
        ax = (wrist - elbow) / np.linalg.norm(wrist - elbow)
        w = W[:, BONES.index(s + "Hand")] + W[:, BONES.index(s + "ForeArm")]
        reg = np.where(((V - wrist) @ ax > -0.02 * k) & (np.linalg.norm(V - (wrist + ax * 0.085 * k), axis=1) < 0.135 * k) & (w > 0.5))[0]
        src = reg[(V[reg] - wrist) @ ax < 0.02 * k]
        if len(reg) < 60 or not len(src):
            return None
        on = np.zeros(len(V))
        on[reg] = 1
        Gs = (sp.diags(on) @ G @ sp.diags(on)).tocsr()
        Gs.eliminate_zeros()
        d = dijkstra(Gs, indices=src, min_only=True)
        reg = reg[np.isfinite(d[reg])]
        lab, birth, parent, tips = {}, {}, {}, []

        def find(x):
            while parent[x] != x:
                x = parent[x]
            return x

        for v in reg[np.argsort(-d[reg])]:                                                                  # flood the hand from the tips: every hill that later meets another one is a finger
            c = sorted({find(lab[m]) for m in Gs.indices[Gs.indptr[v]:Gs.indptr[v + 1]] if m in lab}, key=lambda c: -birth[c])
            if not c:
                parent[v], birth[v], lab[v] = v, d[v], v
                continue
            lab[v] = c[0]
            for o in c[1:]:
                tips.append((birth[o] - d[v], o))
                parent[o] = c[0]
        if not lab:
            return None
        tips.append((birth[find(next(iter(lab.values())))], find(next(iter(lab.values())))))
        tips = sorted([t for t in tips if (V[t[1]] - wrist) @ ax > 0.05 * k], reverse=True)
        if len(tips) < 5 or tips[4][0] < 0.012 * k:
            return None
        T = [t[1] for t in tips[:5]]
        P = V[T]
        th = int(np.argmin((P - wrist) @ ax))
        rest = [i for i in range(5) if i != th]
        across = P[th] - P[rest].mean(0)
        Q = P[rest] - P[rest].mean(0)
        Q -= np.outer(Q @ ax, ax)
        u = np.linalg.svd(Q)[2][0]
        u = u if u @ across > 0 else -u
        out += [T[th]] + [T[i] for i in sorted(rest, key=lambda i: -(P[i] @ u))]
    return np.array(out)
