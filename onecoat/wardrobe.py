"""The whole way: folder with heroes and clothes in, Godot wardrobe out."""
import hashlib
import json
import multiprocessing
import os
import pickle
import re
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from . import __version__, check, draw, fit, garment, glb, hero, motion
from .geo import *

HERE = Path(__file__).parent


# ------------------------------------------------------------------ project folder

def find(project):
    p = Path(project)
    heroes = {f.stem if f.is_file() else f.name: f for f in sorted((p / "heroes").glob("*")) if (f.is_dir() and any(f.rglob("*.glb"))) or f.suffix.lower() == ".glb"}
    clothes = {f.stem: f for f in sorted((p / "clothes").rglob("*.glb"))}
    return heroes, clothes


def unusable(project):
    """files that lie in the folders but cannot be read, with the reason"""
    p, out = Path(project), {}
    good = {f.stem for f in p.glob("*/**/*.glb")} | {f.name for f in (p / "heroes").glob("*") if f.is_dir() and any(f.rglob("*.glb"))}
    for f in [*(p / "heroes").glob("*"), *(p / "clothes").rglob("*")]:
        if f.is_file() and f.stem not in good and f.suffix.lower() in (".fbx", ".obj", ".gltf", ".usdz", ".stl", ".blend", ".3mf", ".dae", ".ply"):
            out[f.name] = "only GLB files can be used. In Meshy choose the format GLB when downloading"
        elif f.is_file() and f.suffix.lower() in (".zip", ".rar", ".7z"):
            out[f.name] = "this is an archive. Unpack it first"
        elif f.is_dir() and f.parent.name == "heroes" and f.name not in good and any(f.iterdir()):
            out[f.name] = "there is no GLB file in this folder. In Meshy choose the format GLB when downloading"
    return out


def reason(e, project, what="the file seems to be damaged or unusual, download it again"):
    """one plain sentence for everything that can go wrong with one model. The details for a programmer go to errors.txt"""
    if isinstance(e, glb.ModelError):
        return str(e)
    f = Path(project) / ".onecoat" / "errors.txt"
    f.parent.mkdir(exist_ok=True)
    with f.open("a", encoding="utf-8") as o:
        o.write(time.strftime("%Y-%m-%d %H:%M:%S\n") + "".join(traceback.format_exception(e)) + "\n")
    return f"{what} ({type(e).__name__}: {str(e)[:120]}, details in .onecoat/errors.txt)"


def settings(project):
    f = Path(project) / "onecoat.json"
    return json.loads(f.read_text("utf-8")) if f.exists() else {}


def fingerprint(path, *more, code=("geo.py", "glb.py", "simplify.py", "hero.py")):
    m = hashlib.sha1()
    for f in ([path] if Path(path).is_file() else sorted(Path(path).rglob("*.glb"))):
        m.update(Path(f).read_bytes())
    m.update(b"".join((HERE / n).read_bytes() for n in code) + json.dumps(more, sort_keys=True).encode())
    return m.hexdigest()[:16]


def cached(project, kind, name, key, make):
    f = Path(project) / ".onecoat" / f"{kind}_{name}_{key}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes()), True
    for old in f.parent.glob(f"{kind}_{glob_safe(name)}_????????????????.pkl"):
        old.unlink()
    x = make()
    f.parent.mkdir(parents=True, exist_ok=True)
    t = f.with_suffix(f".{os.getpid()}.tmp")
    t.write_bytes(pickle.dumps(x))
    t.replace(f)
    return x, False


def glob_safe(name):
    return re.sub(r"([\[\]*?])", r"[\1]", name)


# ------------------------------------------------------------------ steps that run side by side

def make_hero(project, name, path, opts):
    def make():
        h = hero.load(path, opts.get("height"))
        h.name = name
        hero.wrap(h, log=lambda *a: None)
        h.m = None
        return h
    return cached(project, "hero", name, fingerprint(path, opts), make)


def make_garment(project, name, path, opts):
    """placing a garment on the mannequin takes long and does not depend on size and position, so both steps are remembered on their own"""
    def place():
        return garment.ready(path, name, *raw)
    def shape():
        return fit.shape(cached(project, "placed", name, fingerprint(path, *raw, code=code), place)[0], wish)
    code = ("geo.py", "glb.py", "simplify.py", "hero.py", "garment.py")
    raw, wish = [opts.get(k) for k in ("slot", "turn", "piece", "keep_feet", "swap")], {k: v for k, v in opts.items() if k != "looser"}
    return cached(project, "garment", name, fingerprint(path, wish, code=code + ("fit.py",)), shape)


def step_hero(project, name, path, opts):
    t = time.time()
    h, old = make_hero(project, name, path, opts)
    notes, names = list(h.notes), clip_names(h)
    lack = [k for k, words in (("idle", "idle|stand|breath"), ("walk", "walk"), ("run", "run|sprint|jog")) if not any(re.search(words, n, re.I) for n in h.clips)]
    if lack:
        notes.append(f"no animation for {' and '.join(lack)} in this folder. " + ", ".join(f"{k}: the program uses {'a calm stand it made itself' if names[k] == 'Stand' else names[k]}" for k in lack))
    return dict(name=name, seconds=round(time.time() - t, 1), cached=old, height=round(float(h.height), 3), quality=h.quality, notes=notes, clips=list(h.clips))


def step_garment(project, name, path, opts):
    t = time.time()
    g, old = make_garment(project, name, path, opts)
    return dict(name=name, seconds=round(time.time() - t, 1), cached=old, slot=g.slot, fit=g.fit, notes=g.notes, triangles=len(g.F))


def dress(stage, g, looser=0.0):
    """one garment on one hero, checked in motion and repaired"""
    h = stage.h
    if g.slot in garment.BETA:
        f = fit.carry(g, h)
        hide = fit.hair(g, h, f)
        f.check, f.off = dict(pierced=0.0, holes=0.0, crumpled=0.0, rounds=[(0.0, 0.0)], worst=(0, 0, 0)), np.zeros(len(g.F), bool)
        stage.locked = np.zeros(len(h.F), bool)
        return f, hide
    f = fit.carry(g, h, looser)
    hide = stage.hidden_skin(g, f)
    hide, f, r, log = check.repair_alone(stage, g, f, hide, lambda extra: fit.carry(g, h, looser + extra))
    f.check, f.off = dict(pierced=round(float(r["pierced"]), 3), holes=round(float(r["holes"]), 3), crumpled=round(check.crumpled(g, f), 1), rounds=log, worst=r["worst"]), check.through(stage, g, f)
    return f, hide


def step_outfit(project, out, report, name, path, opts, clothes, wishes):
    """one hero with everything: fits, checks, repairs, hides, writes the files for the game and the pictures for the report"""
    t = time.time()
    h, _ = make_hero(project, name, path, opts)
    if clip_names(h)["idle"] == "Stand":
        h.clips.setdefault("Stand", stand(h))                                                                 # checked like all the other animations
    G = {n: make_garment(project, n, p, wishes.get(n, {}))[0] for n, p in clothes.items()}
    stage = motion.Stage(h)
    F, skin, locked, order = {}, {}, {}, motion.order(G)
    for n, g in G.items():
        F[n], skin[n] = dress(stage, g, wishes.get(n, {}).get("looser", 0) / 1000 + motion.room(n, G, order) * h.size)
        locked[n] = stage.locked
    for a, b in order:
        if G[a].slot in ("Upper", "Lower"):
            X = motion.tuck(stage, G, F, a, b, skin[a] | skin[b])
            if X is not None:
                F[a].tuck = getattr(F[a], "tuck", {}) | {b: X}
    below, pairs = motion.under(stage, G, F, skin, order), {}
    for a, b in list(below):
        below[a, b], log = check.repair_pair(stage, (G[a], G[b]), (motion.tucked(F[a], [b]), F[b]), (skin[a], skin[b]), (locked[a], locked[b]), below[a, b], stage.stay.get((a, b)))
        pairs[a, b] = log
    entry = dict(name=name, file=f"{name}/{name}.glb", height=round(float(h.height), 3), **clip_names(h), hidden={}, items={})
    group, entry["hidden"] = motion.groups(skin, len(h.F))
    stage.arms = motion.arm_room(h, G, F)
    if stage.arms:
        entry["arms"] = dict(bones=[h.S.names[h.found[s + "Arm"]] if s + "Arm" in h.found else "" for s in ("Left", "Right")], turn=stage.arms)
    folder = Path(out) / "wardrobe" / name
    write(folder / f"{name}.glb", h.S, "Body", h.V, h.F, h.UV, vertex_normals(h.Vw, h.Fgood)[h.inv], h.mat, h.materials, name, h.JI4, h.JW4, group, h.clips)
    checks = {}
    for n, g in G.items():
        f = F[n]
        group, hid = motion.groups({b: m for (a, b), m in below.items() if a == n}, len(g.F))
        shapes = {b: (X[g.inv], vertex_normals(X, g.Fw)[g.inv]) for b, X in getattr(f, "tuck", {}).items()}
        k = ~f.off
        write(folder / f"{n}.glb", h.S, n, f.X[g.inv], g.F[k], g.UV, vertex_normals(f.X, g.Fw)[g.inv], g.mat[k], g.materials, n, f.JI[g.inv], f.JW[g.inv], group[k], shapes=shapes)
        numbers = {k: f.check[k] for k in ("pierced", "holes", "crumpled")}
        checks[n] = dict(**numbers, before=f.check["rounds"][0], rating="beta" if g.slot in garment.BETA else check.rating(**numbers))
        entry["items"][n] = dict(file=f"{name}/{n}.glb", hidden=hid, rating=checks[n]["rating"]) | (dict(tuck={b: i for i, b in enumerate(shapes)}) if shapes else {})
    pictures(report, stage, G, F, skin, below, pairs)
    return dict(name=name, entry=entry, seconds=round(time.time() - t, 1), checks=checks, pairs=[dict(inner=a, outer=b, pierced=x["left"][0], holes=x["left"][1], before=round(sum(x["first"]), 3), rating=check.rating(*x["left"])) for (a, b), x in pairs.items()])


# ------------------------------------------------------------------ pictures

def show(stage, worn, moment, view, F, skin, below, G):
    """a picture of the hero with these garments, exactly as the game shows them"""
    h = stage.h
    if not hasattr(h, "tex"):
        h.tex = [draw.picture(m["base"], 1024) if m.get("base") else None for m in h.materials]
    off = np.zeros(len(h.F), bool)
    for n in worn:
        off |= skin[n]
    M = motion.arms_out(h, stage.M[moment], motion.spread(getattr(stage, "arms", {}), stage.names[moment], worn))
    B = motion.pose(h.V, h.JI, h.JW, M)
    meshes = [dict(V=B, F=h.F[~off & (h.mat == i)], UV=h.UV, **surface(h.materials[i], x)) for i, x in enumerate(h.tex)]
    for n in worn:
        g, f = G[n], motion.tucked(F[n], worn)
        if not hasattr(g, "tex"):
            g.tex = [draw.picture(m["base"], 1024) if m.get("base") else None for m in g.materials]
        gone = f.off.copy()
        for o in worn:
            if (n, o) in below:
                gone |= below[n, o]
        X = motion.pose(f.X, f.JI, f.JW, M)[g.inv]
        meshes += [dict(V=X, F=g.F[~gone & (g.mat == i)], UV=g.UV, weld=g.inv, both=True, **surface(g.materials[i], x)) for i, x in enumerate(g.tex)]
    return draw.render(meshes, view, inside=(0.25, 0.12, 0.1))


def surface(material, tex):
    return dict(tex=tex) if tex is not None else dict(color=tuple(np.clip(material.get("color", (0.8, 0.8, 0.8, 1))[:3], 0, 1) ** (1 / 2.2)))


LOOK = dict(Upper=(0.66, 0.78), Lower=(0.34, 0.82), Feet=(0.14, 0.46), Hands=(0.56, 0.9), Head=(0.88, 0.4), Back=(0.68, 0.7), Waist=(0.58, 0.6))                          # height and size of the picture, as parts of the body height


def angle(d, H, z=0.5, size=1.12, up=0.12, w=260, h=330):
    a = np.radians(d)
    return draw.View((np.sin(a), -np.cos(a), up), (0, 0, z * H), size * H, w, h)


def strip(stage, n, F, skin, G, w=260, h=330):
    """one garment: front, back, running, and the moment with the most clipping"""
    H, (z, size) = stage.h.height, LOOK.get(G[n].slot, (0.5, 1.1))
    _, m, c = F[n].check["worst"]
    c = 45 * c if c < 8 else (20, 110, 200, 290)[c - 8]
    busy = min(1, len(stage.M) - 1)
    shots = [(0, 0, z, size), (0, 180, z, size), (busy, 35, 0.5, 1.12), (m, c, 0.5, 1.12)]
    return [show(stage, [n], k, angle(d, H, y, q, w=w, h=h), F, skin, {}, G) for k, d, y, q in shots], ["front", "back", said(stage, busy), said(stage, m, "worst moment")]


def said(stage, moment, more=""):
    """what a picture shows: the name of the animation"""
    return ": ".join(t for t in (more, stage.names[moment] or "at rest") if t)


def pictures(report, stage, G, F, skin, below, pairs):
    folder = Path(report) / "pictures"
    folder.mkdir(parents=True, exist_ok=True)
    for (a, b), x in pairs.items():                                                                           # two garments that do not go together well
        if check.rating(*x["left"]) != "green":
            _, m, c = x["worst"]
            z, size = LOOK["Feet" if "Feet" in (G[a].slot, G[b].slot) else "Lower"]
            z, size = z + 0.08, size + 0.12
            busy = min(1, len(stage.M) - 1)
            draw.sheet([[show(stage, [a, b], k, angle(d, stage.h.height, y, q), F, skin, below, G) for k, d, y, q in ((0, 0, z, size), (0, 180, z, size), (busy, 35, 0.5, 1.12), (m, c, 0.5, 1.12))]], None, folder / f"{stage.h.name}__{a}__{b}.jpg",
                       names=["front", "back", said(stage, busy), said(stage, m, "worst moment")])
    for n in G:
        row, names = strip(stage, n, F, skin, G)
        draw.sheet([row], None, folder / f"{stage.h.name}__{n}.jpg", names=names)
    slots = {}
    for n, g in G.items():
        slots.setdefault(g.slot, []).append(n)
    H, rows, one, two = stage.h.height, [], min(1, len(stage.M) - 1), min(4, len(stage.M) - 1)
    for k in range(min(4, max(len(v) for v in slots.values()))):
        worn = [v[k % len(v)] for v in slots.values()]
        rows.append([show(stage, worn, m, angle(d, H), F, skin, below, G) for m, d in ((0, 0), (0, 180), (one, 35), (two, 250))])
    draw.sheet(rows, [" + ".join(v[k % len(v)] for v in slots.values()) for k in range(len(rows))], folder / f"{stage.h.name}__outfits.jpg", names=["front", "back", said(stage, one), said(stage, two)])


# ------------------------------------------------------------------ files

def suffix(data):
    return ".png" if data[:4] == b"\x89PNG" else ".webp" if data[8:12] == b"WEBP" else ".jpg"


def textures(out, name, materials):
    """every picture is stored once and shared by all heroes"""
    folder = Path(out) / "wardrobe" / "textures"
    folder.mkdir(parents=True, exist_ok=True)
    done = []
    for i, m in enumerate(materials):
        d = {}
        for k in ("base", "normal", "orm", "emissive"):
            if m.get(k):
                f = f"{name}{'' if len(materials) == 1 else i}_{k}{suffix(m[k])}"
                (folder / f).write_bytes(m[k])
                d[k] = f
        done.append(d)
    return done


def write(path, skeleton, mesh, V, F, UV, N, mat, materials, name, JI, JW, group, clips=None, shapes=None):
    w = glb.Writer(skeleton)
    ids = []
    for i, m in enumerate(materials):
        files = {k: f"../textures/{name}{'' if len(materials) == 1 else i}_{k}{suffix(m[k])}" for k in ("base", "normal", "orm", "emissive") if m.get(k)}
        ids.append(w.add_material(f"{name}{'' if len(materials) == 1 else i}", files, m.get("color", (1, 1, 1, 1)), m.get("metallic", 0.0), m.get("roughness", 0.8)))
    w.add_mesh(mesh, V, F, UV, N, mat, tuple(ids) or (None,), JI, JW, group, shapes)
    for n, G in (clips or {}).items():
        w.add_clip(n, G)
    w.save(path)


def clip_names(h):
    def pick(*words):
        for w in words:
            for n in h.clips:
                if re.search(w, n, re.I):
                    return n
        return None
    walk, run = pick(r"^walk", "walk"), pick(r"^run", "run", "sprint", "jog")
    return dict(idle=pick("idle", "stand", "breath") or "Stand", walk=walk or run or "Stand", run=run or walk or "Stand", animations=list(h.clips) + ([] if pick("idle", "stand", "breath") else ["Stand"]))


def stand(h, seconds=3.0):
    """a calm stand for heroes without an idle animation: arms lowered, slow breathing"""
    from scipy.spatial.transform import Rotation
    S, n = h.S, int(seconds * glb.FPS)
    G = np.repeat(S.G[None], n, 0)
    phase = np.sin(np.arange(n) / n * 2 * np.pi)
    kids = {b: [i for i in range(len(S.names)) if up(S.parent, i, k)] for b, k in h.found.items()}

    def turn(b, R):
        k = kids[b]
        p = G[:, h.found[b], :3, 3]
        T = np.tile(np.eye(4), (n, 1, 1))
        T[:, :3, :3] = R
        T[:, :3, 3] = p - np.einsum("fij,fj->fi", R, p)
        G[:, k] = T[:, None] @ G[:, k]

    for s in ("Left", "Right"):
        a, e = (S.G[h.found[s + b], :3, 3] for b in ("Arm", "Hand"))
        d = e - a
        angle = np.degrees(np.arctan2(abs(d[0]), -d[1]))                                                     # 0 = arm hangs straight down (glTF: y up)
        low = max(angle - 14, 0) * (-1 if s == "Left" else 1)
        turn(s + "Arm", Rotation.from_euler("z", (low + phase * 0.8)[:, None], degrees=True).as_matrix())
    if "Spine2" in h.found or "Spine1" in h.found:
        turn("Spine2" if "Spine2" in h.found else "Spine1", Rotation.from_euler("x", (phase * 0.9)[:, None], degrees=True).as_matrix())
    return G


def up(parent, i, k):
    while i >= 0:
        if i == k:
            return True
        i = parent[i]
    return False


# ------------------------------------------------------------------ all of it

def workers(n):
    return max(1, min(n, (os.cpu_count() or 4) - 2, 8))


def end_together():
    """a helper process ends with the program, also when somebody stops the program hard. Otherwise it would go on computing for minutes"""
    def wait():
        multiprocessing.parent_process().join()
        os._exit(1)
    threading.Thread(target=wait, daemon=True).start()


def build(project, out=None, log=print, only=None):
    t0 = time.time()
    p = Path(project).resolve()
    out = Path(out or p / "game")
    heroes, clothes = find(p)
    if not heroes or not clothes:
        raise glb.ModelError(f"Put at least one hero into {p / 'heroes'} and one garment into {p / 'clothes'}.")
    conf = settings(p)
    ho, go = conf.get("heroes", {}), conf.get("clothes", {})
    result = dict(heroes={}, clothes={}, problems=unusable(p))
    for n, why in result["problems"].items():
        log(f"  {n}: NOT USED. {why}")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    with ProcessPoolExecutor(workers(max(len(heroes) + len(clothes), 1)), initializer=end_together) as ex:
        jobs = {ex.submit(step_hero, p, n, f, ho.get(n, {})): ("heroes", n) for n, f in heroes.items()}
        jobs |= {ex.submit(step_garment, p, n, f, go.get(n, {})): ("clothes", n) for n, f in clothes.items()}
        for j in as_completed(jobs):
            kind, n = jobs[j]
            try:
                r = j.result()
                result[kind][n] = r
                if kind == "clothes":
                    r["wish"] = go.get(n, {})
                log(f"  {'hero' if kind == 'heroes' else 'garment'} {n}: ready" + ("" if r["cached"] else f" ({r['seconds']:.0f} s)") + "".join("\n    note: " + t.replace("{adjust}", f'onecoat adjust "{project}" {n}') for t in r["notes"] if kind == "heroes" or not r["cached"]))
            except BrokenProcessPool:
                raise
            except Exception as e:
                result["problems"][n] = reason(e, p)
                log(f"  {n}: NOT USED. {result['problems'][n]}")
        good_h, good_c = {n: f for n, f in heroes.items() if n in result["heroes"]}, {n: f for n, f in clothes.items() if n in result["clothes"]}
        if not good_h or not good_c:
            raise glb.ModelError("Nothing left to build, see the messages above.")
        kept = prepare(out, p)
        if kept:
            log(f"  kept as they are, because you changed them: {', '.join(kept)}. For the newest version delete them and build again")
        for n, f in good_c.items():
            textures(out, n, make_garment(p, n, f, go.get(n, {}))[0].materials)
        for n, f in good_h.items():
            textures(out, n, make_hero(p, n, f, ho.get(n, {}))[0].materials)
        entries = {}
        report = p / "report"
        before = earlier(report / "report.json")
        shutil.rmtree(report, ignore_errors=True)
        jobs = {ex.submit(step_outfit, p, out, report, n, f, ho.get(n, {}), good_c, go): n for n, f in good_h.items()}
        for j in as_completed(jobs):
            try:
                r = j.result()
            except BrokenProcessPool:
                raise
            except Exception as e:
                n = jobs[j]
                result["problems"][n] = reason(e, p, "something unexpected happened while dressing this hero, please report it")
                result["heroes"].pop(n)
                good_h.pop(n)
                log(f"  {n}: NOT USED. {result['problems'][n]}")
                continue
            entries[r["name"]] = r["entry"]
            result["heroes"][r["name"]] |= dict(checks=r["checks"], pairs=r["pairs"])
            count = [sum(c["rating"] == x for c in r["checks"].values()) for x in ("green", "yellow", "red", "beta")]
            log(f"  {r['name']}: {sum(count[:3])} garments fitted and checked, {count[0]} green, {count[1]} yellow, {count[2]} red" + (f", {count[3]} beta (not checked)" if count[3] else "") + f" ({r['seconds']:.0f} s)")
    if not good_h:
        raise glb.ModelError("Nothing left to build, see the messages above.")
    items = [dict(name=n, slot=result["clothes"][n]["slot"], label=label(n, result["clothes"][n]["slot"])) for n in good_c]
    data = dict(version=1, made_with=f"onecoat {__version__}", slots=[s for s in garment.SLOTS + garment.BETA if any(i["slot"] == s for i in items)], heroes=[entries[n] for n in good_h], items=items)
    (out / "wardrobe" / "wardrobe.json").write_text(json.dumps(data, indent=1), "utf-8")
    result |= dict(data=data, project=str(project), out=str(out), report=str(report / "report.html"), seconds=round(time.time() - t0))
    now = {n: dict(clothes=x["checks"], pairs=x["pairs"]) for n, x in result["heroes"].items()}
    result["changed"] = compare(before, now)
    from . import report as pages
    result["to_do"] = pages.write(report, result)
    if result["changed"]:
        log("  clipping compared with the last build:")
        for line in result["changed"][:12]:
            log("    " + line)
    log(f"  done in {result['seconds']} s")
    log(f"  game:   {out}")
    log(f"  report: {result['report']}")
    return result


def earlier(file):
    """the numbers of the last build"""
    try:
        return json.loads(file.read_text("utf-8"))["heroes"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def compare(before, now, least=0.03):
    """what got better or worse since the last build, the biggest change first"""
    def numbers(x):
        out = {n: c["pierced"] + c["holes"] for n, c in x.get("clothes", {}).items() if c["rating"] != "beta"}
        return out | {f"{q['inner']} under {q['outer']}": q["pierced"] + q["holes"] for q in x.get("pairs", [])}
    found = []
    for hero_name, x in now.items():
        old = numbers(before.get(hero_name, {}))
        found += [(old[n] - v, f"{'better' if v < old[n] else 'worse '}  {n} on {hero_name}: {old[n]:.2f} % -> {v:.2f} %") for n, v in numbers(x).items() if n in old and abs(old[n] - v) >= least]
    return [t for _, t in sorted(found, key=lambda f: -abs(f[0]))]


def label(name, slot):
    words = re.split(r"[_\-\s]+", name)
    if words[0].lower() in garment.WORDS.get(slot, ()):
        words = words[1:] or words
    return " ".join(w if w.isupper() else w[:1].upper() + w[1:] for w in words)


def prepare(out, project):
    """The Godot side. A new folder becomes a complete little game. In a Godot project of your own only the wardrobe and the hero script are added.
    Files you changed yourself are never overwritten. Gives the names of scripts that were kept although there is a newer version"""
    out.mkdir(parents=True, exist_ok=True)
    note = out / ".onecoat_files.json"
    known = json.loads(note.read_text("utf-8")) if note.exists() else {}
    foreign = known.get("only_wardrobe", not known and (out / "project.godot").exists())
    template, kept = HERE / "godot", []
    code = lambda f: hashlib.sha1(f.read_bytes()).hexdigest()
    for f in sorted(template.rglob("*")):
        name = f.relative_to(template).as_posix()
        if f.is_dir() or name.endswith((".import", ".uid")) or name.startswith((".godot", "wardrobe")) or foreign and name != "onecoat_hero.gd":
            continue
        to = out / name
        if not to.exists() or known.get(name) == code(to):
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, to)
        elif code(to) != code(f):
            if name.endswith((".gd", ".tscn")):
                kept.append(name)
            continue
        known[name] = code(to)
    if foreign:
        known["only_wardrobe"] = True
    note.write_text(json.dumps(known, indent=1), "utf-8")
    shutil.rmtree(out / "wardrobe", ignore_errors=True)
    (out / "wardrobe").mkdir()
    keep = Path(project) / ".onecoat"                                                                         # lets the button in the Godot editor find this program again
    keep.mkdir(exist_ok=True)
    (keep / "command.json").write_text(json.dumps(dict(python=sys.executable, project=str(project), game=str(out))), "utf-8")
    return kept
