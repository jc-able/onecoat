"""Reads and writes GLB files (glTF 2.0), the format Meshy exports. Only numpy is needed.

Inside the program everything is in metres with Z up and the hero facing -Y. glTF has Y up and the hero facing +Z."""
import base64
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

TO_GLTF = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]])               # ours -> glTF
TO_OURS = TO_GLTF.T
TYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT3": 9, "MAT4": 16}
FPS = 30


class ModelError(Exception):
    """something is wrong with an input file; the text tells the user what to do"""


class Gltf:
    """raw access to a .glb file"""

    def __init__(self, path):
        self.path = Path(path)
        b = self.path.read_bytes()
        if b[:4] != b"glTF":
            raise ModelError(f"{self.path.name} is not a GLB file. In Meshy choose the format GLB when downloading.")
        n = struct.unpack("<I", b[12:16])[0]
        self.j = json.loads(b[20:20 + n])
        self.bin = b[28 + n:] if len(b) > 28 + n else b""
        need = set(self.j.get("extensionsRequired", [])) & {"KHR_draco_mesh_compression", "EXT_meshopt_compression"}
        if need:
            raise ModelError(f"{self.path.name} is compressed ({', '.join(need)}). Download it from Meshy without compression.")

    def view(self, i):
        v = self.j["bufferViews"][i]
        return self.bin[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]], v.get("byteStride")

    def array(self, i):
        a = self.j["accessors"][i]
        t, w = np.dtype(TYPES[a["componentType"]]), WIDTH[a["type"]]
        out = np.zeros((a["count"], w), t)
        if "bufferView" in a:
            b, stride = self.view(a["bufferView"])
            b = b[a.get("byteOffset", 0):]
            if stride and stride != t.itemsize * w:
                out = np.stack([np.frombuffer(b, t, w, k * stride) for k in range(a["count"])])
            else:
                out = np.frombuffer(b, t, a["count"] * w).reshape(-1, w).copy()
        if "sparse" in a:
            s = a["sparse"]
            idx = np.frombuffer(self.view(s["indices"]["bufferView"])[0][s["indices"].get("byteOffset", 0):], TYPES[s["indices"]["componentType"]], s["count"])
            out[idx] = np.frombuffer(self.view(s["values"]["bufferView"])[0][s["values"].get("byteOffset", 0):], t, s["count"] * w).reshape(-1, w)
        if a.get("normalized") and t.kind in "iu":
            out = out / np.iinfo(t).max
        return out

    def image(self, texture):
        """(bytes, file ending) of a texture, or None"""
        if texture is None:
            return None
        t = self.j["textures"][texture["index"]]
        k = t.get("source", t.get("extensions", {}).get("EXT_texture_webp", {}).get("source"))
        if k is None:
            return None
        im = self.j["images"][k]
        if "bufferView" in im:
            data = self.view(im["bufferView"])[0]
        elif im.get("uri", "").startswith("data:"):
            data = base64.b64decode(im["uri"].split(",", 1)[1])
        else:
            p = self.path.parent / im["uri"]
            if not p.exists():
                return None
            data = p.read_bytes()
        return data

    def local(self, node):
        n = self.j["nodes"][node]
        if "matrix" in n:
            return np.array(n["matrix"], float).reshape(4, 4).T
        return trs(n.get("translation", [0, 0, 0]), n.get("rotation", [0, 0, 0, 1]), n.get("scale", [1, 1, 1]))

    def parents(self):
        p = np.full(len(self.j["nodes"]), -1)
        for i, n in enumerate(self.j["nodes"]):
            for c in n.get("children", []):
                p[c] = i
        return p


def trs(t, q, s):
    M = np.eye(4)
    M[:3, :3] = Rotation.from_quat(q).as_matrix() * np.asarray(s, float)
    M[:3, 3] = t
    return M


class Model:
    """a mesh with its materials: V, F, UV (per vertex, v down as in glTF), mat (material of every face), JI + JW (bones and weights)"""


def read(path):
    g = Gltf(path)
    parent = g.parents()
    world = {}

    def matrix(i):
        if i not in world:
            world[i] = g.local(i) if parent[i] < 0 else matrix(parent[i]) @ g.local(i)
        return world[i]

    m = Model()
    m.path, m.name, m.gltf = Path(path), Path(path).stem, g
    V, F, UV, JI, JW, mat, skin = [], [], [], [], [], [], None
    count = 0
    for i, node in enumerate(g.j.get("nodes", [])):
        if "mesh" not in node:
            continue
        for p in g.j["meshes"][node["mesh"]]["primitives"]:
            if p.get("mode", 4) != 4 or "POSITION" not in p["attributes"]:
                continue
            a = p["attributes"]
            v = g.array(a["POSITION"]).astype(float)
            f = g.array(p["indices"]).ravel().astype(np.int64) if "indices" in p else np.arange(len(v))
            if "skin" in node and "JOINTS_0" in a:
                skin = node["skin"] if skin is None else skin
                ji, jw = g.array(a["JOINTS_0"]).astype(int), g.array(a["WEIGHTS_0"]).astype(float)
                if "JOINTS_1" in a:
                    ji, jw = np.c_[ji, g.array(a["JOINTS_1"]).astype(int)], np.c_[jw, g.array(a["WEIGHTS_1"]).astype(float)]
            else:
                M = matrix(i)
                v = v @ M[:3, :3].T + M[:3, 3]
                ji, jw = np.zeros((len(v), 4), int), np.zeros((len(v), 4))
            V.append(v @ TO_OURS.T)
            F.append(f.reshape(-1, 3) + count)
            UV.append(g.array(a["TEXCOORD_0"]).astype(float) if "TEXCOORD_0" in a else np.zeros((len(v), 2)))
            JI.append(np.pad(ji, ((0, 0), (0, 8 - ji.shape[1]))))
            JW.append(np.pad(jw, ((0, 0), (0, 8 - jw.shape[1]))))
            mat.append(np.full(len(f) // 3, p.get("material", -1)))
            count += len(v)
    if not V:
        raise ModelError(f"{m.path.name} contains no mesh.")
    m.V, m.F, m.UV = np.concatenate(V), np.concatenate(F), np.concatenate(UV)
    m.JI, m.JW, m.mat = np.concatenate(JI), np.concatenate(JW), np.concatenate(mat)
    m.materials = [material(g, k) for k in range(len(g.j.get("materials", [])))]
    if (m.mat < 0).any():                                                                                # a model without colours, for example a shape made to try out a prompt
        m.mat = np.where(m.mat < 0, len(m.materials), m.mat)
        m.materials.append(dict(base=None, normal=None, orm=None, emissive=None, color=(0.55, 0.55, 0.52, 1.0), metallic=0.0, roughness=0.9))
    m.skin = skin
    return m


def is_normal_map(data):
    """a normal map is light blue. Some exporters write another picture into its place, which would draw false creases"""
    try:
        r, g, b = np.asarray(Image.open(io.BytesIO(data)).convert("RGB").resize((32, 32)), float).reshape(-1, 3).mean(0) / 255
    except Exception:
        return False
    return abs(r - 0.5) < 0.15 and abs(g - 0.5) < 0.15 and b > 0.75


def material(g, k):
    d = g.j["materials"][k]
    p = d.get("pbrMetallicRoughness", {})
    normal = g.image(d.get("normalTexture"))
    if normal is not None and not is_normal_map(normal):
        normal = None
    return dict(name=d.get("name", "Material"), base=g.image(p.get("baseColorTexture")), orm=g.image(p.get("metallicRoughnessTexture")), normal=normal,
                emissive=g.image(d.get("emissiveTexture")), color=p.get("baseColorFactor", [1, 1, 1, 1]), metallic=p.get("metallicFactor", 1.0), roughness=p.get("roughnessFactor", 1.0))


# ------------------------------------------------------------------ bones and movements

class Skeleton:
    """names, parent (index or -1), G = place and direction of every bone in the pose the mesh was bound in (glTF axes, metres, without scale)"""


def unscaled(M):
    R = M[..., :3, :3]
    s = np.cbrt(np.abs(np.linalg.det(R)))[..., None, None]
    U, _, Vt = np.linalg.svd(R / np.maximum(s, 1e-12))
    out = np.zeros_like(M)
    out[..., :3, :3], out[..., :3, 3], out[..., 3, 3] = U @ Vt, M[..., :3, 3], 1
    return out


def skeleton(m):
    g, skin = m.gltf, m.gltf.j["skins"][m.skin]
    joints, up = skin["joints"], g.parents()
    s = Skeleton()
    s.nodes = joints
    s.names = [g.j["nodes"][i].get("name", f"bone{i}") for i in joints]
    s.parent = np.full(len(joints), -1)
    for k, i in enumerate(joints):
        p = up[i]
        while p >= 0 and p not in joints:
            p = up[p]
        s.parent[k] = joints.index(p) if p >= 0 else -1
    s.G = unscaled(np.linalg.inv(np.swapaxes(g.array(skin["inverseBindMatrices"]).reshape(-1, 4, 4).astype(float), 1, 2)))
    s.order = sorted(range(len(joints)), key=lambda k: depth(s.parent, k))
    return s


def depth(parent, k):
    n = 0
    while parent[k] >= 0:
        k, n = parent[k], n + 1
    return n


def clips(path, names):
    """all movements in a file: {name: array (frames, bones, 4, 4)} = place and direction of every bone, 30 pictures per second, glTF axes"""
    g = Gltf(path)
    nodes = g.j.get("nodes", [])
    byname = {n.get("name"): i for i, n in enumerate(nodes)}
    up, out = g.parents(), {}
    short = lambda n: n.replace("mixamorig:", "").lower()
    byshort = {short(n): i for n, i in byname.items() if n}
    want = [byname.get(n, byshort.get(short(n), -1)) for n in names]
    if min(want) < 0:
        return out
    order, seen = [], set()

    def visit(i):
        if i in seen or i < 0:
            return
        visit(up[i])
        seen.add(i)
        order.append(i)

    for i in want:
        visit(i)
    for k, a in enumerate(g.j.get("animations", [])):
        end = max((float(g.array(s["input"]).max()) for s in a["samplers"]), default=0)
        if end < 0.1:
            continue
        T = np.arange(int(round(end * FPS)) + 1) / FPS
        base = {i: [np.tile(x, (len(T), 1)) for x in (nodes[i].get("translation", [0, 0, 0]), nodes[i].get("rotation", [0, 0, 0, 1]), nodes[i].get("scale", [1, 1, 1]))] for i in order}
        for c in a["channels"]:
            i, what = c["target"].get("node"), c["target"]["path"]
            if i not in base or what == "weights":
                continue
            s = a["samplers"][c["sampler"]]
            t, v = g.array(s["input"]).ravel().astype(float), g.array(s["output"]).astype(float)
            if s.get("interpolation") == "CUBICSPLINE":
                v = v.reshape(len(t), 3, -1)[:, 1]
            q = np.clip(T, t[0], t[-1])
            if what == "rotation":
                v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
                base[i][1] = np.tile(v[0], (len(T), 1)) if len(t) < 2 else Slerp(t, Rotation.from_quat(v))(q).as_quat()
            else:
                base[i][0 if what == "translation" else 2] = np.stack([np.interp(q, t, v[:, x]) for x in range(3)], 1)
        G = {}
        for i in order:
            L = np.zeros((len(T), 4, 4))
            L[:, :3, :3] = Rotation.from_quat(base[i][1]).as_matrix() * base[i][2][:, None, :]
            L[:, :3, 3], L[:, 3, 3] = base[i][0], 1
            G[i] = L if up[i] < 0 else G[up[i]] @ L
        out[clip_name(a.get("name"), path, k)] = unscaled(np.stack([G[i] for i in want], 1))
    return out


def clip_name(raw, path, k):
    n = (raw or "").split("|")
    n = [x for x in n if x and x.lower() not in ("armature", "baselayer") and not x.lower().startswith("clip")]
    n = n[0] if n else Path(path).stem
    return "_".join(n.replace("-", " ").split()).lower()


# ------------------------------------------------------------------ writing

class Writer:
    def __init__(self, skeleton=None):
        self.bin, self.materials = bytearray(), {}
        self.j = dict(asset=dict(version="2.0", generator="onecoat"), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], accessors=[], bufferViews=[], materials=[])
        self.s = skeleton
        if skeleton is not None:
            s, n = skeleton, len(skeleton.names)
            self.local = lambda G: np.stack([G[..., k, :, :] if s.parent[k] < 0 else np.linalg.inv(G[..., s.parent[k], :, :]) @ G[..., k, :, :] for k in range(n)], -3)
            L = self.local(s.G)
            self.j["nodes"].append(dict(name="Rig", children=[k + 1 for k in range(n) if s.parent[k] < 0]))
            self.j["scenes"][0]["nodes"].append(0)
            q = Rotation.from_matrix(L[:, :3, :3]).as_quat()
            for k in range(n):
                d = dict(name=s.names[k], translation=L[k, :3, 3].tolist(), rotation=q[k].tolist())
                kids = [i + 1 for i in range(n) if s.parent[i] == k]
                if kids:
                    d["children"] = kids
                self.j["nodes"].append(d)
            inverse = np.swapaxes(np.linalg.inv(s.G), 1, 2).reshape(n, 16)
            self.j["skins"] = [dict(name="Rig", joints=list(range(1, n + 1)), skeleton=1 + int(np.where(s.parent < 0)[0][0]), inverseBindMatrices=self.put(inverse, "<f4", "MAT4"))]

    def put(self, a, t, kind, target=None, limits=False):
        a = np.ascontiguousarray(a, t)
        while len(self.bin) % 4:
            self.bin.append(0)
        v = dict(buffer=0, byteOffset=len(self.bin), byteLength=a.nbytes)
        if target:
            v["target"] = target
        self.bin += a.tobytes()
        self.j["bufferViews"].append(v)
        d = dict(bufferView=len(self.j["bufferViews"]) - 1, componentType={v: k for k, v in TYPES.items()}[t], count=len(a), type=kind)
        if limits:
            d["min"], d["max"] = np.atleast_1d(a.min(0)).tolist(), np.atleast_1d(a.max(0)).tolist()
        self.j["accessors"].append(d)
        return len(self.j["accessors"]) - 1

    def put_moves(self, d, limits=False):
        """how far every point moves. Only the points that do move are written down"""
        k = np.where((np.abs(d) > 1e-5).any(1))[0]
        if len(k) > 0.7 * len(d):
            return self.put(d, "<f4", "VEC3", 34962, limits)
        k = k if len(k) else np.array([0])
        values = np.asarray(d[k], "<f4")
        i, v = self.put(k, "<u4", "SCALAR"), self.put(values, "<f4", "VEC3")
        i, v = self.j["accessors"][i]["bufferView"], self.j["accessors"][v]["bufferView"]
        del self.j["accessors"][-2:]
        a = dict(componentType=5126, count=len(d), type="VEC3", sparse=dict(count=len(k), indices=dict(bufferView=i, componentType=5125), values=dict(bufferView=v)))
        if limits:
            a["min"], a["max"] = np.minimum(values.min(0), 0).tolist(), np.maximum(values.max(0), 0).tolist()
        self.j["accessors"].append(a)
        return len(self.j["accessors"]) - 1

    def add_material(self, name, files, color=(1, 1, 1, 1), metallic=0.0, roughness=0.8):
        """files: relative paths (or the bytes) of the pictures {base, normal, orm, emissive}"""
        if name in self.materials:
            return self.materials[name]
        m = dict(name=name, doubleSided=True, pbrMetallicRoughness=dict(baseColorFactor=list(color), metallicFactor=metallic, roughnessFactor=roughness))
        for k, f in files.items():
            im, tx = self.j.setdefault("images", []), self.j.setdefault("textures", [])
            self.j.setdefault("samplers", [dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)])
            if isinstance(f, bytes):                                                                          # a picture inside the file
                while len(self.bin) % 4:
                    self.bin.append(0)
                self.j["bufferViews"].append(dict(buffer=0, byteOffset=len(self.bin), byteLength=len(f)))
                self.bin += f
                im.append(dict(bufferView=len(self.j["bufferViews"]) - 1, mimeType="image/png" if f[:4] == b"\x89PNG" else "image/jpeg", name=f"{name}_{k}"))
            else:
                im.append(dict(uri=f, name=Path(f).stem))
            tx.append(dict(source=len(im) - 1, sampler=0))
            ref = dict(index=len(tx) - 1)
            if k == "base":
                m["pbrMetallicRoughness"]["baseColorTexture"] = ref
            elif k == "orm":
                m["pbrMetallicRoughness"]["metallicRoughnessTexture"] = ref
            elif k == "normal":
                m["normalTexture"] = ref
            else:
                m["emissiveTexture"], m["emissiveFactor"] = ref, [1, 1, 1]
        self.j["materials"].append(m)
        self.materials[name] = len(self.j["materials"]) - 1
        return self.materials[name]

    def add_mesh(self, name, V, F, UV, N, mat=None, materials=(None,), JI=None, JW=None, group=None, shapes=None):
        """group: number of the hide group of every face; it is stored in the second UV set, so any engine can read it. shapes: {name: (V, N)}, other positions of the same points (blend shapes)"""
        mat = np.zeros(len(F), int) if mat is None else mat
        group = np.zeros(len(F), int) if group is None else group
        prims = []
        for k, material in enumerate(materials):
            f = np.where(mat == k)[0]
            if not len(f):
                continue
            key = np.stack([F[f].ravel(), np.repeat(group[f], 3)], 1)
            u, inv = np.unique(key, axis=0, return_inverse=True)
            v = u[:, 0]
            a = dict(POSITION=self.put(V[v] @ TO_GLTF.T, "<f4", "VEC3", 34962, True), NORMAL=self.put(N[v] @ TO_GLTF.T, "<f4", "VEC3", 34962), TEXCOORD_0=self.put(UV[v], "<f4", "VEC2", 34962),
                     TEXCOORD_1=self.put(np.stack([u[:, 1], np.zeros(len(u))], 1), "<f4", "VEC2", 34962))
            if JI is not None:
                a["JOINTS_0"], a["WEIGHTS_0"] = self.put(JI[v], "<u2", "VEC4", 34962), self.put(JW[v], "<f4", "VEC4", 34962)
            p = dict(attributes=a, indices=self.put(inv.ravel(), "<u4", "SCALAR", 34963))
            if material is not None:
                p["material"] = material
            if shapes:
                p["targets"] = [dict(POSITION=self.put_moves((x[v] - V[v]) @ TO_GLTF.T, True), NORMAL=self.put_moves((y[v] - N[v]) @ TO_GLTF.T)) for x, y in shapes.values()]
            prims.append(p)
        self.j["meshes"].append(dict(name=name, primitives=prims) | (dict(weights=[0.0] * len(shapes), extras=dict(targetNames=list(shapes))) if shapes else {}))
        n = dict(name=name, mesh=len(self.j["meshes"]) - 1)
        if JI is not None:
            n["skin"] = 0
        self.j["nodes"].append(n)
        self.j["scenes"][0]["nodes"].append(len(self.j["nodes"]) - 1)

    def add_clip(self, name, G):
        """G as returned by clips()"""
        L = self.local(G)
        rest = self.local(self.s.G)
        time = self.put((np.arange(len(L)) / FPS)[:, None], "<f4", "SCALAR", None, True)
        ch, sm = [], []

        def channel(k, path, value, kind):
            sm.append(dict(input=time, output=self.put(value, "<f4", kind), interpolation="LINEAR"))
            ch.append(dict(sampler=len(sm) - 1, target=dict(node=k + 1, path=path)))

        for k in range(L.shape[1]):
            q = Rotation.from_matrix(L[:, k, :3, :3]).as_quat()
            q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1))[:, None]
            channel(k, "rotation", q, "VEC4")
            if self.s.parent[k] < 0 or np.abs(L[:, k, :3, 3] - rest[k, :3, 3]).max() > 0.002:
                channel(k, "translation", L[:, k, :3, 3], "VEC3")
        self.j.setdefault("animations", []).append(dict(name=name, samplers=sm, channels=ch))

    def save(self, path):
        while len(self.bin) % 4:
            self.bin.append(0)
        self.j["buffers"] = [dict(byteLength=len(self.bin))]
        t = json.dumps({k: v for k, v in self.j.items() if v != []}, separators=(",", ":")).encode()
        t += b" " * (-len(t) % 4)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(t) + len(self.bin)) + struct.pack("<II", len(t), 0x4E4F534A) + t + struct.pack("<II", len(self.bin), 0x004E4942) + bytes(self.bin))
