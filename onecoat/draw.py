"""A small software renderer: pictures without opening any 3D program, on every computer, and it knows which surface is seen at every pixel."""
import io

import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont


@njit(cache=True, fastmath=True)
def _raster(P, F, oid, zb, ib, tb, bb):
    H, W = zb.shape
    for t in range(F.shape[0]):
        a, b, c = P[F[t, 0]], P[F[t, 1]], P[F[t, 2]]
        x0, x1 = max(int(np.floor(min(a[0], b[0], c[0]))), 0), min(int(np.ceil(max(a[0], b[0], c[0]))), W - 1)
        y0, y1 = max(int(np.floor(min(a[1], b[1], c[1]))), 0), min(int(np.ceil(max(a[1], b[1], c[1]))), H - 1)
        if x0 > x1 or y0 > y1:
            continue
        d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(d) < 1e-12:
            continue
        inv = 1.0 / d
        for y in range(y0, y1 + 1):
            py = y + 0.5
            for x in range(x0, x1 + 1):
                px = x + 0.5
                w1 = ((px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1])) * inv
                w2 = ((b[0] - a[0]) * (py - a[1]) - (px - a[0]) * (b[1] - a[1])) * inv
                w0 = 1.0 - w1 - w2
                if w0 < -1e-6 or w1 < -1e-6 or w2 < -1e-6:
                    continue
                z = w0 * a[2] + w1 * b[2] + w2 * c[2]
                if z < zb[y, x]:
                    zb[y, x], ib[y, x], tb[y, x] = z, oid, t
                    bb[y, x, 0], bb[y, x, 1], bb[y, x, 2] = w0, w1, w2


class View:
    """an orthographic camera: direction = where it stands seen from the target, size = metres across the picture"""

    def __init__(self, direction, target, size, W=400, H=None):
        f = -np.asarray(direction, float)
        self.f = f / np.linalg.norm(f)
        up = np.array([0, 0, 1.0]) if abs(self.f[2]) < 0.98 else np.array([0, -1.0 if self.f[2] < 0 else 1.0, 0])
        r = np.cross(self.f, up)
        self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)
        self.t, self.size, self.W, self.H = np.asarray(target, float), size, W, H or W

    def project(self, V):
        d, k = V - self.t, self.W / self.size
        return np.stack([d @ self.r * k + self.W / 2, self.H / 2 - d @ self.u * k, d @ self.f], 1)


FRONT, BACK, LEFT, RIGHT, F34, B34 = (0, -1, 0), (0, 1, 0), (1, 0, 0), (-1, 0, 0), (0.7, -1, 0.25), (-0.7, 1, 0.25)


def picture(data, size=1024):
    """texture bytes -> linear colours"""
    im = Image.open(io.BytesIO(data)).convert("RGB")
    if im.size[0] > size:
        im = im.resize((size, size), Image.LANCZOS)
    return (np.asarray(im, np.float32) / 255) ** 2.2


def render(meshes, view, bg=(0.93, 0.96, 0.95), ss=2, inside=None):
    """meshes: dicts with V, F and either tex + UV (per vertex, v down), color (3,) or fcol (per face). inside: colour for the back side of surfaces (not for meshes with both=True)"""
    v = View(-view.f, view.t, view.size, view.W * ss, view.H * ss)
    W, H = v.W, v.H
    zb, ib, tb, bb = np.full((H, W), 1e9), np.full((H, W), -1, np.int32), np.full((H, W), -1, np.int32), np.zeros((H, W, 3))
    for k, m in enumerate(meshes):
        if len(m["F"]):
            _raster(v.project(np.asarray(m["V"], float)), np.asarray(m["F"], np.int64), k, zb, ib, tb, bb)
    img = np.empty((H, W, 3), np.float32)
    img[:] = np.array(bg) ** 2.2 / 1.25
    L = -v.r * 0.45 - v.f * 0.8 + v.u * 0.5
    L /= np.linalg.norm(L)
    for k, m in enumerate(meshes):
        y, x = np.where(ib == k)
        if not len(y):
            continue
        t, w = tb[y, x], bb[y, x]
        V, F = np.asarray(m["V"], float), np.asarray(m["F"])
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        G = m.get("weld", None)
        G = F if G is None else G[F]
        vn = np.zeros((G.max() + 1, 3))
        for i in range(3):
            np.add.at(vn, G[:, i], fn)
        n = np.einsum("ij,ijk->ik", w, vn[G[t]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        back = fn[t] @ v.f > 0
        n[back] *= -1
        if m.get("tex") is not None:
            T = m["tex"]
            uv = np.einsum("ij,ijk->ik", w, m["UV"][F[t]])
            h, wd = T.shape[:2]
            c = T[np.clip((uv[:, 1] % 1 * h).astype(int), 0, h - 1), np.clip((uv[:, 0] % 1 * wd).astype(int), 0, wd - 1)]
        elif "fcol" in m:
            c = np.asarray(m["fcol"], np.float32)[t] ** 2.2
        else:
            c = np.tile(np.asarray(m.get("color", (0.8, 0.8, 0.8)), np.float32) ** 2.2, (len(t), 1))
        sh = 0.36 + 0.72 * np.clip(n @ L, 0, 1) + 0.25 * np.clip(-(n @ v.f), 0, 1)
        c = c * sh[:, None]
        if inside is not None and not m.get("both"):
            c[back] = np.array(inside) ** 2.2 * sh[back][:, None]
        img[y, x] = c
    img = img.reshape(view.H, ss, view.W, ss, 3).mean((1, 3))
    return Image.fromarray((np.clip(img * 1.25, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))


def font(size):
    for f in ("Arial Bold.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def sheet(rows, labels=None, path=None, gap=6, bg=(255, 255, 255), names=None):
    """rows of pictures as one picture; labels: one text per row, names: one text per column, written into every picture"""
    top = 26 if labels else 0
    w = max(sum(i.width + gap for i in r) for r in rows) + gap
    h = sum(max(i.height for i in r) + gap + top for r in rows) + gap
    out = Image.new("RGB", (w, h), bg)
    d, y, f = ImageDraw.Draw(out), gap, font(16)
    for k, r in enumerate(rows):
        if labels:
            d.text((gap + 2, y + 2), labels[k], fill=(20, 60, 66), font=f)
        x = gap
        for c, i in enumerate(r):
            out.paste(i, (x, y + top))
            if names:
                d.text((x + 8, y + top + 6), names[c], fill=(74, 115, 119), font=font(14))
            x += i.width + gap
        y += max(i.height for i in r) + gap + top
    if path:
        out.save(path, quality=88)
    return out
