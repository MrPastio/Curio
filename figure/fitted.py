"""Облегающая одежда: майка, футболка, шорты, легинсы — вторая кожа поверх той же плоти.

Обычные вещи (cloth.py) сидят на обхватах и висят. Трикотаж повторяет форму, поэтому берёт саму сетку
кожи, отступает от неё на толщину ткани и режется по кромкам. Складок и столкновений считать не нужно:
ткань тянется вместе с мышцами. Удобно и там, где важно видеть, как работает тело.

    Fitted("tee", RED, kind="tee")          # tank, tee, crop, shorts, briefs, leggings
"""

from dataclasses import dataclass

import numpy as np

from . import anatomy
from .body import bone_t, chain, rings
from .cloth import Garment
from .geom import Y, Z, v3
from .look import Mat, _open_runs, brush_line
from .rig import SIDES
from .skin import Sheet

# Низ штанины и рукава — доля костей (0…1 бедро или плечо, 1…2 голень или предплечье).
LEG = {"briefs": 0.02, "shorts": 0.52, "leggings": 1.90}
ARM = {"tank": None, "crop": None, "tee": 0.46, "long": 1.93}


@dataclass
class Fitted(Garment):
    """kind — покрой: tank, tee, long, crop (верх) или briefs, shorts, leggings (низ);
    ease — толщина ткани, см; length — свой низ штанины или рукава вместо стандартного."""

    layer: int = 1
    kind: str = "tee"
    ease: float = 0.45
    length: float = None
    trim: str = None  # цвет канта; None — тон самой ткани

    def build_order(self):
        return self.layer * 10 + (0 if self.kind in LEG else 1)

    def shape(self, ctx):
        ctx.wear(self)
        return None

    def draw(self, built, ctx):
        sk, fig = ctx.sk, ctx.fig
        body = anatomy.body_of(sk)
        hh = sk.build.head_h
        out = []
        # Ткань перекидывается через мелкие ямки: рельеф под ней мягче, чем у кожи.
        if self.kind in LEG:
            end = LEG[self.kind] if self.length is None else self.length
            top = sk.p["pelvis"] + sk.R["pelvis"] @ v3(0, 0, (0.16 if self.kind == "briefs" else 0.24) * hh)

            def waist(v):  # пояс одним срезом через торс и верх бёдер, спереди чуть ниже
                q = v - top
                return -(q @ (sk.R["pelvis"] @ Z)) - 0.09 * (q @ (sk.R["pelvis"] @ Y))

            self._piece(out, fig, sk, body, "trunk", "seat", ["torso"], waist)
            for n in SIDES:
                def low(v, n=n):
                    t = bone_t(sk, v, f"hip.{n}", f"knee.{n}", f"ankle.{n}")
                    rise = 0.0
                    if self.kind == "briefs":  # вырез по паху поднимается к бедру
                        s = SIDES[n]
                        rise = 0.10 * ((v - sk.p[f"hip.{n}"]) @ (sk.R["pelvis"] @ v3(s, 0, 0))) / (0.35 * hh)
                    # Согнутое бедро поднимается выше пояса — это уже не верх, а нога.
                    lean = (v - sk.p[f"hip.{n}"]) @ (sk.R["pelvis"] @ Y) > 0.42 * hh
                    return np.minimum((end - rise - t) * 10, np.where(lean, 5.0, waist(v)))
                self._piece(out, fig, sk, body, f"leg.{n}", f"leg.{n}", [f"leg.{n}.thigh"], low)
            return out
        up, fwd = sk.R["chest"] @ Z, sk.R["chest"] @ Y
        neck = sk.p["neck"] - up * 0.10 * hh
        axis = sk.R["neck"] @ Z

        def hem_line(v):
            if self.kind == "crop":
                return (v - sk.p["chest"]) @ up + 0.52 * hh
            return (v - sk.p["pelvis"]) @ (sk.R["pelvis"] @ Z) - 0.02 * hh

        def torso(v):
            q = v - neck
            flat = q - np.outer(q @ axis, axis)
            r = np.linalg.norm(flat, axis=1)
            bare = self.kind in ("tank", "crop")
            front = np.clip(flat @ fwd / np.maximum(r, 1e-6), 0, 1) ** 2
            # Ворот: сбоку его держит ширина на плечах, спереди — глубина выреза; угол скруглён.
            wide = (0.43 if bare else 0.33) * hh + 0.12 * hh * front - r
            tall = q @ up + (0.02 + (0.30 if bare else 0.13) * front) * hh
            k = 0.12 * hh
            e = np.clip(k - np.abs(wide - tall), 0, k) / k
            collar = np.where(q @ up > -0.55 * hh, -(np.minimum(wide, tall) - e * e * k / 4), 5.0)
            f = np.minimum(collar, hem_line(v))
            if ARM[self.kind] is None:
                for n, s in SIDES.items():  # пройма: ткань кончается у плеча
                    side = (v - sk.p[f"shoulder.{n}"]) @ (sk.R["chest"] @ v3(s, 0, 0))
                    low = np.clip(-(v - sk.p[f"shoulder.{n}"]) @ up / (0.52 * hh), 0, 2)
                    f = np.minimum(f, -side - 0.18 * hh + 0.07 * hh * low**2 + 4.0 * hh * np.maximum(low - 1.3, 0))
            return f

        self._piece(out, fig, sk, body, "trunk", "body", ["torso", "yoke"], torso)
        if self.kind != "crop":  # бок таза принадлежит уже коже ноги — ткань закрывает и его
            for n in SIDES:
                self._piece(out, fig, sk, body, f"leg.{n}", f"side.{n}", [f"leg.{n}.thigh"],
                            lambda v, n=n: np.where((v - sk.p[f"hip.{n}"]) @ (sk.R["pelvis"] @ Y) > 0.42 * hh, -5.0, hem_line(v)))
        if ARM[self.kind] is not None:
            end = ARM[self.kind] if self.length is None else self.length
            for n in SIDES:
                self._piece(out, fig, sk, body, f"arm.{n}", f"sleeve.{n}", [f"arm.{n}.upper"],
                            lambda v, n=n: (end - bone_t(sk, v, f"shoulder.{n}", f"elbow.{n}", f"wrist.{n}")) * 10)
        return out

    def _piece(self, out, fig, sk, body, zone, part, ring_parts, f):
        base = Sheet(*body.skin(zone))
        cut, edge = base.cut(f(base.v))
        if cut.empty:
            return
        # У кромки ткань прижата к телу, дальше держится на свою толщину.
        v = cut.v + cut.n * self.ease
        sheet = Sheet(v, cut.n, cut.hollow * 0.45, cut.tri)
        nm = fig.name
        # Поверх кожи своей зоны, но не поверх кисти, лежащей на бедре.
        limb = ("leg",) if self.kind in LEG or part.startswith("side") else ("arm", "leg")
        over = {f"{nm}.{x}": 0.8 for x in ("torso", "neck", *limb)}
        over.update({f"{nm}.{g.name}": 0.5 for g in fig.garments if g is not self and g.build_order() < self.build_order()})
        if part in ("seat", "body"):  # сшитые куски одной вещи: спор на стыке решает торс
            over[f"{nm}.{self.name}."] = 0.3
        s = self.surf(fig, part, [chain(rings(sk, p)) for p in ring_parts], streak=False, over=over,
                      group=f"{nm}.{self.name}", mesh=sheet, line_w=0.9 * fig.line_w)
        s.decor.append(_Hem(v[edge], cut.n[edge], self.trim or self.mat.deep, self.trim is not None))
        out.append(s)


class _Hem:
    """Кромка: линия по краю и шов в сантиметре от него."""

    def __init__(self, segs, normals, col, wide):
        self.segs, self.normals, self.col, self.wide = segs, normals, col, wide

    def __call__(self, leaf, p, cam, light):
        S = self.segs
        if not len(S) or getattr(p, "gbuf", None) is None:
            return
        face = np.einsum("eij,eij->ei", self.normals, cam.view_dir(S)).mean(axis=1) < 0.02
        k = float(cam.scale_at(S.reshape(-1, 3).mean(axis=0)))
        for line in _chains(S[face]):
            if np.linalg.norm(np.diff(line, axis=0), axis=1).sum() < 3.0:  # крошка среза, а не край вещи
                continue
            w = float(np.clip((0.9 if self.wide else 0.28) * k, 1.0, 9.0))
            uv, d, _ = cam.project(line)
            (x0, y0, s, nx, ny), depth = p.gbuf
            i = np.clip(np.rint((uv[:, 0] - x0) / s).astype(int), 0, nx - 1)
            j = np.clip(np.rint((uv[:, 1] - y0) / s).astype(int), 0, ny - 1)
            hidden = d > depth[j, i] + 1.5  # край лежит на границе растра: пустота под ним — не помеха
            for r in _open_runs(~hidden):
                if len(r) > 2:
                    brush_line(leaf, uv[r], self.col, w, 0.85 if self.wide else 0.6, tin=0.02, tout=0.02)


def _chains(S):
    """Отрезки (E, 2, 3) → ломаные."""
    key = {}
    links = []
    pts = []
    for a, b in S:
        ids = []
        for q in (a, b):
            h = tuple(np.round(q, 4))
            if h not in key:
                key[h] = len(pts)
                pts.append(q)
                links.append([])
            ids.append(key[h])
        if ids[0] != ids[1]:
            links[ids[0]].append(ids[1])
            links[ids[1]].append(ids[0])
    seen = [False] * len(pts)
    out = []
    for ring in (False, True):
        for s in range(len(pts)):
            if seen[s] or (not ring and len(links[s]) != 1):
                continue
            seen[s] = True
            line, cur = [s], s
            while True:
                nxt = next((x for x in links[cur] if not seen[x]), None)
                if nxt is None:
                    break
                seen[nxt] = True
                line.append(nxt)
                cur = nxt
            if ring and len(line) > 2:
                line.append(s)
            out.append(np.array([pts[i] for i in line]))
    return out


# Трикотаж: тон по форме, как у кожи, но суше — без блика и свечения кромки.
def jersey(lit, mid, shade, deep, line, **kw):
    return Mat(lit, mid, shade, deep, line, bounce=shade, wrap=0.08, name="jersey", soft=0.16, gloss=0.06, sheen=lit, **kw)


INK_BLUE = jersey("5f7fb0", "3f5c8e", "2b3f69", "1a2645", "10172c")
BRICK = jersey("e07a5c", "c05a44", "8d3d36", "55242a", "2c1218")
GRAPHITE = jersey("70727f", "4f505d", "363643", "20202b", "121219")
CHALK = jersey("f4efe4", "d8d0c2", "a59a96", "6d6170", "35293a")
MOSS = jersey("9db06a", "778c4c", "53653b", "33402c", "1a2218")
