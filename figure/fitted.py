"""Облегающая одежда: майка, футболка, шорты, легинсы — ткань, натянутая на ту же плоть.

Обычные вещи (cloth.py) сидят на обхватах и висят. Трикотаж берёт сетку кожи, отступает на толщину ткани
и режется по кромкам — но форму тела не копирует: ткань умеет только тянуть. Поперёк она идёт по прямой
от выступа к выступу, вниз от груди и лопаток падает, а не затекает под них (_taut). И держит тело:
мягкое под ней качается меньше и лежит выше (holds → life.held).

    Fitted("tee", RED, kind="tee")          # tank, tee, crop, bra, shorts, briefs, leggings

Бельё (briefs, bra) кроится по месту на коже в покое (skinmap.rest), а не по плоскостям в кадре:
кромка — одна гладкая линия в любой позе и на любой комплекции.
"""

from dataclasses import dataclass

import numpy as np

from . import anatomy
from .body import bone_t, chain, rings
from .cloth import Garment
from .geom import Y, Z, unit, v3
from .look import Mat, _open_runs, brush_line
from .rig import SIDES
from .skin import Sheet

# Какую долю качания мягкого гасит вещь там, где облегает. Спортивный топ — главная опора: по замерам
# такие гасят от трети до трёх четвертей хода груди; майка и футболка — примерно как обычный лифчик под ними.
HOLD = {"crop": 0.55, "bra": 0.55, "tank": 0.28, "tee": 0.17, "long": 0.17, "briefs": 0.20, "shorts": 0.35, "leggings": 0.45}
# Ткань поперёк тела: насколько перекрывает ямки (1 — по прямой от выступа к выступу) и как круто может
# уходить внутрь ниже выступа (см внутрь на см вниз): эластичный топ облегает и снизу, футболка падает.
SPAN = {"crop": (0.92, 0.62), "bra": (0.92, 0.62), "tank": (0.92, 0.36), "tee": (0.95, 0.22), "long": (0.95, 0.24)}
# Жёсткость на изгиб: сколько раз ткань разравнивает мелкий рельеф под собой (мышцы, рёбра, ключицы).
STIFF = {"crop": 24, "bra": 24, "tank": 18, "tee": 30, "long": 30, "briefs": 6, "shorts": 14, "leggings": 5}
# Низ штанины и рукава — доля костей (0…1 бедро или плечо, 1…2 голень или предплечье).
CUT = ("briefs", "bra")  # бельё: выкройка по месту на теле в покое
LEG = {"briefs": 0.02, "shorts": 0.52, "leggings": 1.90}
ARM = {"tank": None, "crop": None, "bra": None, "tee": 0.46, "long": 1.93}


def _smin(a, b, k):
    """Скруглённый минимум: угол выкройки — дуга, а не излом."""
    e = np.clip(k - np.abs(a - b), 0, k) / k
    return np.minimum(a, b) - e * e * k / 4


def _place(sk, zone, v):
    """Место точек у таза на теле в покое: выше сгиба кожу ведёт таз, ниже — бедро, граница — биссектриса
    сустава. Ответ зависит только от точки, а не от зоны, поэтому куски выкройки сходятся на шве, а
    у сидящего ткань остаётся на тазу, а не уезжает вместе с бедром."""
    from .skinmap import _still

    _, _, F0 = _still(sk.build)
    F, soft = anatomy.Frames(sk), 0.035 * sk.build.height

    def back(name, n):
        (p, R), (p0, R0) = F(name, n), F0(name, n)
        return p0 + (v - p) @ (R @ R0.T)

    pelvis = back("pelvis", "r")
    out = pelvis.copy()
    for n, s in SIDES.items():
        hip, knee = sk.p[f"hip.{n}"], sk.p[f"knee.{n}"]
        w = np.clip(((v - hip) @ unit(unit(knee - hip) - sk.R["pelvis"] @ Z) + soft) / (2 * soft), 0, 1)
        w = (w * w * (3 - 2 * w))[:, None]
        on = s * pelvis[:, 0] >= 0 if zone == "trunk" else np.full(len(v), zone == f"leg.{n}")
        out[on] += ((back("thigh:0", n) - pelvis) * w)[on]
    return out


def briefs_cut(b, x):
    """Плавки по точкам покоя x: больше нуля — под тканью. Расстояния в см."""
    H = b.height
    a, z = np.abs(x[:, 0]), x[:, 2]
    back = np.clip(0.5 - x[:, 1] / (0.05 * H), 0, 1)
    back = back * back * (3 - 2 * back)
    fem = b.sex == "f"
    hip = b.legs * H
    top = hip + (0.040 if fem else 0.050) * H - 0.008 * H * (1 - back) * np.exp(-((a / (0.07 * H)) ** 2))
    crotch = hip - 0.072 * H
    # Спереди вырез поднимается по паховой складке, сзади ткань накрывает ягодицу.
    front = crotch + 0.010 * H + (1.02 if fem else 0.66) * np.maximum(a - 0.016 * H, 0) ** 1.0
    rear = hip - 0.066 * H + (0.36 if fem else 0.16) * np.maximum(a - 0.012 * H, 0)
    low = np.minimum(front * (1 - back) + rear * back, hip + 0.014 * H)  # на боку остаётся полоса ткани
    return _smin(top - z, z - low, 0.008 * H)


def bra_cut(b, x):
    """Спортивный топ: лиф, широкие лямки, на спине борцовка."""
    H = b.height
    a, z = np.abs(x[:, 0]), x[:, 2]
    front = np.clip(x[:, 1] / (0.04 * H) + 0.5, 0, 1)
    front = front * front * (3 - 2 * front)
    low = z - 0.668 * H
    neck = 0.757 * H + 0.9 * np.maximum(a - 0.035 * H, 0) - z  # вырез
    strap = 0.0125 * H - np.abs(a - 0.061 * H)
    bust = np.maximum(neck, strap)
    arm = np.interp(z / H, (0.690, 0.715, 0.735, 0.755, 0.80), (0.104, 0.094, 0.083, 0.0755, 0.0735)) * H - a  # пройма
    return _smin(_smin(bust, arm, 0.008 * H), low, 0.004 * H)


@dataclass
class Fitted(Garment):
    """kind — покрой: tank, tee, long, crop (верх) или briefs, shorts, leggings (низ);
    ease — толщина ткани, см; length — свой низ штанины или рукава вместо стандартного;
    hold — насколько вещь держит тело (0 — просто лежит, 0.55 — спортивный топ), None — по покрою."""

    layer: int = 1
    kind: str = "tee"
    ease: float = 0.45
    length: float = None
    trim: str = None  # цвет канта; None — тон самой ткани
    hold: float = None

    def holds(self, region):
        low = self.kind in LEG
        end = (LEG if low else ARM)[self.kind] if self.length is None else self.length
        reach = {"таз": low, "бедро": low and np.clip(end / 0.7, 0, 1), "голень": low and np.clip(end - 1, 0, 1),
                 "грудь": not low, "живот": not low and self.kind not in ("crop", "bra"), "плечо": not low and np.clip((end or 0) / 0.6, 0, 1)}[region]  # fmt: skip
        return float(reach) * (HOLD[self.kind] if self.hold is None else self.hold)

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
        if self.kind in CUT:
            self._under(out, fig, sk, body)
            return out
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

        self._piece(out, fig, sk, body, "trunk", "body", ["torso", "yoke"], torso, taut=True)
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

    def _taut(self, sk, v, n, tri):
        """Натянуть ткань торса: поперёк — выпуклая обводка каждого среза, вниз — не круче своего падения.
        → (вершины, насколько отошла от тела, см)."""
        span, fall = SPAN[self.kind]
        hh = sk.build.head_h
        Rc, Rp = sk.R["chest"], sk.R["pelvis"]
        # Ось торса гнётся вместе с позвоночником: срезы идут поперёк тела, а не поперёк мира.
        lo, hi = sk.p["pelvis"], sk.p["neck"]
        up = (hi - lo) / np.linalg.norm(hi - lo)
        t = np.clip((v - lo) @ up / np.linalg.norm(hi - lo), 0, 1)
        k = t * t * (3 - 2 * t)
        mid = lo + np.outer(t, hi - lo) + (k * (1 - t) * 4 * 0.25)[:, None] * ((sk.p["chest"] - (lo + hi) / 2) - up * ((sk.p["chest"] - (lo + hi) / 2) @ up))
        right = Rp[:, 0] * (1 - k[:, None]) + Rc[:, 0] * k[:, None]
        right -= np.outer(right @ up, up)
        right /= np.linalg.norm(right, axis=1, keepdims=True)
        fwd = np.cross(up, right)
        q = v - mid
        x, y, z = np.einsum("ij,ij->i", q, right), np.einsum("ij,ij->i", q, fwd), (v - lo) @ up
        r, a = np.hypot(x, y), np.arctan2(y, x)
        na, dz = 96, 0.055 * hh
        z0 = z.min()
        nz = int((z.max() - z0) / dz) + 2
        # Радиус тела по сетке (угол, высота): наибольший в ячейке, пустые — по соседям.
        ia, iz = np.round((a + np.pi) / (2 * np.pi) * na).astype(int) % na, np.round((z - z0) / dz).astype(int)
        body = np.zeros((nz, na))
        np.maximum.at(body, (iz, ia), r)
        body = _soften(_fill(body))
        ang = (np.arange(na) / na) * 2 * np.pi - np.pi
        cs, sn = np.cos(ang), np.sin(ang)
        hull = np.array([_hull_radius(row, cs, sn) for row in body])
        cloth = body + span * (hull - body)
        for i in range(nz - 2, -1, -1):  # сверху вниз: под выступом ткань свисает
            cloth[i] = np.maximum(cloth[i], cloth[i + 1] - fall * dz)
        gap = np.maximum(cloth - body, 0)
        # У плеч и проймы ткань лежит на теле: там её держит шов.
        zs = z0 + np.arange(nz) * dz
        arm = min((sk.p[f"shoulder.{s}"] - lo) @ up for s in SIDES)
        gap *= np.clip((arm + 0.05 * hh - zs) / (0.35 * hh), 0, 1)[:, None]
        g = gap
        for _ in range(5):
            g = _soften(g)
        fa, fz = (a + np.pi) / (2 * np.pi) * na, (z - z0) / dz
        i0, j0 = np.floor(fz).astype(int).clip(0, nz - 2), np.floor(fa).astype(int)
        wz, wa = (fz - i0)[:, None], (fa - j0)[:, None]
        at = lambda i, j: g[i, j % na][:, None]  # noqa: E731
        d = ((at(i0, j0) * (1 - wa) + at(i0, j0 + 1) * wa) * (1 - wz) + (at(i0 + 1, j0) * (1 - wa) + at(i0 + 1, j0 + 1) * wa) * wz)[:, 0]
        # Внутренние складки сетки (подмышка) наружу не вытягиваются.
        out = (right * x[:, None] + fwd * y[:, None]) / np.maximum(r, 1e-6)[:, None]
        d = d * np.clip((np.einsum("ij,ij->i", n, out) + 0.15) / 0.5, 0, 1)
        return v + out * d[:, None], d

    def _pulls(self, sk, v, n):
        """Складки натяжения: ткань тянет от подмышки к самому выступающему месту груди, свисает с него
        вниз и собирается на талии, когда корпус гнётся или скручивается. → [(точки, нормали, сила)…]."""
        hh, h = sk.build.head_h, sk.build.height / 176
        Rc, Rp = sk.R["chest"], sk.R["pelvis"]
        soft = sk.life.soft if sk.life is not None else {}
        out = []

        def lay(a, b, sag, power):
            """Линия от a к b, положенная на ткань: точки берутся средним по соседям — не прыгают."""
            t = np.linspace(0, 1, 9)[:, None]
            P = a * (1 - t) + b * t + np.sin(np.pi * t) * sag
            Q, N = np.empty_like(P), np.empty_like(P)
            for i, q in enumerate(P):
                d = np.einsum("ij,ij->i", v - q, v - q)
                near = np.argpartition(d, min(40, len(d) - 1))[:40]
                w = np.exp(-(d[near] - d[near].min()) / (2 * (0.10 * hh) ** 2))
                w /= w.sum()
                Q[i], N[i] = w @ v[near], w @ n[near]
                Q[i] = q + N[i] * ((Q[i] - q) @ N[i]) / max(float(N[i] @ N[i]), 1e-6)
            if power > 0.04:
                out.append((Q, N / np.linalg.norm(N, axis=1, keepdims=True), min(float(power), 1.0)))

        fem = sk.build.sex == "f" and sk.build.grown > 0
        for s, sg in SIDES.items():
            tip = sk.p["chest"] + Rc @ (v3(sg * 8.2, 11.5 if fem else 10.0, -2.5 if fem else 1.5) * h) + soft.get(("грудь", s), 0)
            pit = sk.p[f"shoulder.{s}"] + Rc @ (v3(-sg * 2.5, 6.0, -9.0) * h)
            away = np.degrees(np.arccos(np.clip(Rc[:, 2] @ sk.R[f"shoulder.{s}"][:, 2], -1, 1)))
            pull = 0.30 + 0.5 * np.clip(away / 70, 0, 1)
            for k, drop in ((1.0, 0.0), (0.7, 2.6)):
                lay(pit - Rc[:, 2] * drop * h, pit * 0.35 + tip * 0.65 - Rc[:, 2] * (drop * 0.4 + 1.0) * h, -Rc[:, 2] * 0.8 * h, pull * k)
            if HOLD.get(self.kind, 0.3) < 0.2:  # свободное свисает; эластичное обтягивает и не складывается
                low = sk.p["pelvis"] + Rp @ (v3(sg * 10.5, 7.5, 11.0) * h)
                a = tip + Rc @ v3(sg * 0.8, 0, -4.5) * h
                lay(a, a * 0.12 + low * 0.88, Rc @ v3(-sg * 1.4, 0, 0) * h, 0.75 if fem else 0.4)
        # Талия: сторона, к которой наклонился, сминается поперёк, при скручивании — наискось.
        D = Rp.T @ Rc
        side, bend, turn = np.degrees(np.arctan2(D[0, 2], D[2, 2])), np.degrees(np.arctan2(D[1, 2], D[2, 2])), np.degrees(np.arctan2(D[1, 0], D[0, 0]))
        mid = sk.p["spine"] * 0.5 + sk.p["pelvis"] * 0.5
        R = sk.R["spine"]
        for s, sg in SIDES.items():
            crush = np.clip((sg * side - 3) / 14, 0, 1) + 0.6 * np.clip((bend - 8) / 25, 0, 1) + 0.5 * np.clip(abs(turn) / 22, 0, 1)
            for k, z in ((1.0, 4.5), (0.8, 0.5), (0.55, 8.5)):
                slope = 3.5 * np.clip(turn / 20, -1, 1) * sg
                lay(mid + R @ (v3(sg * 13.0, 3.0, z + 1.5 + slope) * h), mid + R @ (v3(sg * 3.5, 11.0, z - slope) * h), -R[:, 2] * 0.8 * h, 0.75 * crush * k)
        return out

    def _under(self, out, fig, sk, body):
        from .skinmap import rest

        cut, place = (briefs_cut, _place) if self.kind == "briefs" else (bra_cut, rest)
        parts = [("trunk", "seat" if self.kind == "briefs" else "body", ["torso"] if self.kind == "briefs" else ["torso", "yoke"])]
        parts += [(f"leg.{n}", f"leg.{n}", [f"leg.{n}.thigh"]) for n in SIDES] if self.kind == "briefs" else []
        for zone, part, ring_parts in parts:
            self._piece(out, fig, sk, body, zone, part, ring_parts, lambda v, z=zone: cut(sk.build, place(sk, z, v)), taut=self.kind == "bra")

    def _piece(self, out, fig, sk, body, zone, part, ring_parts, f, taut=False):
        base = Sheet(*body.skin(zone))
        v0, d = self._taut(sk, base.v, base.n, base.tri) if taut else (base.v, np.zeros(len(base.v)))
        v0, n0, form, lift = _iron(v0, base.n, base.tri, STIFF[self.kind])
        hollow = base.hollow * np.clip(1 - (d + lift) / 0.5, 0, 1)  # натянутая ткань складку тела не повторяет
        whole = Sheet(v0, n0, hollow, base.tri, form)
        level = f(v0)
        cut, edge = whole.cut(level)
        if cut.empty:
            return
        # У кромки ткань прижата к телу, дальше держится на свою толщину.
        v = cut.v + cut.form * self.ease
        sheet = Sheet(v, cut.n, cut.hollow * 0.45, cut.tri, cut.form)
        nm = fig.name
        # Поверх кожи своей зоны, но не поверх кисти, лежащей на бедре.
        limb = ("leg",) if self.kind in LEG or part.startswith("side") else ("arm", "leg")
        over = {f"{nm}.{x}": 0.8 for x in ("torso", "neck", *limb)}
        over.update({f"{nm}.{g.name}": 0.5 for g in fig.garments if g is not self and g.build_order() < self.build_order()})
        if part in ("seat", "body"):  # сшитые куски одной вещи: спор на стыке решает торс
            over[f"{nm}.{self.name}."] = 0.3
        s = self.surf(fig, part, [chain(rings(sk, p)) for p in ring_parts], streak=False, over=over,
                      group=f"{nm}.{self.name}", mesh=sheet, line_w=0.9 * fig.line_w)
        if taut:
            s.decor.append(_Pulls(self._pulls(sk, v, cut.n), self.mat))
        # Строчка чуть отступает от края: на самом краю половину линии съедает граница куска.
        line, edge = whole.cut(level - 0.14)
        s.decor.append(_Hem(line.v[edge] + line.form[edge] * self.ease, line.n[edge], self.trim or self.mat.deep, self.trim is not None))
        out.append(s)


class _Pulls:
    """Складки натяжения: мягкая тень с тонким гребнем, только на видимой стороне."""

    def __init__(self, lines, mat):
        self.lines, self.mat = lines, mat

    def __call__(self, leaf, p, cam, light):
        if getattr(p, "gbuf", None) is None:
            return
        (x0, y0, s, nx, ny), depth = p.gbuf
        for P, N, power in self.lines:
            face = np.einsum("ij,ij->i", N, cam.view_dir(P))
            uv, d, _ = cam.project(P)
            i = np.clip(np.rint((uv[:, 0] - x0) / s).astype(int), 0, nx - 1)
            j = np.clip(np.rint((uv[:, 1] - y0) / s).astype(int), 0, ny - 1)
            seen = (face < -0.12) & (np.abs(d - depth[j, i]) < 3.0)
            k = float(cam.scale_at(P.mean(axis=0)))
            for r in _open_runs(seen):
                if len(r) < 4:
                    continue
                q = uv[r]
                a = power * float(np.clip(-face[r].mean() / 0.5, 0, 1))
                for wide, col, op in ((3.4, self.mat.shade, 0.08), (2.5, self.mat.shade, 0.10), (1.7, self.mat.shade, 0.13), (1.0, self.mat.shade, 0.18)):
                    brush_line(leaf, q, col, float(np.clip(wide * k, 0.8, 40)), op * a, tin=0.35, tout=0.6)


def _iron(v, n, tri, times):
    """Ткань толще и жёстче кожи: ямки мельче её радиуса изгиба она перекрывает, а выступы оставляет.
    → (вершины, нормали для света, нормали формы для контура, на сколько приподнялась). Край сетки
    не двигается — там шов."""
    E = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    m = len(v)
    a, b = np.concatenate([E[:, 0], E[:, 1]]), np.concatenate([E[:, 1], E[:, 0]])
    deg = np.maximum(np.bincount(a, minlength=m), 1)[:, None]
    key = np.sort(E, 1) @ np.array([m, 1])
    u, cnt = np.unique(key, return_counts=True)
    rim = np.zeros(m, bool)
    lone = u[cnt == 1]
    rim[lone // m] = rim[lone % m] = True
    # Чем дальше от шва, тем свободнее: 0 на краю, 1 через шесть рядов сетки.
    free = np.where(rim, 0.0, 1.0)
    for _ in range(6):
        low = np.ones(m)
        np.minimum.at(low, a, free[b])
        free = np.minimum(free, low + 1 / 6)

    def mean(x):
        return np.stack([np.bincount(a, x[b, i], m) for i in range(3)], 1) / deg

    x = v
    for _ in range(times):
        x = x + (mean(x) - x) * (0.6 * free)[:, None]
    lift = np.einsum("ij,ij->i", x - v, n)
    lift = np.maximum(lift, -0.12)  # внутрь тела ткань не проходит
    for _ in range(3):
        lift = lift + (np.bincount(a, lift[b], m) / deg[:, 0] - lift) * 0.5 * free
    x = v + n * lift[:, None]
    for _ in range(3):  # и нить ложится ровно вдоль поверхности
        x = x + (mean(x) - x) * (0.4 * free)[:, None]
    N = np.zeros_like(v)
    A, B, C = (x[tri[:, i]] for i in range(3))
    face = np.cross(B - A, C - A)
    for i in range(3):
        for k in range(3):
            N[:, k] += np.bincount(tri[:, i], face[:, k], m)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    for _ in range(2):
        N = 0.5 * N + 0.5 * mean(N)
    G = N
    for _ in range(3 + times):  # свет ложится на ткань широко: мелкие пятна тени — это кожа, а не трикотаж
        N = 0.4 * N + 0.6 * mean(N)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    out = []
    for q in (N, G):
        q = n * (1 - free[:, None]) + q * free[:, None]
        out.append(q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9))
    return x, *out, np.maximum(lift, 0)


def _fill(g):
    """Пустые ячейки сетки (угол, высота) — по соседям вокруг оси, потом по высоте."""
    g = g.copy()
    na = g.shape[1]
    for i, row in enumerate(g):
        ok = np.flatnonzero(row > 0)
        if len(ok) > 2:
            g[i] = np.interp(np.arange(na), np.r_[ok - na, ok, ok + na], np.r_[row[ok], row[ok], row[ok]])
    full = np.flatnonzero((g > 0).all(1))
    for i in np.flatnonzero(~(g > 0).all(1)):
        g[i] = g[full[np.argmin(np.abs(full - i))]]
    return g


def _soften(g):
    """Лёгкое сглаживание по кругу и по высоте: у ткани нет рёбер в одну нитку."""
    g = 0.25 * np.roll(g, 1, 1) + 0.5 * g + 0.25 * np.roll(g, -1, 1)
    p = np.pad(g, ((1, 1), (0, 0)), mode="edge")
    return 0.25 * p[:-2] + 0.5 * g + 0.25 * p[2:]


def _hull_radius(row, cs, sn):
    """Радиус выпуклой обводки среза, заданного радиусами по кругу."""
    n = len(row)
    P = np.stack([row * cs, row * sn], 1)
    keep = [int(np.argmax(row))]
    start = keep[0]
    order = [(start + i) % n for i in range(1, n + 1)]
    for j in order:
        while len(keep) > 1:
            a, b, c = P[keep[-2]], P[keep[-1]], P[j]
            if (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) > 0:
                break
            keep.pop()
        keep.append(j)
    out = row.copy()
    for a, b in zip(keep, keep[1:]):
        m = (b - a) % n
        if m < 2:
            continue
        i = (a + np.arange(1, m)) % n
        A, B = P[a], P[b]
        e = B - A
        den = cs[i] * e[1] - sn[i] * e[0]
        out[i] = np.maximum(row[i], (A[0] * e[1] - A[1] * e[0]) / np.where(np.abs(den) < 1e-9, 1e-9, den))
    return out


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
