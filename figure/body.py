"""Фигура: открытая кожа, голова, кисти и одежда на одном скелете.

Кожа — сетка плоти (anatomy.py): мышцы от кости к кости, один кусок на торс, руку, ногу и стопу.
Одежде нужны не мышцы, а обхваты: rings() отдаёт сечения (кольца) в системах суставов — таз, поясница,
грудь, плечо, локоть. Мерки снимаются с той же плоти (anatomy.measures), поэтому вещь сидит на теле,
которое под ней нарисовано бы, и едет вместе с суставами в любой позе.

Части: torso, yoke (плечевой пояс), neck, arm.{r,l}.upper, arm.{r,l}.fore, leg.{r,l}.thigh,
leg.{r,l}.shin, foot.{r,l}; кисти — hand.py, голова — head.py.
Система сустава: у торса x — вправо, y — вперёд, z — вверх; у звеньев рук и ног кость идёт по −z,
x — наружу для правой стороны (у левой зеркально), y — вперёд.
"""

from dataclasses import dataclass, field

import numpy as np

from .geom import X, Y, Z, ortho_part, rot, unit, v3
from .rig import SIDES, Build, Rig, Skel
from .skin import Sheet
from .volume import Section, Surface

SKIN_BLUR = 0.03  # сглаживание тона кожи в высотах головы: мелкая сетка мышц не рябит тенью

# ------------------------------------------------------------------ где снимать мерки
# Сами обхваты меряет anatomy.measures по плоти; здесь — только на каких высотах.
# Торс: (сустав, высота от него в hh).
TORSO_AT = (
    ("pelvis", -0.40),  # промежность
    ("pelvis", -0.26),  # низ ягодиц
    ("pelvis", -0.10),  # большие вертелы, ягодицы
    ("pelvis", 0.20),  # гребни таза
    ("spine", 0.00),  # талия
    ("chest", -0.42),  # низ рёбер
    ("chest", 0.02),  # грудь
    ("chest", 0.36),  # уровень подмышек
    ("chest", 0.58),  # под ключицами
    ("chest", 0.74),  # верх плеч (дальше — плечевой пояс)
)
NECK_AT = (("neck", -0.10), ("neck", 0.10), ("head", -0.14))
# Звенья: (доля длины кости, сжатие купола на торце).
UPPER_AT = ((-0.15, 0.45), (-0.09, 0.88), (0.08, 1), (0.34, 1), (0.62, 1), (0.88, 1), (1.03, 1))
FORE_AT = ((-0.04, 1), (0.16, 1), (0.45, 1), (0.76, 1), (0.97, 1), (1.05, 0.97))
THIGH_AT = ((-0.12, 0.92), (0.06, 1), (0.30, 1), (0.62, 1), (0.88, 1), (1.00, 1))
SHIN_AT = ((-0.04, 1), (0.12, 1), (0.32, 1), (0.60, 1), (0.88, 1), (1.02, 1))
# Женская грудь: центр в системе груди и полуоси (ширина, выступ, высота), hh.
BREAST = ((0.33, 0.33, 0.12), (0.21, 0.19, 0.21))
# Стопа: в системе лодыжки, ось — вперёд (+y). (y в длинах стопы F, z в высотах лодыжки a,
# полуширина в F, полувысота в a). Пальцы — в системе плюснефалангового сустава (toe).
FOOT = [
    (-0.21, -0.45, 0.105, 0.38),
    (-0.10, -0.30, 0.135, 0.62),
    (0.18, -0.48, 0.165, 0.52),
    (0.40, -0.66, 0.19, 0.33),
]
TOES = [(0.0, 0.0, 0.19, 0.3), (0.14, -0.05, 0.17, 0.23), (0.27, -0.09, 0.1, 0.14)]


@dataclass
class Ring:
    """Кольцо в мире: сечение и откуда оно (часть, доля вдоль кости)."""

    sec: Section
    part: str
    t: float


def _sec(p, R, c, rx_, ry_, ax_u=X, ax_v=Y):
    c3 = p + R @ v3(c)
    return Section(c3, R @ v3(ax_u) * rx_, R @ v3(ax_v) * ry_)


def _slerp_axis(a, b, axis, w):
    """Повернуть вектор a к b вокруг оси axis на долю w (оба перпендикулярны оси)."""
    a = unit(ortho_part(a, axis))
    b = unit(ortho_part(b, axis))
    ang = np.arctan2(np.dot(np.cross(a, b), axis), np.dot(a, b))
    return rot(axis, ang * w) @ a


def rings(sk: Skel, part: str, ease=0.0, scale=1.0, belly=0.0):
    """Обхваты части тела в мире: по ним сидит одежда. ease — запас в см на каждую сторону,
    scale — множитель толщины, belly — выпуклость живота в hh (пожилые, тулуп с поясом)."""
    from .anatomy import measures

    b = sk.build
    hh = b.head_h
    M = measures(b)

    def rr(r):
        return r * scale + ease

    p, R = sk.p, sk.R
    out = []
    if part in ("torso", "neck"):
        rows = M[part]
        for j, (jn, c, w, d) in enumerate(rows):
            c = np.array(c)
            if belly and jn in ("spine", "pelvis") and TORSO_AT[j][1] > -0.2:
                c[1] += belly * 0.6 * hh
                d = d + belly * hh
            out.append(Ring(_sec(p[jn], R[jn], c, rr(w), rr(d)), part, j / (len(rows) - 1)))
        return out
    if part == "yoke":
        return _yoke(sk, M["yoke"], ease, scale)
    kind, n = part.split(".")[0], part.split(".")[1]
    s = SIDES[n]
    if kind == "arm":
        seg = part.split(".")[2]
        if seg == "upper":
            j, L = f"shoulder.{n}", sk.length(f"shoulder.{n}", f"elbow.{n}")
            for t, (x, y), w, d in M["arm.upper"]:
                out.append(Ring(_sec(p[j], R[j], v3(s * x, y, -t * L), rr(w), rr(d)), part, t))
            return out
        j, L = f"elbow.{n}", sk.length(f"elbow.{n}", f"wrist.{n}")
        axis = unit(p[f"wrist.{n}"] - p[j])
        u_el = R[j] @ X
        u_wr = R[f"wrist.{n}"] @ Y  # ось большого пальца
        for t, (x, y), w, d in M["arm.fore"]:
            wgt = float(np.clip(t, 0, 1)) ** 1.5
            u = _slerp_axis(u_el, u_wr, axis, wgt)
            v = np.cross(axis, u)
            c = p[j] + axis * (t * L) + R[j] @ v3(s * x, y, 0)
            out.append(Ring(Section(c, u * rr(w), v * rr(d)), part, t))
        return out
    if kind == "leg":
        seg = part.split(".")[2]
        j, j2 = (f"hip.{n}", f"knee.{n}") if seg == "thigh" else (f"knee.{n}", f"ankle.{n}")
        L = sk.length(j, j2)
        for t, (x, y), w, d in M[f"leg.{seg}"]:
            out.append(Ring(_sec(p[j], R[j], v3(s * x, y, -t * L), rr(w), rr(d)), part, t))
        return out
    gk = 1 + (b.girth - 1) * 0.85
    if kind == "foot":
        F = b.foot * b.height
        a = 0.039 * b.height  # высота лодыжки, как в rig.rest_positions
        j = f"ankle.{n}"
        for y, z, w, hgt in FOOT:
            c = v3(0, y * F, z * a)
            out.append(Ring(_sec(p[j], R[j], c, w * F * gk + ease, hgt * a * gk + ease, X, Z), part, y))
        jt = f"toe.{n}"
        for y, z, w, hgt in TOES:
            c = v3(0, y * F, z * a)
            out.append(Ring(_sec(p[jt], R[jt], c, w * F * gk + ease, hgt * a * gk + ease, X, Z), part, 0.5 + y))
        return out
    raise KeyError(part)


def _yoke(sk, stations, ease, scale):
    """Плечевой пояс: скат от шеи к плечам дугой сечений. stations — у шеи, посередине, над
    плечевым суставом: (высота верха, центр по глубине, полуглубина) в позе стоя."""
    b = sk.build
    hh = b.head_h
    p, R = sk.p, sk.R
    up = R["chest"] @ Z
    fwd = R["chest"] @ Y
    side = R["chest"] @ X
    rest = Rig(b).rest
    r = 0.20 * hh  # полувысота сечения
    (z0, y0, d0), (z1, y1, d1), (z2, y2, d2) = stations
    base = p["neck"] + up * (z0 - r - rest["neck"][2]) + fwd * (y0 - rest["neck"][1])
    seq = [(base, r, d0)]
    for n, s in (("l", -1), ("r", 1)):
        S = p[f"shoulder.{n}"]
        rs = rest[f"shoulder.{n}"]
        end = S + up * (z2 - r - rs[2]) + fwd * (y2 - rs[1])
        # Середина ската едет наполовину за плечом: поднятая рука тянет её вверх.
        flat = p["neck"] + side * (s * abs(rs[0]) * 0.5) + up * (z1 - r - rest["neck"][2]) + fwd * (y1 - rest["neck"][1])
        shift = end - (p["neck"] + side * rs[0] + up * (z2 - r - rest["neck"][2]) + fwd * (y2 - rest["neck"][1]))
        mid = flat + shift * 0.5
        out = unit(end - mid)
        # Концы — купола над дельтами: плечо круглое, а не обрубленное.
        run = [(mid, r, d1), (end, r * 0.95, d2), (end + out * 0.10 * hh - up * 0.035 * hh, r * 0.72, d2 * 0.8),
               (end + out * 0.16 * hh - up * 0.07 * hh, r * 0.34, d2 * 0.4)]
        seq = run[::-1] + seq if s < 0 else seq + run
    out = []
    for i, (c, ru, rv) in enumerate(seq):
        a = seq[max(0, i - 1)][0]
        bb = seq[min(len(seq) - 1, i + 1)][0]
        ax = unit(bb - a)
        u = unit(ortho_part(up, ax))
        v = np.cross(ax, u)
        out.append(Ring(Section(c, u * (ru * scale + ease), v * (rv * scale + ease)), "yoke", i / (len(seq) - 1)))
    return out


def breasts(sk, ease=0.0, scale=1.0):
    """Две короткие цепочки-эллипсоида на груди (взрослая женская фигура)."""
    b = sk.build
    if b.sex != "f" or b.grown == 0:
        return []
    hh = b.head_h
    (x, y, z), (w, d, hgt) = BREAST
    out = []
    scale = scale * b.grown * (0.86 + 0.3 * b.fat)
    for s in (1, -1):
        c = sk.point("chest", v3(s * x, y - d * 0.6, z) * hh)
        fw = sk.R["chest"] @ Y
        u = sk.R["chest"] @ X
        ch = []
        for t, k in ((-0.9, 0.55), (-0.3, 0.98), (0.35, 0.85), (0.85, 0.45)):
            cc = c + fw * (t * d * hh)
            ch.append(Section(cc, u * (w * hh * k * scale + ease), sk.R["chest"] @ Z * (hgt * hh * k * scale + ease)))
        out.append(ch)
    return out


def bone_t(sk, v, a, mid, b):
    """Доля вдоль двух костей: 0…1 — первая, 1…2 — вторая; граница — по биссектрисе сустава."""
    d1, d2 = sk.p[mid] - sk.p[a], sk.p[b] - sk.p[mid]
    t1 = (v - sk.p[a]) @ d1 / (d1 @ d1)
    t2 = (v - sk.p[mid]) @ d2 / (d2 @ d2)
    far = (v - sk.p[mid]) @ (unit(d1) + unit(d2)) > 0
    return np.where(far, 1 + np.maximum(t2, 0), np.minimum(t1, 1))


def _between(t, lo, hi):
    return (t >= lo) & (t <= hi)


DENSE = 3  # промежуточных сечений между кольцами таблиц: силуэт — кривая, а не ломаная


def chain(rs, per=DENSE):
    from .volume import densify

    return densify([r.sec for r in rs], per)


# ------------------------------------------------------------------ фигура
@dataclass
class Figure:
    """Персонаж: телосложение, кожа, голова, одежда. surfaces(skel, grips) → поверхности кадра.

    Тело рисуется только там, где его не закрывает одежда целиком (covers у одежды): под тулупом
    торса нет вовсе — нечему просвечивать и проваливаться сквозь ткань.
    """

    build: Build
    skin: object
    name: str = "fig"
    head: object = None  # head.HeadStyle или None — без головы (вставляется своей карточкой)
    garments: list = field(default_factory=list)
    hand_len: float = None
    line_w: float = 1.0

    def __post_init__(self):
        from .hand import Hand

        self.rig = Rig(self.build)
        self.rig.wear = self.garments
        hl = self.hand_len or self.build.hand * self.build.height
        wrist = (1.0, 1.0)
        if self.build.form:  # у готовых форм предплечье своё: кисть подхватывает его размер
            from .anatomy import measures

            t, _, w, d = measures(self.build)["arm.fore"][-2]
            q = Hand(hl).q
            wrist = tuple(float(np.clip(a / (b * q), 0.9, 1.45)) for a, b in ((w, 2.54), (d, 1.58)))
        self.hands = {n: Hand(hl, n, wrist) for n in SIDES}

    def solve(self, pose):
        return self.rig.solve(pose)

    def hand_geo(self, sk, n, grip):
        return self.hands[n].solve(grip, sk.p[f"wrist.{n}"], sk.R[f"wrist.{n}"])

    def covered(self):
        out = set()
        for g in self.garments:
            out |= set(g.covers)
        return out

    def body_surfaces(self, sk, geos):
        """Открытая кожа: по одной сетке на торс, руку, ногу и стопу. Под одеждой кожи нет —
        нечему просвечивать и проваливаться сквозь ткань."""
        from . import anatomy
        from .cloth import cut
        from .hand import hand_surfaces

        b, nm, m = sk.build, self.name, self.skin
        hh = b.head_h
        cov = self.covered()
        flesh = anatomy.body_of(sk)
        sleeve = max((getattr(g, "sleeve", 0.0) for g in self.garments), default=0.0)
        # Стойка воротника держит край кожи внутри даже при наклоне головы.
        tall = any(getattr(g, "collar", None) in ("stand", "turtle") for g in self.garments)
        out = []

        def add(part, zone, sheet, ring_sets, **kw):
            if not sheet.empty:
                out.append(Surface(f"{nm}.{part}", ring_sets, m, f"{nm}.body", line_w=self.line_w, streak=False,
                                   shade_blur=SKIN_BLUR * hh, mesh=sheet, tags={"zone": zone}, **kw))
            return f"{nm}.{part}"

        def sheet(zone, mask=None):
            q = Sheet(*flesh.skin(zone))
            return q if mask is None else q.keep(mask(q.v))

        up = sk.R["chest"] @ Z
        neck_ring = rings(sk, "neck")
        if "torso" not in cov:
            chains = [chain(rings(sk, "torso")), chain(rings(sk, "yoke"))]
            add("torso", "trunk", sheet("trunk"), chains, over={f"{nm}.arm": 0.3, f"{nm}.leg": 0.3})
        elif "neck" not in cov:
            lo = 0.06 if tall else -0.2

            def on_neck(v):
                q = v - sk.p["neck"]
                h = q @ up
                return (h > lo * hh) & (np.linalg.norm(q - np.outer(h, up), axis=1) < 0.36 * hh)

            ring_cut = cut(neck_ring, 1.0, 0.26) if tall else neck_ring
            add("neck", "trunk", sheet("trunk", on_neck), [chain(ring_cut)])
        wrist = {}
        for n in SIDES:
            U, F_ = f"arm.{n}.upper", f"arm.{n}.fore"
            wrist[n] = f"{nm}.arm.{n}"
            if not {U, F_} <= cov:
                # У манжеты кожа заходит под рукав: иначе на сгибе виден просвет.
                lo = max(sleeve, 1.0 if U in cov else 0.0) - 0.12 if sleeve > 0.15 or U in cov else -9.0
                hi = 1.0 if F_ in cov else 9.0
                q = sheet(f"arm.{n}", lambda v, n=n, lo=lo, hi=hi: _between(
                    bone_t(sk, v, f"shoulder.{n}", f"elbow.{n}", f"wrist.{n}"), lo, hi))
                chains = []
                for part, a in ((U, 0.0), (F_, 1.0)):
                    if part not in cov:
                        rs = rings(sk, part)
                        chains.append(chain(cut(rs, 1.0, lo - a) if lo - a > rs[0].t else rs))
                name = f"arm.{n}" if len(chains) == 2 else (F_ if U in cov else U)
                wrist[n] = add(name, f"arm.{n}", q, chains, over={f"{nm}.leg": 0.1})
            T, S_ = f"leg.{n}.thigh", f"leg.{n}.shin"
            if not {T, S_} <= cov:
                lo, hi = 0.94 if T in cov else -9.0, 1.06 if S_ in cov else 9.0
                q = sheet(f"leg.{n}", lambda v, n=n, lo=lo, hi=hi: _between(
                    bone_t(sk, v, f"hip.{n}", f"knee.{n}", f"ankle.{n}"), lo, hi))
                chains = [chain(rings(sk, x)) for x in (T, S_) if x not in cov]
                add(f"leg.{n}" if len(chains) == 2 else (S_ if T in cov else T), f"leg.{n}", q, chains, over={f"{nm}.foot": 0.3})
            if f"foot.{n}" not in cov:
                add(f"foot.{n}", f"foot.{n}", sheet(f"foot.{n}"), [chain(rings(sk, f"foot.{n}"))])
        for n in SIDES:
            if f"hand.{n}" in cov or geos.get(n) is None:
                continue
            wj = wrist[n]
            for g in self.garments:
                if f"arm.{n}.fore" in g.covers and g.sleeve_join:
                    wj = f"{nm}.{g.name}.sleeve.{n}"
            out += hand_surfaces(geos[n], m, name=f"{nm}.hand.{n}", group=f"{nm}.hand.{n}",
                                 joins=((wj, sk.p[f"wrist.{n}"], 0.14 * hh),))
        return out

    def surfaces(self, sk, grips=None, t=0.0, history=None, env=()):
        """Все поверхности фигуры в позе sk. grips: 'r'/'l' → hand.Grip или готовый HandGeo.
        t — время, history — позы во времени (fabric.History или функция t → Skel): инерция подола,
        фартука, концов платка; env — предметы с sdf, сквозь которые ткань не проходит."""
        from .hand import HandGeo, relaxed

        grips = grips or {}
        geos = {}
        for n in SIDES:
            g = grips.get(n, relaxed())
            geos[n] = g if isinstance(g, HandGeo) else self.hand_geo(sk, n, g)
        out = self.body_surfaces(sk, geos)
        cov = self.covered()
        if self.head is not None and "head" not in cov:
            # Платок прячет волосы и уши, шапка-ушанка — уши: их просто нет в кадре.
            out += [s for s in self.head.surfaces(sk, self) if s.name[len(self.name) + 1:] not in cov]
        from .cloth import dress

        # Кисти уже решены: перчатки (cloth.Gloves) шьются по тем же фалангам.
        self.last_geos = geos
        for s in out:  # кожа знает, чья она: кровь, пот и родинки берутся по телу
            s.tags.setdefault("sk", sk)
        out += dress(self, sk, t=t, history=history, env=env)
        return out
