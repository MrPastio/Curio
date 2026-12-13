"""Тело: объёмы по скелету. Анатомия — таблицы колец (сечений) в системах суставов.

Почему так: если руки и ноги — трубы по экранным точкам, а торс — плоский многоугольник,
при повороте фигура разваливается. Здесь каждое кольцо привязано к суставу
(таз, поясница, грудь, плечо, локоть…) и едет вместе с ним; длины — из скелета, толщины — в «головах»
(высота головы hh), с поправками на пол и полноту. Одна и та же функция rings() даёт сечения и телу,
и одежде (с запасом ease), поэтому рукав всегда сидит по руке, а штанина — по ноге.

Части: torso, yoke (плечевой пояс), neck, arm.{r,l}.upper, arm.{r,l}.fore, leg.{r,l}.thigh,
leg.{r,l}.shin, foot.{r,l}; кисти — hand.py, голова — head.py.
Система сустава: у торса x — вправо, y — вперёд, z — вверх; у звеньев рук и ног кость идёт по −z,
x — наружу для правой стороны (у левой зеркально), y — вперёд.
"""

from dataclasses import dataclass, field

import numpy as np

from .geom import X, Y, Z, ortho_part, rot, unit, v3
from .rig import SIDES, Build, Rig, Skel
from .volume import Section, Surface

# ------------------------------------------------------------------ таблицы анатомии
# Торс: (сустав, центр (x, y, z) в hh от сустава, (полуширина, полутолщина) в hh).
TORSO = {
    "m": [
        ("pelvis", (0, -0.07, -0.40), (0.30, 0.24)),  # промежность
        ("pelvis", (0, -0.06, -0.26), (0.56, 0.38)),  # низ ягодиц
        ("pelvis", (0, -0.05, -0.10), (0.70, 0.43)),  # большие вертелы, ягодицы
        ("pelvis", (0, -0.01, 0.20), (0.68, 0.41)),  # гребни таза
        ("spine", (0, 0.00, 0.00), (0.61, 0.38)),  # талия
        ("chest", (0, 0.03, -0.42), (0.67, 0.43)),  # низ рёбер
        ("chest", (0, 0.05, 0.02), (0.74, 0.47)),  # грудь
        ("chest", (0, 0.02, 0.40), (0.75, 0.45)),  # уровень подмышек
        ("chest", (0, -0.01, 0.66), (0.70, 0.41)),  # под ключицами
        ("chest", (0, -0.04, 0.84), (0.50, 0.33)),  # верх плеч (дальше — плечевой пояс)
    ],
    "f": [
        ("pelvis", (0, -0.08, -0.40), (0.32, 0.25)),
        ("pelvis", (0, -0.07, -0.26), (0.62, 0.40)),
        ("pelvis", (0, -0.06, -0.10), (0.79, 0.46)),
        ("pelvis", (0, -0.02, 0.20), (0.72, 0.42)),
        ("spine", (0, 0.00, 0.02), (0.52, 0.35)),
        ("chest", (0, 0.02, -0.42), (0.58, 0.39)),
        ("chest", (0, 0.03, 0.02), (0.64, 0.41)),
        ("chest", (0, 0.01, 0.40), (0.67, 0.41)),
        ("chest", (0, -0.01, 0.66), (0.63, 0.38)),
        ("chest", (0, -0.04, 0.84), (0.45, 0.31)),
    ],
}
# Грудь у женской фигуры: центр в системе груди и полуоси (ширина, выступ, высота), hh.
BREAST = ((0.27, 0.33, -0.02), (0.2, 0.17, 0.19))
# Шея: (сустав, центр, (полуширина, полутолщина)).
NECK = [
    ("neck", (0, -0.03, -0.2), (0.29, 0.29)),
    ("neck", (0, -0.01, 0.04), (0.22, 0.24)),
    ("head", (0, -0.03, -0.2), (0.21, 0.23)),
]
# Звенья рук и ног: (t — доля длины кости, (x наружу, y вперёд) в hh, (полуширина x, полутолщина y)).
UPPER = [
    (-0.15, (0.03, -0.01), (0.1, 0.12)),  # купол дельты
    (-0.10, (0.05, -0.01), (0.20, 0.23)),  # верх дельты над суставом
    (0.08, (0.05, 0.00), (0.225, 0.245)),
    (0.34, (0.02, 0.01), (0.19, 0.21)),
    (0.62, (0.00, 0.02), (0.165, 0.19)),  # бицепс
    (0.88, (0.00, 0.00), (0.15, 0.16)),
    (1.03, (0.00, -0.01), (0.145, 0.145)),  # локоть
]
# Предплечье: ось ширины поворачивается от локтя (x) к запястью (ось большого пальца).
FORE = [
    (-0.04, (0.0, -0.01), (0.15, 0.145)),
    (0.16, (0.01, 0.01), (0.165, 0.15)),
    (0.45, (0.0, 0.0), (0.135, 0.115)),
    (0.76, (0.0, 0.0), (0.115, 0.085)),
    (0.97, (0.0, 0.0), (0.108, 0.073)),
    (1.05, (0.0, 0.0), (0.104, 0.07)),
]
THIGH = [
    (-0.12, (-0.02, -0.01), (0.30, 0.31)),
    (0.06, (0.03, 0.00), (0.345, 0.335)),
    (0.30, (0.01, 0.02), (0.32, 0.32)),
    (0.62, (0.00, 0.02), (0.26, 0.26)),
    (0.88, (0.00, 0.01), (0.20, 0.21)),
    (1.00, (0.00, 0.03), (0.19, 0.20)),  # колено, надколенник спереди
]
SHIN = [
    (-0.04, (0.0, 0.02), (0.185, 0.2)),
    (0.12, (0.0, -0.01), (0.18, 0.2)),
    (0.32, (0.0, -0.05), (0.19, 0.225)),  # икра
    (0.60, (0.0, -0.02), (0.15, 0.17)),
    (0.88, (0.0, 0.00), (0.11, 0.12)),
    (1.02, (0.0, 0.00), (0.11, 0.115)),
]
# Стопа: в системе лодыжки, ось — вперёд (+y). (y в длинах стопы F, z в высотах лодыжки a,
# полуширина в F, полувысота в a). Пальцы — в системе плюснефалангового сустава (toe).
FOOT = [
    (-0.21, -0.45, 0.105, 0.38),
    (-0.10, -0.30, 0.135, 0.62),
    (0.18, -0.48, 0.165, 0.52),
    (0.40, -0.66, 0.19, 0.33),
]
TOES = [(0.0, 0.0, 0.19, 0.3), (0.14, -0.05, 0.17, 0.23), (0.27, -0.09, 0.1, 0.14)]

PARTS_SIDE = ("arm.{n}.upper", "arm.{n}.fore", "leg.{n}.thigh", "leg.{n}.shin", "foot.{n}")


def girth_of(b: Build, part):
    """Множитель толщины: общая полнота, у пожилых — живот и бёдра, у детей — тоньше руки."""
    g = b.girth
    if part == "torso":
        return g
    if part.startswith(("arm", "neck")):
        return 1 + (g - 1) * 0.7
    return 1 + (g - 1) * 0.85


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
    """Сечения части тела в мире. ease — запас в см на каждую сторону (одежда поверх тела),
    scale — множитель толщины, belly — выпуклость живота в hh (пожилые, тулуп с поясом)."""
    b = sk.build
    hh = b.head_h
    gk = girth_of(b, part.split(".")[0] if not part.startswith(("arm", "leg", "foot")) else part) * scale

    def rr(r):
        return r * hh * gk + ease

    p, R = sk.p, sk.R
    out = []
    if part == "torso":
        for j, (jn, c, (w, d)) in enumerate(TORSO[b.sex]):
            c = list(c)
            if belly and jn in ("spine", "pelvis") and c[2] > -0.2:
                c[1] += belly * 0.6
                d = d + belly
            out.append(Ring(_sec(p[jn], R[jn], np.array(c) * hh, rr(w), rr(d)), part, j / (len(TORSO[b.sex]) - 1)))
        return out
    if part == "neck":
        for j, (jn, c, (w, d)) in enumerate(NECK):
            k = 0.88 if b.sex == "f" else 1.0
            out.append(Ring(_sec(p[jn], R[jn], np.array(c) * hh, rr(w * k), rr(d * k)), part, j / 2))
        return out
    if part == "yoke":
        return _yoke(sk, ease, gk)
    kind, n = part.split(".")[0], part.split(".")[1]
    s = SIDES[n]
    if kind == "arm":
        seg = part.split(".")[2]
        if seg == "upper":
            j, L = f"shoulder.{n}", sk.length(f"shoulder.{n}", f"elbow.{n}")
            for t, (x, y), (w, d) in UPPER:
                c = v3(s * x * hh, y * hh, -t * L)
                out.append(Ring(_sec(p[j], R[j], c, rr(w), rr(d)), part, t))
            return out
        j, L = f"elbow.{n}", sk.length(f"elbow.{n}", f"wrist.{n}")
        axis = unit(p[f"wrist.{n}"] - p[j])
        u_el = R[j] @ X
        u_wr = R[f"wrist.{n}"] @ Y  # ось большого пальца
        for t, (x, y), (w, d) in FORE:
            wgt = float(np.clip(t, 0, 1)) ** 1.5
            u = _slerp_axis(u_el, u_wr, axis, wgt)
            v = np.cross(axis, u)
            c = p[j] + axis * (t * L) + R[j] @ v3(s * x * hh, y * hh, 0)
            out.append(Ring(Section(c, u * rr(w), v * rr(d)), part, t))
        return out
    if kind == "leg":
        seg = part.split(".")[2]
        tab, j, j2 = (THIGH, f"hip.{n}", f"knee.{n}") if seg == "thigh" else (SHIN, f"knee.{n}", f"ankle.{n}")
        L = sk.length(j, j2)
        for t, (x, y), (w, d) in tab:
            c = v3(s * x * hh, y * hh, -t * L)
            out.append(Ring(_sec(p[j], R[j], c, rr(w), rr(d)), part, t))
        return out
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


def _yoke(sk, ease, gk):
    """Плечевой пояс: трапеция от плеча через основание шеи к другому плечу (дуга сечений)."""
    b = sk.build
    hh = b.head_h
    p, R = sk.p, sk.R
    up = R["chest"] @ Z
    fwd = R["chest"] @ Y
    neck_base = p["neck"] + up * (-0.12 * hh) + fwd * (-0.02 * hh)
    order = []
    for n, s in (("l", -1), ("r", 1)):
        sh = p[f"shoulder.{n}"] + up * (0.06 * hh) + fwd * (-0.02 * hh)
        mid = neck_base * 0.45 + sh * 0.55 + up * (0.04 * hh)
        order.append((s, sh, mid))
    seq = [
        (order[0][1], 0.22, 0.25),
        (order[0][2], 0.24, 0.3),
        (neck_base, 0.22, 0.31),
        (order[1][2], 0.24, 0.3),
        (order[1][1], 0.22, 0.25),
    ]
    # Концы — купола над дельтами: плечо круглое, а не обрубленное.
    # При добавлении левой пары индексы сдвигаются. Правый край всегда последний.
    for end, k in ((0, -1), (-1, 1)):
        c, ru, rv = seq[end]
        out_dir = unit(seq[end][0] - seq[end - k][0])
        caps = [(c + out_dir * 0.1 * hh - up * 0.03 * hh, ru * 0.75, rv * 0.8), (c + out_dir * 0.16 * hh - up * 0.06 * hh, ru * 0.35, rv * 0.4)]
        if k < 0:
            seq = caps[::-1] + seq
        else:
            seq = seq + caps
    out = []
    for i, (c, ru, rv) in enumerate(seq):
        a = seq[max(0, i - 1)][0]
        bb = seq[min(len(seq) - 1, i + 1)][0]
        ax = unit(bb - a)
        u = unit(ortho_part(up, ax))
        v = np.cross(ax, u)
        out.append(Ring(Section(c, u * (ru * hh * gk + ease), v * (rv * hh * gk + ease)), "yoke", i / (len(seq) - 1)))
    return out


def breasts(sk, ease=0.0, scale=1.0):
    """Две короткие цепочки-эллипсоида на груди (женская фигура)."""
    b = sk.build
    hh = b.head_h
    (x, y, z), (w, d, hgt) = BREAST
    out = []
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
        hl = self.hand_len or self.build.hand * self.build.height
        self.hands = {n: Hand(hl, n) for n in SIDES}

    def solve(self, pose):
        return self.rig.solve(pose)

    def hand_geo(self, sk, n, grip):
        return self.hands[n].solve(grip, sk.p[f"wrist.{n}"], sk.R[f"wrist.{n}"])

    def covered(self):
        out = set()
        for g in self.garments:
            out |= set(g.covers)
        return out

    def parts(self):
        out = ["torso", "yoke", "neck"]
        for n in SIDES:
            out += [x.format(n=n) for x in PARTS_SIDE]
        return out

    def body_surfaces(self, sk, geos):
        from .hand import hand_surfaces

        b, nm, m = sk.build, self.name, self.skin
        hh = b.head_h
        cov = self.covered()
        S = {}

        def add(part, chains, joins=(), **kw):
            if part in cov:
                return
            group = f"{nm}." + ".".join(part.split(".")[:2])  # рука целиком, нога целиком — один градиент
            S[part] = Surface(f"{nm}.{part}", chains, m, group, joins=tuple(joins), line_w=self.line_w,
                              streak=kw.pop("streak", True), **kw)

        p = sk.p
        tchains = [chain(rings(sk, "torso"))]
        if b.sex == "f":
            tchains += breasts(sk)
        tj = [(f"{nm}.neck", p["neck"], 0.3 * hh)]
        for n in SIDES:
            tj += [(f"{nm}.arm.{n}.upper", p[f"shoulder.{n}"], 0.3 * hh), (f"{nm}.leg.{n}.thigh", p[f"hip.{n}"], 0.38 * hh)]
        add("torso", tchains + [chain(rings(sk, "yoke"))], tj, streak=False)
        from .cloth import cut

        neck = rings(sk, "neck")
        if any(getattr(g, "collar", None) in ("stand", "turtle") for g in self.garments):
            # Край кожи спрятан внутри стойки даже при наклоне головы.
            neck = cut(neck, 1.0, 0.26)
        add("neck", [chain(neck)], [(f"{nm}.torso", p["neck"] - sk.R["chest"] @ Z * 0.12 * hh, 0.3 * hh),
                                    (f"{nm}.head", p["head"], 0.3 * hh)])
        # У манжеты оставляем небольшой нахлёст. Скрытая часть руки иначе
        # пробивается сквозь ткань на сгибе, особенно при взгляде вдоль кости.
        sleeve = max((getattr(g, "sleeve", 0.0) for g in self.garments), default=0.0)

        def bare_arm(part, covered):
            if part in cov:
                return []
            rs = rings(sk, part)
            # Кисть заходит под рукав. Избыток кожи со стороны предплечья
            # образует поперечную полосу поверх ладони у края манжеты.
            end = 1.0 if part.endswith(".fore") and covered >= 0.9 else rs[-1].t
            if covered > 0.15:
                rs = cut(rs, end, min(covered, 1.0) - 0.12)
            return [chain(rs)]

        for n in SIDES:
            add(f"arm.{n}.upper", bare_arm(f"arm.{n}.upper", sleeve),
                [(f"{nm}.torso", p[f"shoulder.{n}"], 0.3 * hh), (f"{nm}.arm.{n}.fore", p[f"elbow.{n}"], 0.17 * hh)])
            add(f"arm.{n}.fore", bare_arm(f"arm.{n}.fore", sleeve - 1),
                [(f"{nm}.arm.{n}.upper", p[f"elbow.{n}"], 0.17 * hh), (f"{nm}.hand.{n}.palm", p[f"wrist.{n}"], 0.14 * hh)])
            add(f"leg.{n}.thigh", [chain(rings(sk, f"leg.{n}.thigh"))],
                [(f"{nm}.torso", p[f"hip.{n}"], 0.38 * hh), (f"{nm}.leg.{n}.shin", p[f"knee.{n}"], 0.22 * hh)])
            add(f"leg.{n}.shin", [chain(rings(sk, f"leg.{n}.shin"))],
                [(f"{nm}.leg.{n}.thigh", p[f"knee.{n}"], 0.22 * hh), (f"{nm}.foot.{n}", p[f"ankle.{n}"], 0.14 * hh)])
            add(f"foot.{n}", [chain(rings(sk, f"foot.{n}"))], [(f"{nm}.leg.{n}.shin", p[f"ankle.{n}"], 0.14 * hh)], streak=False)
        out = list(S.values())
        for n in SIDES:
            if f"hand.{n}" in cov or geos.get(n) is None:
                continue
            wj = f"{nm}.arm.{n}.fore"
            for g in self.garments:
                if f"arm.{n}.fore" in g.covers and g.sleeve_join:
                    wj = f"{nm}.{g.name}.sleeve.{n}"
            out += hand_surfaces(geos[n], m, name=f"{nm}.hand.{n}", group=f"{nm}.hand.{n}",
                                 joins=((wj, p[f"wrist.{n}"], 0.14 * hh),))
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
        out += dress(self, sk, t=t, history=history, env=env)
        return out
