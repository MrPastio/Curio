"""Кисть: пясть, пять пальцев по три фаланги, хват предмета закрытием пальцев до касания.

Почему так: в сценах 2–3 кисть была пятном с четырьмя одинаковыми прямоугольниками — без фаланг,
без сужения, без большого пальца с его особой осью; предмет она не обхватывала, а лежала сверху.
Здесь кисть построена по анатомии взрослого (длины фаланг, дуга пястных костей, «каскад» пальцев,
схождение пальцев к ладьевидной кости при сгибании), а хват ищется как у человека: кисть ставится
ладонью к предмету, потом каждый палец сгибается сустав за суставом, пока не коснётся поверхности.

Система кисти (для правой; левая — зеркало по x), начало — центр лучезапястного сустава:
  −z — к пальцам, −x — ладонь (ладонная сторона), +x — тыл, +y — к большому пальцу.
В покое (рука висит) это совпадает с миром: ладонь правой руки смотрит на бедро (−x).
Размеры даны для кисти 18,5 см и масштабируются по длине кисти.
"""

from dataclasses import dataclass, field, replace
from itertools import pairwise
from math import radians

import numpy as np

from .geom import X, Y, Z, ortho_part, rot, unit, v3
from .volume import Section, Surface, section

REF = 18.5
FINGERS = ("index", "middle", "ring", "pinky")

# Головки пястных костей (костяшки): дуга — средняя дальше всех и выше к тылу.
MCP = {
    "index": (0.35, 3.0, -9.0),
    "middle": (0.62, 1.0, -9.4),
    "ring": (0.38, -1.0, -9.0),
    "pinky": (-0.1, -2.8, -8.1),
}
# Основания пястных костей у запястья.
CMC = {
    "index": (0.3, 1.55, -2.5),
    "middle": (0.5, 0.45, -2.6),
    "ring": (0.4, -0.7, -2.5),
    "pinky": (0.1, -1.75, -2.3),
}
# Фаланги: основная, средняя, ногтевая (с подушечкой), см.
PHAL = {
    "index": (4.1, 2.4, 2.15),
    "middle": (4.5, 2.8, 2.25),
    "ring": (4.25, 2.65, 2.2),
    "pinky": (3.4, 1.95, 1.95),
}
# Полуширина пальца у основания, у среднего сустава, у ногтевого, у кончика.
WIDTH = {
    "index": (0.99, 0.9, 0.8, 0.72),
    "middle": (1.01, 0.93, 0.82, 0.74),
    "ring": (0.94, 0.86, 0.77, 0.7),
    "pinky": (0.82, 0.75, 0.67, 0.6),
}
THICK = 0.84  # толщина пальца к ширине
SPREAD0 = {"index": 5.0, "middle": 0.0, "ring": -4.5, "pinky": -11.0}
# Схождение: при сгибании кончики идут к основанию большого пальца.
CONVERGE = {"index": -3.0, "middle": 3.0, "ring": 8.0, "pinky": 14.0}

THUMB_CMC = (-0.7, 1.85, -1.45)
THUMB_L = (4.3, 3.05, 2.55)
THUMB_W = (1.5, 1.12, 1.04, 0.98, 0.82)

LIMITS = {
    "mcp": (-25, 95),
    "pip": (-5, 110),
    "dip": (-12, 85),
    "spread": (-25, 25),
    "t_spread": (-5, 75),
    "t_lift": (-10, 80),
    "t_twist": (0, 110),
    "t_mcp": (-15, 65),
    "t_ip": (-20, 85),
}

PALM_C = (-1.55, 0.6, -5.6)  # центр ладонной поверхности (для касания)


@dataclass
class Grip:
    """Поза кисти. fingers: имя → (mcp, pip, dip, spread) в градусах (сгиб к ладони +,
    spread — к большому пальцу +). thumb: (spread, lift, twist, mcp, ip):
    spread — отведение в плоскости ладони, lift — от ладони вперёд, twist — оппозиция
    (подушечка поворачивается к пальцам), mcp/ip — сгибы фаланг."""

    fingers: dict = field(default_factory=dict)
    thumb: tuple = (38.0, 28.0, 55.0, 8.0, 8.0)

    # Доворот подушечки вокруг продольной оси пальца, в градусах.
    roll: dict = field(default_factory=dict)

    def f(self, name):
        return self.fingers.get(name, (0.0, 0.0, 0.0, 0.0))

    def copy(self):
        return Grip(dict(self.fingers), tuple(self.thumb), dict(self.roll))


def mix_grip(a: Grip, b: Grip, t: float) -> Grip:
    out = {}
    for n in FINGERS:
        fa, fb = np.array(a.f(n), float), np.array(b.f(n), float)
        out[n] = tuple(fa * (1 - t) + fb * t)
    th = tuple(np.array(a.thumb, float) * (1 - t) + np.array(b.thumb, float) * t)
    roll = {n: (1 - t) * a.roll.get(n, 0) + t * b.roll.get(n, 0) for n in a.roll.keys() | b.roll.keys()}
    return Grip(out, th, roll)


def curl(c, cascade=0.35, spread=1.0, thumb=None):
    """Общий сгиб c (0 — прямая, 1 — кулак) с «каскадом»: мизинец сгибается раньше указательного."""
    out = {}
    c = float(np.clip(c, 0, 1))
    for i, n in enumerate(FINGERS):
        # Каскад меняет скорость, но все пальцы заканчивают движение в пределах суставов.
        k = np.clip(c + cascade * (i - 1) * c * (1 - c), 0, 1)
        sp = SPREAD0[n] * (spread * (1 - k) - 1)
        out[n] = ((83 + 2 * i) * k, 107 * k ** 0.85, 70 * k ** 0.9, sp)
    # В кулаке подушечка ложится поперёк указательного и среднего пальцев.
    th = thumb if thumb is not None else (38 - 23 * c, 28 + 12 * c, 55 + 49 * c, 10 + 22 * c, 8 + 23 * c)
    return Grip(out, th)


def relaxed():
    """Кисть в покое: пальцы слегка согнуты, мизинец сильнее (каскад), большой отведён."""
    return Grip(
        {
            "index": (14, 20, 9, 0),
            "middle": (19, 27, 13, 0),
            "ring": (24, 33, 16, 0),
            "pinky": (29, 38, 19, 0),
        },
        (34, 26, 56, 10, 7),
    )


def flat(spread=0.0):
    return Grip({n: (0, 2, 0, spread * (1 if n == "index" else -1 if n == "pinky" else 0)) for n in FINGERS}, (44, 8, 28, 2, 0))


def fan():
    # Небольшой веер по дуге. Мизинец чуть опущен, указательный распрямляется первым.
    return Grip(
        {"index": (-5, 5, -3, 10), "middle": (-3, 6, -2, 1),
         "ring": (0, 8, 2, -6), "pinky": (5, 10, 4, -12)},
        (51, 15, 42, 8, -8),
    )


def fist():
    return curl(1.0)


def point():
    g = fist()
    g.fingers["index"] = (-3, 5, 1, 2)
    return g


def cup():
    """Пригоршня / ладонь, предлагающая подарок: всё чуть согнуто, большой приподнят."""
    return Grip({"index": (10, 18, 8, 3), "middle": (14, 22, 10, 0), "ring": (17, 25, 12, -3), "pinky": (22, 28, 14, -7)}, (40, 30, 48, 6, 4))


def pinch():
    """Щипок подушечками. Положение рассчитано в системе кисти и масштабируется вместе с ней."""
    g = relaxed()
    g.fingers["index"] = (43.296, 71.623, 54.38, -10.582)
    g.fingers["middle"] = (17, 26, 13, -4)
    g.fingers["ring"] = (22, 32, 16, 1)
    g.fingers["pinky"] = (26, 36, 18, 3)
    g.thumb = (10.449, 20.139, 75.049, 0.74, -18.5)
    g.roll = {"thumb": 34.296, "index": 35.145}
    return g


PRESETS = {"relaxed": relaxed, "flat": flat, "fan": fan, "fist": fist, "point": point, "cup": cup, "pinch": pinch}


def toward(d, n, ang):
    """Повернуть пару (d, n) вокруг оси d×n на ang градусов (d уходит к n)."""
    a = radians(ang)
    c, s = np.cos(a), np.sin(a)
    return d * c + n * s, n * c - d * s


@dataclass
class Phalanx:
    a: np.ndarray  # начало (сустав)
    b: np.ndarray  # конец
    d: np.ndarray  # направление
    n: np.ndarray  # ладонная нормаль фаланги
    r0: float
    r1: float


@dataclass
class HandGeo:
    """Решённая кисть в мире."""

    side: str
    q: float
    wrist: np.ndarray
    R: np.ndarray  # мировой поворот системы кисти (с учётом зеркала — см. to_world)
    fingers: dict  # имя → [Phalanx ×3]
    thumb: list  # [пясть, основная, ногтевая]
    grip: Grip
    notes: list

    def to_world(self, q):
        q = np.asarray(q, float) * self.q
        q = q * np.array([1.0 if self.side == "r" else -1.0, 1.0, 1.0])
        return self.wrist + self.R @ q

    def dir_world(self, d):
        d = np.asarray(d, float) * np.array([1.0 if self.side == "r" else -1.0, 1.0, 1.0])
        return self.R @ d

    @property
    def palm_normal(self):
        return unit(self.dir_world(-X))

    @property
    def finger_dir(self):
        return unit(self.dir_world(-Z))

    @property
    def palm_center(self):
        return self.to_world(PALM_C)

    def tip(self, name):
        if name == "thumb":
            return self.thumb[-1].b
        return self.fingers[name][-1].b

    def pad(self, name):
        """Точка подушечки (ладонная сторона ногтевой фаланги)."""
        ph = self.thumb[-1] if name == "thumb" else self.fingers[name][-1]
        return _on_finger(ph, 0.6, 0, side=-1, tip=True)


class Hand:
    """Кисть персонажа длиной length см. side — 'r' или 'l'."""

    def __init__(self, length=18.5, side="r"):
        self.length = length
        self.side = side
        self.q = length / REF
        self.m = np.array([1.0 if side == "r" else -1.0, 1.0, 1.0])

    # ---------- прямая кинематика в системе кисти (правой), затем в мир
    def _finger_local(self, name, mcp, pip, dip, spread):
        base = v3(MCP[name])
        d = v3(0, 0, -1)
        n = v3(-1, 0, 0)
        # Разведение — вокруг ладонной нормали, к большому пальцу (+y).
        sp = SPREAD0[name] + spread
        d = rot(n, radians(-sp)) @ d
        d = unit(d)
        # Ось сгиба наклонена: при сгибании палец сходится к основанию большого.
        conv = CONVERGE[name] * min(1.0, max(0.0, mcp) / 90.0)
        n = rot(d, radians(conv)) @ n
        out = []
        p = base.copy()
        L = PHAL[name]
        W = WIDTH[name]
        for j, ang in enumerate((mcp, pip, dip)):
            d, n = toward(d, n, ang)
            q = p + d * L[j]
            out.append((p.copy(), q.copy(), d.copy(), n.copy(), W[j], W[j + 1]))
            p = q
        return out

    def _thumb_local(self, spread, lift, twist, mcp, ip):
        base = v3(THUMB_CMC)
        d = v3(0, 0, -1)
        d = rot(X, radians(spread)) @ d  # к большому пальцу (+y) в плоскости ладони
        palm = v3(-1, 0, 0)
        ax = np.cross(d, palm)
        d = rot(ax, radians(lift)) @ d  # от ладони вперёд
        d = unit(d)
        n0 = unit(ortho_part(palm, d))
        ul = unit(ortho_part(v3(0, -1, 0), d), fallback=n0)
        sgn = 1.0 if np.dot(np.cross(n0, ul), d) >= 0 else -1.0
        n = rot(d, radians(sgn * twist)) @ n0
        L = THUMB_L
        W = THUMB_W
        out = []
        p = base.copy()
        for j, ang in enumerate((0.0, mcp, ip)):
            if j:
                d, n = toward(d, n, ang)
            q = p + d * L[j]
            out.append((p.copy(), q.copy(), d.copy(), n.copy(), W[j + 1] if j else W[0], W[j + 2] if j < 2 else W[4]))
            p = q
        return out

    def solve(self, grip: Grip, wrist, R) -> HandGeo:
        notes = []
        geo = HandGeo(self.side, self.q, v3(wrist), np.asarray(R, float), {}, [], grip, notes)

        def world(seg):
            a, b, d, n, r0, r1 = seg
            return Phalanx(geo.to_world(a), geo.to_world(b), unit(geo.dir_world(d)), unit(geo.dir_world(n)), r0 * self.q, r1 * self.q)

        for name in FINGERS:
            mcp, pip, dip, sp = grip.f(name)
            for k, (lo, hi) in (("mcp", LIMITS["mcp"]), ("pip", LIMITS["pip"]), ("dip", LIMITS["dip"])):
                v = {"mcp": mcp, "pip": pip, "dip": dip}[k]
                if not lo - 0.5 <= v <= hi + 0.5:
                    notes.append(("finger_limit", self.side, name, k, round(v, 1)))
            geo.fingers[name] = [world(s) for s in self._finger_local(name, mcp, pip, dip, sp)]
        ts = grip.thumb
        for k, v in zip(("t_spread", "t_lift", "t_twist", "t_mcp", "t_ip"), ts):
            lo, hi = LIMITS[k]
            if not lo - 0.5 <= v <= hi + 0.5:
                notes.append(("thumb_limit", self.side, k, round(v, 1)))
        geo.thumb = [world(s) for s in self._thumb_local(*ts)]
        for name, angle in grip.roll.items():
            chain = geo.thumb if name == "thumb" else geo.fingers[name]
            for i, ph in enumerate(chain, 1):
                ph.n = rot(ph.d, radians(angle * self.m[0] * i / len(chain))) @ ph.n
        return geo

    # ---------- постановка ладони на предмет
    def palm_on(self, point, normal, finger_dir, contact=PALM_C):
        """Мировые (запястье, поворот), при которых точка contact кисти лежит в point,
        ладонь смотрит в поверхность (против normal), пальцы — вдоль finger_dir."""
        n = unit(normal)
        f = unit(ortho_part(v3(finger_dir), n))
        z = -f
        x = n if self.side == "r" else -n
        R = np.column_stack([x, np.cross(z, x), z])
        c = v3(contact) * self.q * self.m
        return v3(point) - R @ c, R

    # ---------- хват: сгибать, пока не коснётся
    def grasp(self, grip: Grip, wrist, R, sdf, fingers=FINGERS, thumb=True, step=3.0, squeeze=0.88, limit=None):
        """Закрыть пальцы вокруг предмета sdf(точки (N,3)) → расстояние до поверхности (см).
        Каждый сустав сгибается от текущего угла, пока следующие фаланги не коснутся;
        squeeze < 1 — подушечки чуть вдавливаются (мягкий контакт). limit — предел угла."""
        if not np.isfinite(step) or step <= 0:
            raise ValueError("Шаг сгиба должен быть положительным")
        fingers = tuple(fingers)
        g = grip.copy()
        tmp = HandGeo(self.side, self.q, v3(wrist), np.asarray(R, float), {}, [], g, [])

        def hits(segs):
            pts, rad = [], []
            for i, (a, b, _, normal, r0, r1) in enumerate(segs):
                # Сдвиг центра подушечки и скругление кончика берём из того же
                # профиля, что и при рисовании. Плоский торец задерживал хват в воздухе.
                samples = CONTACT_TIP if i == len(segs) - 1 else CONTACT_SHAFT
                for t, _, depth, pad in samples:
                    r = r0 + (r1 - r0) * t
                    pts.append(tmp.to_world(a + (b - a) * t + normal * (pad * r)))
                    rad.append(r * self.q * depth)
            dist = sdf(np.array(pts))
            return np.any(dist < np.array(rad) * squeeze)

        def close(angles, j, hi, segments, oppose=False):
            # Найдя первый контакт, уточняем угол внутри последнего шага.
            # Даже крупный шаг поиска не даёт ступенек по 3–4° в анимации.
            def trial(delta):
                a = list(angles)
                a[j] += delta
                if oppose:
                    a[2] = min(LIMITS["t_twist"][1], a[2] + delta * 0.6)
                return a

            while angles[j] < hi:
                span = min(step, hi - angles[j])
                candidate = trial(span)
                if hits(segments(candidate)):
                    lo = 0.0
                    while span - lo > 0.08:
                        mid = (lo + span) * 0.5
                        if hits(segments(trial(mid))):
                            span = mid
                        else:
                            lo = mid
                    return trial(lo)
                angles = candidate
            return angles

        # Сначала разжать то, что уже в предмете (исходная поза могла быть согнута сильнее, чем
        # позволяет форма): палец распрямляется от кончика к основанию, пока не выйдет наружу.
        for name in fingers:
            mcp, pip, dip, sp = g.f(name)
            angs = [mcp, pip, dip]
            los = [LIMITS["mcp"][0], LIMITS["pip"][0], LIMITS["dip"][0]]
            for j in (2, 1, 0):
                while angs[j] - step >= max(los[j], 0) and hits(self._finger_local(name, *angs, sp)[j:]):
                    angs[j] -= step
            g.fingers[name] = (angs[0], angs[1], angs[2], sp)
        if thumb:
            ts = list(g.thumb)
            for j in (4, 3, 1):
                lo = LIMITS[{1: "t_lift", 3: "t_mcp", 4: "t_ip"}[j]][0]
                while ts[j] - step >= lo and hits(self._thumb_local(*ts)[1:] if j > 1 else self._thumb_local(*ts)):
                    ts[j] -= step
            g.thumb = tuple(ts)
        for name in fingers:
            mcp, pip, dip, sp = g.f(name)
            angs = [mcp, pip, dip]
            his = [LIMITS["mcp"][1], LIMITS["pip"][1], LIMITS["dip"][1]]
            if limit is not None:
                his = [min(h, limit) for h in his]
            for j in range(3):
                angs = close(angs, j, his[j], lambda a, name=name, sp=sp, j=j: self._finger_local(name, *a, sp)[j:])
                # Если основная фаланга уже упёрлась, средняя всё равно может довернуть.
            g.fingers[name] = (angs[0], angs[1], angs[2], sp)
        if thumb:
            ts = list(g.thumb)
            for j, key in ((1, "t_lift"), (3, "t_mcp"), (4, "t_ip")):
                start = 1 if j > 1 else 0
                ts = close(ts, j, LIMITS[key][1], lambda a, start=start: self._thumb_local(*a)[start:], oppose=j == 1)
            g.thumb = tuple(ts)
        return g


# ------------------------------------------------------------------ объём кисти для рисунка
def _sec_on(ph, t, r1, r2, pad=0.0):
    """Сечение фаланги в доле t длины: ширина поперёк сгиба, толщина — к тылу (pad < 0 — подушечка)."""
    c = ph.a + (ph.b - ph.a) * t
    side = np.cross(ph.d, ph.n)
    return section(c, ph.d, side, r1, r2, (0.0, pad))


def finger_chain(phs, tip=True):
    """Мышечная подушка, перехват у сустава, округлая костяшка и сужение у ногтя.

    Число сечений не зависит от угла сгиба. Это сохраняет силуэт на переходах
    и позволяет рисовать ноготь и складки в системе фаланги.
    """
    base = phs[0]
    cap = base.r0 / np.linalg.norm(base.b - base.a)
    out = [_sec_on(base, -0.65 * cap, base.r0 * 0.53, base.r0 * 0.43),
           _sec_on(base, -0.3 * cap, base.r0 * 0.88, base.r0 * 0.76)]
    for j, ph in enumerate(phs):
        r0, r1 = ph.r0, ph.r1
        end = j == len(phs) - 1
        if j == 0:
            out.append(_sec_on(ph, 0, r0, r0 * THICK))
        if end:
            if tip:
                for t, w, depth, pad in TIP_PROFILE:
                    r = r0 + (r1 - r0) * t
                    out.append(_sec_on(ph, t, w * r, depth * r, -pad * r))
            break
        for t, width, depth, pad in ((0.19, 0.99, 0.86, 0.03), (0.4, 0.97, 0.88, 0.07),
                                     (0.68, 0.958, 0.835, 0.035), (0.84, 0.985, 0.84, 0.0)):
            r = r0 + (r1 - r0) * t
            out.append(_sec_on(ph, t, r * width, r * depth, -r * pad))
        # Середина сгиба движется по короткой дуге. На внутренней стороне
        # сечения сжимаются, снаружи покрывают выступ сустава.
        nxt = phs[j + 1]
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            axis = unit(ph.d * (1 - t) + nxt.d * t, ph.d)
            normal = ph.n * (1 - t) + nxt.n * t
            center = ph.b + 0.32 * r1 * (t * t * nxt.d - (1 - t) ** 2 * ph.d)
            bulge = 4 * t * (1 - t)
            out.append(section(center, axis, np.cross(axis, normal), r1 * (0.995 + 0.037 * bulge),
                               r1 * (0.835 + 0.042 * bulge), (0, r1 * 0.045 * bulge)))
    return out


# Доля длины, ширина, толщина, вынос подушечки. Плоскость ногтя
# продолжается почти до кончика, снизу подушечка закругляется раньше.
TIP_PROFILE = (
    (0.17, 0.979, 0.83, 0.036), (0.33, 0.967, 0.842, 0.083),
    (0.54, 0.95, 0.845, 0.12), (0.60, 0.942, 0.843, 0.124), (0.69, 0.93, 0.84, 0.13),
    (0.8, 0.89, 0.785, 0.085), (0.89, 0.8, 0.67, 0.04),
    (0.95, 0.62, 0.485, 0.012), (0.986, 0.37, 0.28, 0), (1.0, 0.09, 0.075, 0),
)

CONTACT_TIP = tuple(p for p in TIP_PROFILE if p[0] in (0.33, 0.6, 0.8, 0.95, 1.0))
CONTACT_SHAFT = tuple((t, 1, THICK, 0) for t in (0.35, 0.7, 1.0))


def palm_chains(geo: HandGeo):
    q, to, dw = geo.q, geo.to_world, geo.dir_world
    sy, sx = dw(Y), dw(X)

    def sec(c, r1, r2, u=None):
        u = sy if u is None else u
        c = to(c)
        u = unit(u)
        v = unit(ortho_part(sx, u))
        return Section(c, u * r1 * q, v * r2 * q)

    mi, mp = v3(MCP["index"]), v3(MCP["pinky"])
    knuckle_u = unit(dw(mi - mp))
    mc = np.mean([v3(MCP[n]) for n in FINGERS], axis=0)
    main = [
        sec((0.05, 0.04, 1.6), 2.55, 1.61),
        sec((0.05, 0.06, 0.35), 2.53, 1.55),
        sec((0.0, 0.08, -0.95), 2.71, 1.59),
        sec((-0.07, 0.16, -2.2), 3.05, 1.67),
        sec((-0.12, 0.2, -3.7), 3.48, 1.74),
        sec((-0.1, 0.16, -5.6), 3.78, 1.66),
        sec((0.02, 0.12, -7.3), 3.9, 1.50),
        # Линия костяшек: ширина — от края указательного до края мизинца.
        Section(to(mc + v3(-0.2, 0.0, 0.0)), knuckle_u * (np.linalg.norm(mi - mp) / 2 + 0.98) * q,
                unit(ortho_part(sx, knuckle_u)) * 1.32 * q),
    ]
    # Каждый промежуток между пальцами имеет свою дугу. Длина перепонки
    # зависит от пары пальцев, её край следует за обеими фалангами.
    chains = [main]
    web = [geo.fingers[n][0] for n in FINGERS]
    for a, b, reach in zip(web, web[1:], (0.30, 0.35, 0.285)):
        fold = np.clip((a.d + b.d) @ geo.palm_normal * 0.5, 0, 1)
        reach *= 1 - 0.46 * fold
        cross = []
        for t in (0.0, 0.55, 0.85, 1.0):
            v = reach * t
            left = a.a + (a.b - a.a) * v + a.n * (0.27 * a.r0)
            right = b.a + (b.b - b.a) * v + b.n * (0.27 * b.r0)
            u = (left - right) / 2
            n = unit(ortho_part(a.n + b.n, u), geo.palm_normal)
            cross.append(Section((left + right) / 2, u * (1.2 - 0.2 * t), n * q * (0.82 - 0.55 * t * t)))
        chains.append(cross)

    # Внешний край ладони и подушка мизинца в сторону запястья.
    chains.append([sec((-0.41, -1.35, -0.3), 0.85, 0.81),
                   sec((-0.72, -1.85, -2.0), 1.04, 1.04),
                   sec((-0.86, -2.27, -4.4), 1.34, 1.05),
                   sec((-0.74, -2.55, -6.3), 1.21, 0.88),
                   sec((-0.38, -2.76, -8.0), 0.84, 0.59)])
    # Костяшки — головки пястных костей: круглые бугры на тыле. Сидят на пясти, а не на пальце,
    # поэтому в кулаке остаются сверху, а палец поворачивается вокруг них.
    for name in FINGERS:
        ph = geo.fingers[name][0]
        md = unit(dw(v3(MCP[name]) - v3(CMC[name])))
        back = unit(ortho_part(sx, md))
        side = unit(np.cross(md, back))
        bend = np.clip(-ph.d @ dw(X), 0, 1)
        c = ph.a + back * (0.13 + 0.19 * bend) * ph.r0
        rr, rt = ph.r0 * 0.98, ph.r0 * 0.78
        chains.append([section(c + md * ph.r0 * z, md, side, rr * s, rt * s) for z, s in ((-1.4, 0.55), (-0.7, 0.92), (0.0, 1.0), (0.55, 0.78), (0.85, 0.35))])
    # Возвышение большого пальца (тенар) вдоль его пястной кости и перепонка к указательному.
    t0 = geo.thumb[0]
    # Тенар образует наклонную каплю от основания кисти к пясти.
    # Его вершина следует за большим пальцем при противопоставлении.
    saddle = []
    for t, width, depth, inset in ((-0.18, 0.9, 0.84, 0.5), (0, 1.39, 1.18, 0.44),
                                   (0.24, 1.72, 1.49, 0.36), (0.5, 1.69, 1.46, 0.31),
                                   (0.75, 1.41, 1.24, 0.16), (0.93, 1.13, 1.01, 0.035),
                                   (1.04, 1.03, 0.91, 0)):
        c = t0.a + (t0.b - t0.a) * t - sy * q * inset
        saddle.append(section(c, t0.d, np.cross(t0.d, t0.n), width * q, depth * q))
    chains.append(saddle)
    web_a = t0.a + (t0.b - t0.a) * 0.92
    index = geo.fingers["index"][0]
    fold = np.clip(index.d @ geo.palm_normal, 0, 1)
    web_b = index.a + index.d * (0.8 - 1.1 * fold) * q
    # Сплошная перепонка от возвышения большого пальца до края указательного.
    # Каждое сечение заходит в ладонь, даже при полном разведении пальцев.
    edge = []
    root = to((-0.15, 1.65, -4.8))
    for t in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        rim = web_a * (1 - t) + web_b * t
        rim += (root - rim) * (0.98 * t * (1 - t))
        inner = root + (web_b - web_a) * (t - 0.5) * 0.55
        span = (rim - inner) * 0.5
        normal = unit(ortho_part(geo.palm_normal, span), sx)
        edge.append(Section(inner + span, span, normal * q * (0.52 + 0.2 * abs(2 * t - 1))))
    chains.append(edge)
    return chains


def hand_surfaces(geo: HandGeo, mat, name="hand", group=None, joins=()):
    """Поверхности кисти: ладонь (с тенаром и костяшками), четыре пальца, большой палец.
    Ладонь сливается с пальцами у костяшек без линии (joins), между пальцами линия есть."""
    from .look import SKIN_OLD

    q = geo.q
    group = name if group is None else group
    aged = mat == SKIN_OLD
    # Малые выпуклые формы ловят рассеянный свет. При контрасте лица глубокая
    # тень режет согнутые фаланги на полосы. Контактные тени оставляем полными.
    mat = replace(mat, shadow_a=mat.shadow_a * 0.78, deep_a=mat.deep_a * 0.42)
    fingers = []
    for n in FINGERS:
        ph = geo.fingers[n]
        fingers.append(Surface(f"{name}.{n}", [finger_chain(ph)], mat, group, self_occlude=True, tags={"hand": geo, "finger": n}))
    thumb = Surface(f"{name}.thumb", [finger_chain(geo.thumb[1:])], mat, group, self_occlude=True, tags={"hand": geo, "finger": "thumb"})
    palm_joins = [(f"{name}.{n}", geo.fingers[n][0].a, 1.5 * q) for n in FINGERS]
    palm_joins.append((f"{name}.thumb", geo.thumb[1].a, 1.6 * q))
    palm = Surface(f"{name}.palm", palm_chains(geo), mat, group, joins=tuple(palm_joins) + tuple(joins), streak=False,
                   tags={"hand": geo, "palm": True})
    for f in fingers:
        f.joins = ((f"{name}.palm", geo.fingers[f.tags["finger"]][0].a, 1.5 * q),)
    thumb.joins = ((f"{name}.palm", geo.thumb[1].a, 1.6 * q),)
    palm.tags["aged"] = aged
    palm.decor.append(_palm_marks)
    palm.shade_blur = 0.58 * q
    for f in fingers + [thumb]:
        f.tags["aged"] = aged
        f.streak = False
        f.shade_blur = 0.26 * q
        f.decor.append(_finger_marks)
    return [palm, thumb] + fingers


# ------------------------------------------------------------------ рисунок по поверхности кисти
def _faces(cam, point, normal):
    view = cam.view_dir(np.asarray(point, float)[None])[0]
    return float(-np.dot(unit(normal), view))


def _exposure(p, cam, point, tolerance):
    """Ноготь или складка на согнутом пальце могут уйти за соседнюю фалангу."""
    if not hasattr(p, "gbuf"):
        return 1.0
    (x, y, step, nx, ny), depth = p.gbuf
    uv, d, _ = cam.project(point)
    i, j = np.rint((uv - [x, y]) / step).astype(int)
    if not (0 <= i < nx and 0 <= j < ny):
        return 0.0
    # Вблизи линии перекрытия пигмент плавно сходит на нет.
    return np.clip(1.5 + (depth[j, i] - d) / tolerance, 0, 1)


def _on_finger(ph, t, w, side=1.0, tip=False):
    """t вдоль кости, w поперёк сустава, side=+1 тыл, −1 ладонная сторона."""
    r = ph.r0 + (ph.r1 - ph.r0) * t
    width, thickness, pad = 1.0, THICK, 0.0
    if tip:
        for a, b in pairwise(TIP_PROFILE):
            if t <= b[0]:
                u = max(0, (t - a[0]) / (b[0] - a[0]))
                width, thickness, pad = (x + (y - x) * u for x, y in zip(a[1:], b[1:]))
                break
    c = ph.a + (ph.b - ph.a) * t
    sd = np.cross(ph.d, ph.n)
    return c + sd * (w * r * width) + ph.n * r * (pad - side * thickness * np.sqrt(max(0, 1 - w * w)))


def _curve(points, count=12):
    """Квадратичная дуга между двумя точками через управляющую точку."""
    a, b, c = np.asarray(points, float)
    t = np.linspace(0, 1, count)[:, None]
    return a * (1 - t) ** 2 + b * 2 * t * (1 - t) + c * t ** 2


def _nail(leaf, p, cam, ph, m, lw, light):
    from ..brush import grad
    from .look import brush_line

    center = _on_finger(ph, 0.62, 0, tip=True)
    face = _faces(cam, center, -ph.n)
    if face < 0.08:
        return
    a = min(1.0, (face - 0.08) * 2.4) * _exposure(p, cam, center, ph.r1 * 0.35)
    if a <= 0:
        return
    lit = np.clip(0.52 - 0.48 * (ph.n @ light.k()), 0, 1)

    def xy(arc):
        return cam.xy(np.array([_on_finger(ph, t, w, tip=True) for t, w in _curve(arc, 9)]))

    # Пластинка расширяется к свободному краю, у кутикулы — полукруг.
    root = xy(((0.47, 0.57), (0.23, 0), (0.47, -0.57)))
    left = xy(((0.47, -0.57), (0.57, -0.69), (0.835, -0.66)))
    edge = xy(((0.835, -0.66), (0.965, 0), (0.835, 0.66)))
    right = xy(((0.835, 0.66), (0.57, 0.69), (0.47, 0.57)))
    outline = np.vstack([v[:-1] for v in (root, left, edge, right)])
    color = grad(*root[4], *edge[4], m.mid, "ecaa97", "ffdcc4")
    leaf.shape(outline, color, a * (0.5 + 0.32 * lit))
    brush_line(leaf, outline, m.deep, lw * 0.74, 0.55 * a, closed=True)
    brush_line(leaf, root, m.deep, lw * 1.25, 0.45 * a)
    if ph.r1 * cam.scale_at(center) < 6:
        return
    # Светлый торец, лунка и отблеск с освещённой стороны.
    milk = xy(((0.81, -0.61), (0.88, 0), (0.81, 0.61)))
    leaf.shape(np.vstack([edge, milk[::-1]]), m.sheen or m.lit, a * (0.28 + 0.27 * lit))
    moon = xy(((0.427, 0.42), (0.55, 0), (0.427, -0.42)))
    leaf.shape(np.vstack([root[1:-1], moon[::-1]]), m.sheen or m.lit, 0.35 * a)
    sign = np.tanh(3.2 * (np.cross(ph.d, ph.n) @ light.k()))
    shine = xy(((0.48, sign * 0.22), (0.56, sign * 0.44), (0.755, sign * 0.35)))
    brush_line(leaf, shine, "fff6ef", 1.65 * lw, a * lit * 0.84, tin=0.32, tout=0.68)


def _finger_marks(leaf, p, cam, light):
    from .look import brush_line

    s = p.surf
    geo, name, m = s.tags["hand"], s.tags["finger"], s.mat
    phs = geo.thumb[1:] if name == "thumb" else geo.fingers[name]
    k = cam.scale_at(phs[-1].a)
    size = k * geo.q
    lw = float(np.clip(0.058 * size, 0.66, 3.2))
    age = s.tags["aged"]
    for j, ph in enumerate(phs):
        end = j == len(phs) - 1
        radius = ph.r1 * k
        if radius < 2:
            continue
        mid = (ph.a + ph.b) * 0.5
        a, b = cam.xy(np.stack([ph.a, ph.b]))
        axis = b - a
        angle = np.arctan2(axis[1], axis[0])
        length = np.linalg.norm(axis)
        if end:
            leaf.glow(*(a + 0.62 * axis), radius * 1.62, radius * 1.17, "cf5150", 0.2, angle)
        else:
            leaf.glow(*b, radius * 1.24, radius * 1.28, "c34641", 0.17, angle)
        # Свет тянется по выпуклости фаланги, на суставе прерывается.
        normal = unit(ortho_part(light.k() - cam.view_dir(mid[None])[0], ph.d), -ph.n)
        if length > radius:
            fade = min(1.0, length / radius - 1) * _exposure(p, cam, mid + normal * ph.r1, ph.r1 * 0.45)
            c = cam.xy(mid + ph.r1 * normal * 0.74)
            leaf.glow(*c, length * 0.6, radius * 0.46, m.sheen or m.lit, fade * (0.28 if not end else 0.16), angle)
        if end:
            continue
        nxt = phs[j + 1]
        dorsal = -unit(ph.n + nxt.n, -ph.n)
        facing = _faces(cam, ph.b, dorsal)
        sign = 1 if facing >= 0 else -1
        if abs(facing) < 0.08:
            continue
        # Штрихи по обе стороны сустава. При сгибе поперечная складка изнутри углубляется.
        strength = min(1.0, (abs(facing) - 0.08) * 1.85)
        strength *= _exposure(p, cam, ph.b + dorsal * (ph.r1 * THICK * sign), ph.r1 * 0.52)
        bend = float(np.clip(1 - ph.d @ nxt.d, 0, 1))
        strength *= (0.68 - 0.21 * bend) if sign > 0 else (0.62 + 0.24 * bend)
        for offset, extent, density in ((-0.09, 0.58, 0.85), (0.09, 0.41, 0.66), (-0.17, 0.29, 0.43)):
            if offset < -0.1 and (not age or radius < 5):
                continue
            base = ph if offset < 0 else nxt
            t0 = 1 + offset if offset < 0 else offset
            arc = [_on_finger(base, t0 + 0.058 * (1 - w * w) + 0.035 * w, w, sign)
                   for w in np.linspace(-extent, extent, 9)]
            brush_line(leaf, cam.xy(np.array(arc)), m.deep, lw * 0.91, strength * density,
                       tin=0.33, tout=0.48)
        leaf.glow(*cam.xy(ph.b + dorsal * sign * ph.r1 * 0.86), radius * 0.38, radius * 0.64,
                  m.sheen or m.lit, strength * 0.51, angle)
    _nail(leaf, p, cam, phs[-1], m, lw, light)


def _palm_surface_local(y, z, sign):
    w = np.clip((y - 0.12) / np.interp(-z, [0, 2, 4, 7], [2.55, 3.05, 3.58, 3.9]), -0.99, 0.99)
    return (sign * 1.61 * np.sqrt(1 - w * w) - 0.06, y, z)


def _palm_marks(leaf, p, cam, light):
    from .look import brush_line

    geo, m = p.surf.tags["hand"], p.surf.mat
    size = cam.scale_at(geo.palm_center) * geo.q
    face = _faces(cam, geo.palm_center, geo.palm_normal)
    side = -1 if face > 0 else 1
    a = np.clip((abs(face) - 0.04) * 1.72, 0, 1)
    if a <= 0 or size < 2:
        return
    old = p.surf.tags["aged"]
    lw = float(np.clip(0.067 * size, 0.65, 3.4))
    shine = m.sheen or m.lit

    def spot(y, z, width, length, col, opacity):
        c = geo.to_world(_palm_surface_local(y, z, side))
        uv, along = cam.xy(np.array([c, c + geo.finger_dir]))
        diff = along - uv
        leaf.glow(*uv, length * size, width * size, col, a * opacity, np.arctan2(diff[1], diff[0]))

    def line(coords, col, weight, opacity):
        pts = [geo.to_world(_palm_surface_local(y, z, side)) for y, z in _curve(coords)]
        brush_line(leaf, cam.xy(np.array(pts)), col, lw * weight, a * opacity, tin=0.36, tout=0.54)

    if face > 0:
        spot(1.84, -3.4, 2.3, 3.25, "d5604c", 0.33)
        spot(-2.44, -4.4, 1.4, 3.15, m.shade, 0.29)
        spot(0.25, -5.8, 2.5, 1.92, m.shade, 0.24)
        spot(1.9, -2.95, 1.16, 2.0, shine, 0.44)
        spot(-2.4, -4.23, 0.82, 2.3, shine, 0.28)
        folds = (
            ((3.05, -6.45), (0.66, -5.34), (0.56, -1.32)),
            ((2.72, -6.24), (0.58, -6.32), (-2.62, -4.78)),
            ((-3.52, -7.0), (-1.84, -7.11), (1.36, -8.67)),
            ((-2.9, -7.44), (-2.23, -7.55), (-1.66, -7.6)),
            ((2.05, -0.53), (0.15, -1.18), (-1.86, -0.86)),
        )
        for j, fold in enumerate(folds):
            line(np.array(fold) + (0, 0.115), shine, 1.22, 0.26)
            line(fold, m.deep, 1.05 if j < 3 else 0.84, 0.56 if j < 3 else 0.43)
        for name in FINGERS:
            y, z = MCP[name][1:]
            spot(y, z + 0.53, 1.08, 1.56, "c5463d", 0.25)
            line(((y + 0.57, z), (y, z + 0.31), (y - 0.67, z + 0.09)), m.deep, 0.9, 0.51)
        if size > 12:
            for i in range(4):
                z = -3.1 - i * 0.37
                line(((1.04 + i * 0.13, z), (1.37 + i * 0.17, z - 0.11),
                      (1.74 + i * 0.24, z - 0.17)), m.deep, 0.55, 0.24)
        return

    # Пястные сухожилия: две грани разной длины и нажима, уходящие к запястью.
    spot(0.82, -4.5, 1.88, 4.35, shine, 0.2)
    spot(-2.64, -4.75, 1.35, 3.85, m.shade, 0.33)
    for i, name in enumerate(FINGERS):
        y, z = MCP[name][1:]
        curl_amount = np.clip(geo.fingers[name][0].d @ geo.palm_normal, 0, 1)
        strength = (0.47 + 0.24 * curl_amount + 0.19 * old) * (1, 0.84, 0.58, 0.69)[i]
        spot(y, z + 0.1, 1.39, 1.86, "c64541", 0.155)
        spot(y, z + 0.42, 0.81, 0.92, shine, 0.16 + 0.26 * strength)
        start = (2.8, 1.5, 3.2, 2.4)[i]
        path = np.array([(y * 0.49, -start), (0.71 * y - 0.12, -5.4), (y - 0.25, z + 0.88)])
        line(path, m.shade, 1.65, 0.45 * strength)
        line(path + (0.24, 0), shine, 2.3, 0.28 * strength)
        spot(y * 0.88, -6.35, 0.59, 2.05, shine, 0.23 * strength)
        line(((y - 0.61, z - 0.14), (y - 0.64, z + 0.56), (y - 0.11, z + 0.9)),
             m.deep, 0.93, strength * 0.6)
        if old:
            line(((y - 0.64, z + 0.18), (y - 0.79, z + 0.67), (y - 0.36, z + 0.91)), m.deep, 0.79, 0.39)
        if size > 12:
            for delta in (0.0, 0.22, 0.44):
                line(((y - 0.75, z + 0.25 + delta), (y - 0.67, z + 0.66 + delta),
                      (y - 0.38, z + 0.92 + delta)), m.deep, 0.58, 0.33 * strength)
    if old:
        line(((-1.27, -0.86), (-1.42, -3.26), (-0.45, -4.79)), "7b5653", 1.95, 0.36)
        line(((-0.45, -4.79), (-0.61, -6.04), (-0.2, -7.22)), "7b5653", 1.35, 0.38)
        line(((-1.08, -3.33), (-1.69, -4.39), (-1.86, -5.9)), "7b5653", 1.12, 0.36)
