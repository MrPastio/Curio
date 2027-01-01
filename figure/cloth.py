"""Одежда на ткани fabric: детали — сетки точек поверх тела и нижних вещей.

Вещи: Top (свитер, куртка, пуховик, кожух, жилет), Pants, Skirt, Apron, Belt, Kerchief (платок),
Hat (калпак, шапка с помпоном, ушанка, кепка), Shoes (кроссовки, ботинки, сапоги, валенки),
Gloves (вязаные перчатки по фалангам кисти).
Все — Garment: name, mat, covers (какие части тела скрыты целиком — их нет в кадре вовсе),
layer (что поверх чего при касании; запас глубины 0,6 см на слой) и порядок сборки build_order():
каждая вещь собирается поверх уже надетых, они для неё — препятствия (Dress.under).

Как устроена деталь — fabric.py: посадка по огибающей (ткань не проваливается во впадины тела),
провис под весом, выталкивание из тела и нижних слоёв, рукав и штанина разрезаны на суставе (купол
на стыке, заломы внутри сгиба), свободные части — пряди с весом и инерцией.

    fig.surfaces(sk, grips, t=t, history=fabric.History(поза_во_времени, "план.фигура"), env=[скамья])

history даёт инерцию подолу, фартуку и хвосту платка (без неё ткань висит спокойно); env — предметы
с sdf, о которые ткань тоже не проходит (скамья под юбкой).
"""

from dataclasses import dataclass, field

import numpy as np

from . import fabric as F
from .body import breasts, rings
from .geom import X, Y, Z, ortho_part, unit, v3
from .look import Mat, surface_line
from .rig import SIDES
from .volume import FreeSection, Section, Surface, densify

# ------------------------------------------------------------------ материалы ткани
# свет, полутон, тень, глубокая тень, линия (+ рефлекс, блик)
OCHRE = Mat("f2c46a", "d79a3e", "a5662f", "6a3a26", "33201c", bounce="c98a4a", sheen="fff0c0", gloss=0.25, wrap=0.12, name="puffer")
WOOL_RED = Mat("e0574a", "b8363a", "86243a", "52182e", "2a0f1c", bounce="c8504a", sheen="ff9c86", gloss=0.08, wrap=0.15, name="wool")
KNIT_GREY = Mat("c9c3c8", "9d95a3", "6f6680", "463f59", "231f30", bounce="a39aa8", sheen="f2eef0", gloss=0.06, wrap=0.15, name="knit")
KNIT_GREEN = Mat("8fae7a", "62845a", "435f48", "2b3d36", "15201c", bounce="7a9a6a", sheen="d6e8c0", gloss=0.06, wrap=0.15, name="knit")
DENIM = Mat("6f8fbf", "4d6a9c", "364c7a", "22304f", "121a2c", bounce="5a76a8", sheen="b8cdec", gloss=0.08, wrap=0.12, name="denim")
DARK_CLOTH = Mat("5d5568", "433c52", "2f2a3d", "1e1a29", "0e0c16", bounce="4b445c", sheen="9a90aa", gloss=0.08, wrap=0.12, name="cloth")
SKIRT_PLUM = Mat("8a4f74", "6a3858", "4b2742", "30182c", "180c18", bounce="7a4466", sheen="c48aac", gloss=0.08, wrap=0.12, name="cloth")
SHEEPSKIN = Mat("c99a6a", "a3744d", "7a5238", "4c3024", "261712", bounce="b5835a", sheen="f0d2a8", gloss=0.05, wrap=0.15, name="leather")
FLEECE = Mat("f4ecdc", "dccfb8", "b5a48c", "7f6e5e", "3c3230", bounce="e2d6c0", sheen="ffffff", gloss=0.03, wrap=0.2, name="fleece")
FELT = Mat("7d6f6a", "5c514f", "413839", "2a2427", "151114", bounce="6a5e5a", sheen="b8aaa2", gloss=0.03, wrap=0.15, name="felt")
SCARF_RED = Mat("e86a5a", "c2414a", "8f2a40", "5a1a30", "2c0d18", bounce="d55a54", sheen="ffb0a0", gloss=0.1, wrap=0.12, name="scarf")
WHITE_SOLE = Mat("f6f1ea", "dcd5cf", "b5adb0", "807884", "3c3640", sheen="ffffff", gloss=0.1, wrap=0.1, name="sole")
APRON = Mat("f3e6d2", "dccbb2", "b5a08a", "7e6a5c", "3a2e2a", sheen="ffffff", gloss=0.05, wrap=0.12, name="linen")

KT, KS, KL, KD = 36, 28, 28, 48  # точек по кругу: торс, рукав, штанина, юбка


# ------------------------------------------------------------------ геометрия колец (общая с телом)
def lerp_sec(a, b, w):
    u2 = b.u if np.dot(a.u, b.u) >= 0 else -b.u
    v2 = b.v if np.dot(a.v, b.v) >= 0 else -b.v
    return Section(a.c + (b.c - a.c) * w, a.u + (u2 - a.u) * w, a.v + (v2 - a.v) * w)


def cut(rs, t_end, t_start=None):
    """Кольца части от t_start до t_end, концы — интерполированные кольца."""
    from .body import Ring

    def at(t):
        for a, b in zip(rs, rs[1:]):
            if a.t <= t <= b.t:
                w = (t - a.t) / max(1e-9, b.t - a.t)
                return Ring(lerp_sec(a.sec, b.sec, w), a.part, t)
        return rs[0] if t < rs[0].t else rs[-1]

    out = [r for r in rs if (t_start is None or r.t > t_start) and r.t < t_end]
    if t_start is not None:
        out = [at(t_start)] + out
    return out + [at(t_end)]


def angle_of(sec, d):
    """Угол на эллипсе сечения, точка которого смотрит в мировом направлении d."""
    ru, rv = np.linalg.norm(sec.u), np.linalg.norm(sec.v)
    return float(np.arctan2(np.dot(d, sec.v) / rv / rv, np.dot(d, sec.u) / ru / ru))


def on_ring(sec, a, lift=0.15):
    """Точка на сечении под углом a, чуть над поверхностью (чтобы линия не тонула в растре)."""
    n = sec.normal_plane(np.array([a]))[0]
    return sec.at(a) + n * lift


def ring_line(sec, lift=0.2, n=48):
    return np.array([on_ring(sec, a, lift) for a in np.linspace(0, 2 * np.pi, n)])


def bend(sk, a, b, c):
    """Угол сгиба в суставе b (0 — прямо, 180 — сложено) и направление внутрь сгиба."""
    u = unit(sk.p[a] - sk.p[b])
    w = unit(sk.p[c] - sk.p[b])
    ang = 180 - np.degrees(np.arccos(np.clip(np.dot(u, w), -1, 1)))
    inner = unit(u + w, fallback=(0, 0, 0))
    return float(ang), inner


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# ------------------------------------------------------------------ складки и швы (рисунок)
@dataclass
class Folds:
    """Линии складок в мире: (точки, сила 0…1) — тень и светлая кромка; seams — строчки и швы:
    (точки, цвет, толщина, непрозрачность) без света."""

    lines: list = field(default_factory=list)
    seams: list = field(default_factory=list)

    def draw(self, leaf, p, cam, light):
        m = p.surf.mat
        k = float(cam.scale_at(np.mean([s.c for s in p.surf.sections()], axis=0)))
        w = float(np.clip(0.22 * k, 0.6, 3.2))
        for pts, f in self.lines:
            surface_line(leaf, p, cam, pts, m.deep, w * (0.7 + 0.6 * f), 0.3 + 0.35 * f, tin=0.35, tout=0.45)
            off = np.asarray(pts) + unit(v3(light.key)) * 0.35
            surface_line(leaf, p, cam, off, m.sheen or m.lit, w * 0.5, 0.2 * f, tin=0.4, tout=0.5)
        for pts, col, ww, a in self.seams:
            surface_line(leaf, p, cam, pts, col or m.deep, w * ww, a, tin=0.05, tout=0.05)


def _zigzag_arcs(P, rows, k_mid, half_k, strength, sign0=1, lift=0.2):
    """Дуги сжатия поперёк детали на рядах rows вокруг нити k_mid (заломы на сгибе): соседние дуги
    выгнуты в разные стороны — «ёлочка», как на внутренней стороне локтя и под коленом."""
    out = []
    S = len(P)
    for j, i in enumerate(rows):
        if not 1 <= i < S - 1:
            continue
        arc = F.ring_path(P, i, k_mid[i] - half_k, k_mid[i] + half_k, lift=lift, n=11)
        ax = unit(P[min(i + 1, S - 1)].mean(axis=0) - P[max(i - 1, 0)].mean(axis=0))
        L = float(np.linalg.norm(P[min(i + 1, S - 1)].mean(axis=0) - P[max(i - 1, 0)].mean(axis=0)))
        v = np.abs(np.linspace(-1, 1, len(arc))) - 0.5
        arc = arc + np.outer(v, ax) * L * 0.6 * (sign0 if j % 2 == 0 else -sign0)
        out.append((arc, float(np.clip(strength, 0, 1))))
    return out


def _angle_rows(P, d):
    """Нить (дробный индекс по кругу) на каждом кольце сетки, смотрящая в мировом направлении d."""
    P = np.asarray(P, float)
    C = P.mean(axis=1, keepdims=True)
    rel = P - C
    rel = rel / np.maximum(np.linalg.norm(rel, axis=2, keepdims=True), 1e-9)
    dots = rel @ np.asarray(d, float)
    return np.argmax(dots, axis=1).astype(float)


def _front_line(P, d, i0=0, i1=None, lift=0.25):
    """Линия по сетке вдоль, на каждом кольце — в точке, смотрящей в направлении d (молния, середина)."""
    k = _angle_rows(P, d)
    i1 = len(P) if i1 is None else i1
    return np.array([F.grid_line(P[i:i + 1], k[i], lift=lift)[0] for i in range(i0, i1)])


# ------------------------------------------------------------------ сборка: что уже надето
def body_tubes(sk):
    """Тело как препятствия для ткани: трубка на каждую часть (кольца тела, скруглённые концы)."""
    out = {}
    for part in ("torso", "yoke", "neck"):
        out[part] = F.Tube.of_sections([r.sec for r in rings(sk, part)], name=part)
    for n in SIDES:
        for part in (f"arm.{n}.upper", f"arm.{n}.fore", f"leg.{n}.thigh", f"leg.{n}.shin", f"foot.{n}"):
            out[part] = F.Tube.of_sections([r.sec for r in rings(sk, part)], name=part)
    if sk.build.sex == "f":
        for i, ch in enumerate(breasts(sk)):
            out[f"breast.{i}"] = F.Tube.of_sections(ch, name=f"breast.{i}")
    return out


@dataclass
class Dress:
    """Состояние одевания одного кадра: поза, время, история поз (инерция), предметы вокруг и уже
    надетые вещи (их детали — сетки и препятствия для следующих слоёв)."""

    sk: object
    fig: object
    t: float = 0.0
    history: object = None
    env: list = field(default_factory=list)
    dynamic: bool = True
    pieces: dict = field(default_factory=dict)
    tubes: dict = field(default_factory=dict)
    order: dict = field(default_factory=dict)
    rest: dict = field(default_factory=dict)  # (вещь, деталь) → спокойная форма до инерции
    _body: dict = None

    def body(self):
        if self._body is None:
            self._body = body_tubes(self.sk)
        return self._body

    def skin(self, *parts):
        b = self.body()
        return [b[p] for p in parts if p in b]

    def breasts(self):
        return [t for k, t in self.body().items() if k.startswith("breast")]

    def legs(self):
        return self.skin(*(f"leg.{n}.{s}" for n in SIDES for s in ("thigh", "shin")))

    def under(self, g):
        o = g.build_order()
        return [t for name, ts in self.tubes.items() if self.order[name] < o for t in ts]

    def world(self):
        """Предметы вокруг и пол."""
        out = [F.Sdf(p.sdf, getattr(p, "name", "")) if hasattr(p, "sdf") else p for p in self.env]
        return out + [F.Floor(0.0)]

    def wear(self, g, pieces=None, tubes=()):
        self.order[g.name] = g.build_order()
        self.pieces[g.name] = dict(pieces or {})
        self.tubes[g.name] = list(tubes)

    # ---------------- инерция свободной ткани
    def lagged(self, g, piece, X, weights, omega=7.5, zeta=0.32):
        """X (кадр сейчас) + отставание детали piece вещи g по истории поз (fabric.lag). X — спокойная
        форма детали; она же запоминается для соседних кадров (те же величины во все моменты истории)."""
        self.rest[(g.name, piece)] = X
        h = self.history
        if h is None or not self.dynamic:
            return X
        if not isinstance(h, F.History):
            h = F.History(h, key=f"fn{id(h)}")
        knots = h.knots(self.t)
        if len(knots) < 3:
            return X
        upto = g.build_order()
        # Последний узел — сам кадр: его спокойная форма и есть X.
        forms = [self._kinematic(h, tt, upto).get((g.name, piece)) for tt in knots[:-1]] + [X]
        first = next((f for f in forms if f is not None), None)
        forms = [first if f is None else f for f in forms]
        if any(f.shape != X.shape for f in forms):
            return X
        E = F.lag(knots, np.stack(forms), self.t, omega, zeta, fade=h.window - h.step)
        return X + np.asarray(weights, float).reshape((-1,) + (1,) * (X.ndim - 1)) * E

    def _kinematic(self, h, tt, upto):
        """Спокойные детали одежды в позе момента tt (без инерции) — вещи до слоя upto включительно.
        Одевание продолжается в том же состоянии, если позже понадобится слой выше."""
        key = (h.key, self.fig.name, round(float(tt), 5))

        def start():
            sk = h.at(tt)
            return [None if sk is None else Dress(sk, self.fig, tt, None, self.env, dynamic=False), 0]

        ent = F.cached_form(key, start)
        ctx, n = ent
        if ctx is None:
            return {}
        order = sorted(self.fig.garments, key=lambda x: x.build_order())
        while n < len(order) and order[n].build_order() <= upto:
            order[n].shape(ctx)
            n += 1
        ent[1] = n
        return ctx.rest


def relax(X, rows, cols, hoop=None, sheet=False, gap=0.35):
    """Ткань после инерции: длина прядей от линии крепления, круг ткани, ничего внутри препятствий."""
    X = np.array(X, float, copy=True)
    for i in range(1, len(X)):
        q = X[i - 1] + F.unit_rows(X[i] - X[i - 1]) * rows[i - 1]
        q, _ = F.push(q, cols, gap, iters=1)
        if hoop is not None:
            q = F.hoop_limit(q, hoop[i - 1], sheet=sheet)
        q = X[i - 1] + F.unit_rows(q - X[i - 1]) * rows[i - 1]
        q, _ = F.push(q, cols, gap, iters=1)
        X[i] = q
    return X


# ------------------------------------------------------------------ вещи
@dataclass
class Garment:
    name: str
    mat: object
    covers: tuple = ()
    sleeve_join: bool = False
    layer: int = 1

    def build_order(self):
        return float(self.layer)

    def holds(self, region):
        """Какую долю качания мягкого гасит вещь (0…1) в области region: «грудь», «живот», «таз»,
        «бедро», «голень», «плечо». Свободная почти не держит — только трётся; трикотаж — fitted."""
        over = {"грудь": "torso", "живот": "torso", "плечо": "torso", "таз": "leg.r.thigh", "бедро": "leg.r.thigh", "голень": "leg.r.shin"}
        return 0.10 if over[region] in self.covers else 0.0

    def over(self, fig):
        """Слой поверх тела и нижних слоёв: при касании вещь впереди на 0,6 см на слой."""
        return {f"{fig.name}.": 0.6 * self.layer}

    def surf(self, fig, part, chains, joins=(), **kw):
        nm = f"{fig.name}.{self.name}.{part}" if part else f"{fig.name}.{self.name}"
        return Surface(nm, chains, kw.pop("mat", self.mat), kw.pop("group", f"{fig.name}.{self.name}"),
                       joins=tuple(joins), line_w=kw.pop("line_w", fig.line_w), over=kw.pop("over", self.over(fig)), **kw)

    def shape(self, ctx):
        """Геометрия вещи в кадре: детали в ctx.wear, возвращает то, что нужно рисунку (draw)."""
        ctx.wear(self)
        return None

    def draw(self, built, ctx):
        return []

    def surfaces(self, sk, fig, t=0.0, history=None, ctx=None, env=()):
        if ctx is None:
            ctx = Dress(sk, fig, t, history, list(env))
        return self.draw(self.shape(ctx), ctx)


def _rows_for(length, step):
    n = max(2, int(np.ceil(length / step)))
    return np.full(n, length / n)


def _ring_points(c, e1, e2, R):
    th = F.thetas(len(R))
    return c + np.outer(np.cos(th) * R, e1) + np.outer(np.sin(th) * R, e2)


def _quilt(s, step, amount, start=0.0):
    """Стёжка: секции надуваются между строчками, у строчки ткань прихвачена (минус)."""
    ph = ((np.asarray(s) - start) / step) % 1.0
    return amount * (np.sin(np.pi * ph) ** 0.6 - 0.25)


def _seam_rows(s, step, start=0.0):
    ph = (np.asarray(s) - start) / step
    k = np.floor(ph)
    return [i for i in range(1, len(s)) if k[i] != k[i - 1]]


@dataclass
class Top(Garment):
    """Верх: свитер, кофта, куртка, пуховик, кожух, жилет (sleeve=0).

    hem: где низ — 'waist', 'hip', 'thigh' (до середины бедра), 'knee' (кожух, пальто);
    sleeve: 0 — без рукавов; до 1 — доля плеча (короткий); 1…2 — 1 + доля предплечья (2 — до запястья);
    puff/quilt — пуховик: выпуклость секций и шаг стёжки, см; collar: None, 'stand', 'turtle',
    'fur', 'hood'; open_front — распах, см; rib — вязаные манжеты и низ; flare — расширение низа, см."""

    layer: int = 2
    hem: str = "hip"
    sleeve: float = 1.95
    ease: float = 1.5
    sleeve_ease: float = 1.2
    flare: float = 2.0
    puff: float = 0.0
    quilt: float = 0.0
    collar: str = None
    collar_mat: object = None
    open_front: float = 0.0
    inner: object = None
    zip: bool = False
    rib: bool = False
    cuff_mat: object = None
    belly: float = 0.0

    def __post_init__(self):
        cov = ["torso"]
        if self.sleeve >= 1.0:
            cov += ["arm.r.upper", "arm.l.upper"]
        if self.sleeve >= 1.97:
            cov += ["arm.r.fore", "arm.l.fore"]
        if self.hem == "knee":
            cov += ["leg.r.thigh", "leg.l.thigh"]
        self.covers = tuple(cov)
        self.sleeve_join = self.sleeve >= 1.9

    # ---------------- геометрия
    def shape(self, ctx):
        sk = ctx.sk
        under = ctx.under(self)
        sleeves = {n: self._sleeve_shape(ctx, n, under) for n in SIDES} if self.sleeve > 0 else {}
        stubes = [F.Tube.of_grid(P, name=f"{self.name}.sleeve") for sl in sleeves.values() for P in sl["grids"]]
        torso = self._torso_shape(ctx, under, stubes)
        if sleeves:
            tt = F.Tube.of_grid(torso["P"], name=f"{self.name}.body")
            for n, sl in sleeves.items():
                self._sleeve_off_torso(ctx, n, sl, tt)
                self._sleeve_decor(ctx, n, sl)
            stubes = [F.Tube.of_grid(P, name=f"{self.name}.sleeve") for sl in sleeves.values() for P in sl["grids"]]
        built = {"sleeves": sleeves, "torso": torso}
        pieces = {"body": torso["P"]}
        tubes = [F.Tube.of_grid(torso["P"], name=f"{self.name}.body")] + stubes
        if self.hem in ("thigh", "knee"):
            low = self._skirt_shape(ctx, under, torso)
            built["skirt"] = low
            pieces["skirt"] = low["P"]
            tubes.append(F.Tube.of_grid(low["P"], cap=(False, True), name=f"{self.name}.skirt"))
        yoke = [r.sec for r in rings(sk, "yoke", ease=self.ease + self.puff * 0.6)]
        built["yoke"] = yoke
        tubes.append(F.Tube.of_sections(densify(yoke, 3), name=f"{self.name}.yoke"))  # как рисуется
        for n, sl in sleeves.items():
            names = ("sleeve_up", "sleeve") if len(sl["grids"]) == 2 else ("sleeve",)
            for k, P in zip(names, sl["grids"]):
                pieces[f"{k}.{n}"] = P
        ctx.wear(self, pieces, tubes)
        return built

    def _torso_shape(self, ctx, under, sleeve_tubes):
        sk, fig = ctx.sk, ctx.fig
        hh = sk.build.head_h
        e = self.ease + self.puff * 0.6
        i0 = {"waist": 4, "hip": 2, "thigh": 2, "knee": 2}[self.hem]
        tor = rings(sk, "torso", belly=self.belly)
        g = F.guide([r.sec for r in tor][i0:], step=2.0, K_=KT, e1_hint=sk.R["pelvis"] @ X)
        # Выше подмышек ткань идёт по плечам (там её держит кокетка), ниже — перекидывается через талию.
        arm_pit = tor[7].sec.c
        top = np.einsum("sk,k->s", g.C - arm_pit, sk.R["chest"] @ Z) > -0.05 * hh
        slope = np.where(top, 4.0, 0.22 if self.puff else 0.3)
        R = g.Rb + e
        R = F.envelope_along(R, g.s, slope)
        R = F.envelope_around(R, 0.3)
        if self.hem in ("waist", "hip"):
            R = R + self.flare * 0.5 * (1 - np.clip((g.s - g.s[0]) / 9.0, 0, 1))[:, None] ** 2
        belt = next((x for x in fig.garments if isinstance(x, Belt) and x.build_order() > self.build_order()), None)
        if belt is not None:
            iw = int(np.argmin(np.linalg.norm(g.C - tor[4].sec.c, axis=1)))
            w = F.bump(g.s, g.s[iw], belt.width * 0.75)[:, None]
            R = R * (1 - w) + np.minimum(R, g.Rb + max(0.7, e * 0.3)) * w
        if self.puff and self.quilt:
            R = R + _quilt(g.s, self.quilt, self.puff * 0.5, start=g.s[0] + self.quilt * 0.5)[:, None]
        P = g.points(R)
        floor = ctx.skin("torso") + under
        P = F.settle(P, ctx.breasts() + under, gap=0.45)
        # Рука прижимает ткань к боку: ткань уходит из-под руки внутрь, но не глубже тела. Толкает
        # сама рука, а не рукав: рука перед грудью стан не вминает, а рукав потом ляжет поверх стана.
        arms = ctx.skin(*(f"arm.{n}.{s}" for n in SIDES for s in ("upper", "fore")))
        P = F.settle(P, arms, gap=0.35 + self.sleeve_ease, floor_of=floor)
        folds = F.Fold()
        seams = []
        if self.puff and self.quilt:
            for i in _seam_rows(g.s, self.quilt, start=g.s[0] + self.quilt * 0.5):
                ring = F.ring_path(P, i, 0, KT - 1e-6, lift=0.1, n=KT + 1)
                seams.append((ring - Z * 0.8, self.mat.shade, 3.6, 0.2))
                seams.append((ring, self.mat.deep, 0.65, 0.55))
        hip_bend = max(bend(sk, "knee.r", "hip.r", "neck")[0], bend(sk, "knee.l", "hip.l", "neck")[0])
        if hip_bend > 35 and not self.puff:
            fw = sk.R["pelvis"] @ Y
            kf = _angle_rows(P, fw)
            rows = [i for i in range(len(g.s)) if 4.0 < g.s[i] - g.s[0] < 16.0][::2]
            folds.lines += _zigzag_arcs(P, rows, kf, KT * 0.12, (hip_bend - 35) / 70)
        if self.rib:
            for k in (1, 2, 3):
                seams.append((F.ring_path(P, k, 0, KT - 1e-6, lift=0.15, n=KT + 1), self.mat.deep, 0.5, 0.35))
        if self.zip or self.open_front:
            fw = sk.R["chest"] @ Y
            line = _front_line(P, fw)
            if self.zip:
                seams.append((line, self.mat.line, 0.9, 0.7))
            if self.open_front:
                side = sk.R["chest"] @ X
                for sgn in (1, -1):
                    seams.append((line + side * sgn * self.open_front * 0.5, self.mat.line, 1.1, 0.85))
        return {"P": P, "guide": g, "folds": folds, "seams": seams}

    def _skirt_shape(self, ctx, under, torso):
        """Пола кожуха ниже бёдер: пряди от нижнего кольца торса, обтекают ноги, качаются."""
        sk = ctx.sk
        rig = ctx.fig.rig
        top = torso["P"][0]
        leg = rig.bone["knee.r"] + rig.bone["ankle.r"]
        length = (0.5 if self.hem == "knee" else 0.3) * leg - 0.12 * leg
        rows = _rows_for(length, 2.6)
        q = np.cumsum(rows) / rows.sum()
        flare = 0.06 + self.flare * 0.03 * q
        rest0 = np.linalg.norm(np.roll(top, -1, axis=0) - top, axis=1)
        hoop = [rest0 * (1 + 2 * np.pi * self.flare * qq / max(1e-6, rest0.sum())) for qq in q]
        cols = ctx.legs() + ctx.skin("torso") + under + ctx.world()
        X_ = F.drape(top, rows, cols, flare=flare, hoop=hoop, gap=0.45)
        X_ = F.hang(X_, rows, cols, hoop=hoop, gap=0.45)
        w = q ** 1.3
        X2 = ctx.lagged(self, "skirt", X_, np.r_[0.0, w], omega=6.8, zeta=0.34)
        if X2 is not X_:
            X_ = relax(X2, rows, cols, hoop, gap=0.45)
        return {"P": X_, "rows": rows, "hoop": hoop, "cols": cols}

    def _sleeve_shape(self, ctx, n, under):
        sk = ctx.sk
        hh = sk.build.head_h
        e = self.sleeve_ease + self.puff * 0.6
        up = rings(sk, f"arm.{n}.upper")
        fo = rings(sk, f"arm.{n}.fore")
        two = self.sleeve > 1.0
        # Плечо — купол дельты из анатомии тела (t < 0): он не раздувается огибающей.
        if two:
            gu = F.guide([r.sec for r in cut(up, 1.0)], step=1.4, K_=KS)
            ft = min(1.0, (self.sleeve - 1.0) * 1.05)
            gf = F.guide([r.sec for r in cut(fo, ft, 0.0)], step=1.4, K_=KS)
            G = F.join(gu, gf)
            s_el = gu.s[-1]
        else:
            G = F.guide([r.sec for r in cut(up, max(0.12, self.sleeve))], step=1.4, K_=KS)
            s_el = None
        r0 = next((r for r in up if r.t >= 0), up[0])
        s_t0 = G.s[int(np.argmin(np.linalg.norm(G.C - r0.sec.c, axis=1)))]
        cap = G.s < s_t0  # купол плеча выше сустава
        R = G.Rb + e * np.where(cap, 0.75, 1.0)[:, None]
        R = F.envelope_along(R, G.s, np.where(cap, 6.0, 0.18 if self.puff else 0.28))
        R = F.envelope_around(R, 0.3)
        if not self.puff:
            R = R + F.sag(G, 0.55 * e) * (~cap)[:, None]
        long_ = self.sleeve >= 1.9
        if long_ and self.rib:
            L_rib = 0.11 * hh
            w = smoothstep((G.s - (G.s[-1] - L_rib * 1.5)) / (L_rib * 0.9))
            R = R * (1 - w)[:, None] + (G.Rb + 0.55) * w[:, None]
        elif long_:
            R[-1] += 0.3
        kb = 0.0
        if two:
            ang, inner = bend(sk, f"shoulder.{n}", f"elbow.{n}", f"wrist.{n}")
            kb = float(np.clip((ang - 12) / 90, 0, 1))
            if kb > 0:
                th = F.thetas(KS)
                ain = np.array([G.angle_of(i, inner) for i in range(len(G.s))])
                cin = np.cos(th[None, :] - ain[:, None])
                R = R + (0.5 * e + 0.4) * kb * F.bump(G.s, s_el, 5.5)[:, None] * np.maximum(cin, 0) ** 2
                R = R - 0.7 * e * kb * F.bump(G.s, s_el, 7.0)[:, None] * np.maximum(-cin, 0) ** 3
        if self.puff and self.quilt:
            R = R + _quilt(G.s, self.quilt * 0.8, self.puff * 0.42, start=self.quilt * 0.3)[:, None]
        P = G.points(R)
        cols = ctx.skin(f"arm.{n}.upper", f"arm.{n}.fore") + under
        if two:
            ie = int(np.argmin(np.abs(G.s - s_el)))
            re = float(np.mean(np.linalg.norm(P[ie] - P[ie].mean(axis=0), axis=1)))
            a_up = unit(sk.p[f"elbow.{n}"] - sk.p[f"shoulder.{n}"])
            a_fo = unit(sk.p[f"wrist.{n}"] - sk.p[f"elbow.{n}"])
            # Купола на стыке чуть внутри соседней детали: прямая рука — без шва, согнутая — круглый локоть.
            Pu = np.concatenate([P[:ie + 1], F.dome(P[ie], a_up, 0.8 * re, n=4, shrink=0.97)])
            Pf = np.concatenate([F.dome(P[ie], -a_fo, 0.8 * re, n=4, back=True, shrink=0.97), P[ie:]])
            Pu = F.settle(Pu, cols, gap=0.35)
            Pf = F.settle(Pf, cols, gap=0.35)
            grids = [Pu, Pf]
            off = [0, 4]
            ss = [np.r_[G.s[:ie + 1], np.full(4, G.s[ie])], np.r_[np.full(4, G.s[ie]), G.s[ie:]]]
        else:
            grids = [F.settle(P, cols, gap=0.35)]
            off = [0]
            ss = [G.s]
        return {"grids": grids, "ss": ss, "off": off, "two": two, "kb": kb, "s_el": s_el, "s_t0": s_t0,
                "L_up": sk.length(f"shoulder.{n}", f"elbow.{n}"), "cols": cols}

    def _sleeve_off_torso(self, ctx, n, sl, torso_tube):
        """Рукав ниже подмышки ложится на бок куртки, а не тонет в нём: внутреннюю сторону выталкивает из
        торса (не глубже руки). У плеча рукав вшит в пройму — там толчка нет."""
        out = []
        for Pg, sg in zip(sl["grids"], sl["ss"]):
            w = smoothstep((sg - sl["s_t0"]) / (0.3 * sl["L_up"]))
            if not w.any():
                out.append(Pg)
                continue
            P1 = F.settle(Pg, [torso_tube], gap=0.25, floor_of=sl["cols"])
            out.append(Pg + w[:, None, None] * (P1 - Pg))
        sl["grids"] = out

    def _sleeve_decor(self, ctx, n, sl):
        sk = ctx.sk
        hh = sk.build.head_h
        grids, ss, off, kb, s_el = sl["grids"], sl["ss"], sl["off"], sl["kb"], sl["s_el"]
        long_ = self.sleeve >= 1.9
        # складки и швы — по сетке каждой детали
        decor = []
        for j, Pg in enumerate(grids):
            folds = F.Fold()
            seams = []
            sg = ss[j]
            if kb > 0.12 and not self.puff:
                _, inner = bend(sk, f"shoulder.{n}", f"elbow.{n}", f"wrist.{n}")
                kin = _angle_rows(Pg, inner)
                rows = [i for i in range(off[j], len(Pg)) if 1.5 < abs(sg[i] - s_el) < 3.0 + 6.0 * kb][::2]
                folds.lines += _zigzag_arcs(Pg, rows, kin, KS * 0.16, 0.2 + 0.8 * kb, sign0=1 if j == 0 else -1)
                if j == 1 and kb > 0.3:
                    # залом в самом сгибе: дуга по внутренней стороне стыка
                    folds.lines.append((F.ring_path(Pg, off[j], kin[off[j]] - KS * 0.13, kin[off[j]] + KS * 0.13, lift=0.3), kb))
            if j == 0 and not self.puff and self.sleeve > 1.2 and kb < 0.5:
                fwd = sk.R["chest"] @ Y
                kf = _angle_rows(Pg, fwd - sk.R["chest"] @ X * SIDES[n] * 0.6)
                i0, i1 = int(len(Pg) * 0.18), int(len(Pg) * 0.6)
                if i1 - i0 >= 2:
                    line = np.array([F.grid_line(Pg[i:i + 1], kf[i] + 0.04 * (i - i0), lift=0.2)[0] for i in range(i0, i1)])
                    folds.lines.append((line, 0.3))
            if self.puff and self.quilt:
                for i in _seam_rows(sg[off[j]:], self.quilt * 0.8, start=self.quilt * 0.3):
                    i += off[j]
                    if i >= len(Pg):
                        continue
                    ring = F.ring_path(Pg, i, 0, KS - 1e-6, lift=0.1, n=KS + 1)
                    ax = unit(Pg[min(i + 1, len(Pg) - 1)].mean(axis=0) - Pg[max(i - 1, 0)].mean(axis=0))
                    seams.append((ring + ax * 0.7, self.mat.shade, 3.2, 0.2))
                    seams.append((ring, self.mat.deep, 0.6, 0.5))
            last = j == len(grids) - 1
            if last and long_ and self.rib:
                L_rib = 0.11 * hh
                rr = [i for i in range(len(Pg)) if sg[i] > sg[-1] - L_rib]
                if rr:
                    for i in (rr[0], rr[0] + 1):
                        if i < len(Pg):
                            seams.append((F.ring_path(Pg, i, 0, KS - 1e-6, lift=0.05, n=KS + 1), self.mat.deep, 0.6, 0.55))
                    for kk in np.linspace(0, KS, 30, endpoint=False):
                        seams.append((F.grid_line(Pg, kk, rr[0] + 1, len(Pg) - 1, lift=0.05), self.mat.deep, 0.43, 0.35))
            elif last and long_ and not self.puff:
                m = len(Pg)
                kw = _angle_rows(Pg, sk.R[f"wrist.{n}"] @ Y)
                folds.lines += _zigzag_arcs(Pg, [m - 4, m - 6], kw, KS * 0.12, 0.3)
            decor.append((folds, seams))
        sl["decor"] = decor

    # ---------------- рисунок
    def draw(self, built, ctx):
        sk, fig = ctx.sk, ctx.fig
        hh = sk.build.head_h
        nm = fig.name
        p = sk.p
        out = []
        tor = built["torso"]
        folds = Folds([*tor["folds"].lines], [*tor["seams"]])
        chains = [F.to_sections(tor["P"]), densify(built["yoke"], 3)]
        tj = [(f"{nm}.{self.name}.sleeve.{n}", p[f"shoulder.{n}"], 0.32 * hh) for n in SIDES]
        if "skirt" in built:
            tj.append((f"{nm}.{self.name}.skirt", tor["P"][0].mean(axis=0), 0.5 * hh))
        blur = self.quilt * 1.2 if self.puff else 2.0
        out.append(self.surf(fig, "body", chains, tj, streak=False, decor=[folds.draw], shade_blur=blur))
        if "skirt" in built:
            low = built["skirt"]["P"]
            lf = Folds()
            if self.zip:
                lf.seams.append((_front_line(low, sk.R["pelvis"] @ Y), self.mat.line, 0.9, 0.7))
            lf.seams.append((F.ring_path(low, len(low) - 1, 0, KT - 1e-6, lift=0.2, n=KT + 1), self.mat.line, 0.7, 0.5))
            kf = _angle_rows(low, sk.R["pelvis"] @ Y)
            for dk in (-KT * 0.22, KT * 0.2, KT * 0.5):
                lf.lines.append((np.array([F.grid_line(low[i:i + 1], kf[i] + dk, lift=0.2)[0] for i in range(2, len(low))]), 0.35))
            out.append(self.surf(fig, "skirt", [F.to_sections(F.refine(low, built["skirt"]["cols"], gap=0.35))],
                                 [(f"{nm}.{self.name}.body", low[0].mean(axis=0), 0.5 * hh)],
                                 streak=False, decor=[lf.draw], open_end=True))
        for n, sl in built["sleeves"].items():
            out += self._sleeve_surfaces(sk, fig, n, sl)
        if self.collar:
            out += self._collar(sk, fig)
        return out

    def _sleeve_surfaces(self, sk, fig, n, sl):
        """Рукав — одна поверхность из двух цепочек (плечо, предплечье): прямая рука без шва на
        локте, у согнутой силуэт — объединение, залом нарисован складкой."""
        hh = sk.build.head_h
        nm = fig.name
        p = sk.p
        blur = self.quilt if self.puff else 1.5
        joins = [(f"{nm}.{self.name}.body", p[f"shoulder.{n}"], 0.32 * hh)]
        if self.sleeve >= 1.9:
            joins.append((f"{nm}.hand.{n}.palm", p[f"wrist.{n}"], 0.12 * hh))
        lines, seams = [], []
        for folds, sm in sl["decor"]:
            lines += folds.lines
            seams += sm
        fd = Folds(lines, seams)
        out = [self.surf(fig, f"sleeve.{n}", [F.to_sections(Pg) for Pg in sl["grids"]], joins, decor=[fd.draw],
                         open_end=True, lining=self.mat.deep, shade_blur=blur)]
        # Подкладка доходит точно до края рукава, иначе сбоку виден фон.
        Pl = sl["grids"][-1]
        c_end = FreeSection(Pl[-1])
        ax = unit(Pl[-1].mean(axis=0) - Pl[-3].mean(axis=0))
        disk = [c_end.moved(-ax * 0.85).scaled(0.92), c_end]
        lin = Mat(self.mat.deep, self.mat.deep, self.mat.line, self.mat.line, self.mat.line, gloss=0, edge=0, name="lining")
        out.append(self.surf(fig, f"lining.{n}", [disk], (), mat=lin, streak=False, line_w=0.0, over={}))
        return out

    def _sleeve(self, sk, fig, n):
        """Рукав одной стороны (поверхности деталей и подкладка) — для проверок."""
        ctx = Dress(sk, fig)
        sl = self._sleeve_shape(ctx, n, [])
        self._sleeve_decor(ctx, n, sl)
        return self._sleeve_surfaces(sk, fig, n, sl)

    def _collar(self, sk, fig):
        hh = sk.build.head_h
        nm = fig.name
        neck = rings(sk, "neck")
        R = sk.R["neck"]
        m = self.collar_mat or self.mat
        e = self.ease + self.puff * 0.5
        if self.collar in ("stand", "turtle"):
            hgt = 0.18 if self.collar == "stand" else 0.32
            base = neck[0].sec
            secs = [base.scaled(1, 1, e + 0.8, e + 0.8)]
            secs.append(base.moved(R @ Z * hgt * hh * 0.5).scaled(1, 1, e + 0.6, e + 0.6))
            secs.append(base.moved(R @ Z * hgt * hh).scaled(1, 1, e + 0.7, e + 0.7))
            return [self.surf(fig, "collar", [densify(secs, 2)], [(f"{nm}.{self.name}.body", sk.p["neck"], 0.3 * hh)],
                              mat=m, streak=False, open_end=True)]
        if self.collar == "fur":
            # Шалевый воротник: валик-тор вокруг основания шеи, лежит на плечах поверх плечевого пояса
            # вещи; спереди опускается мысом.
            up, fw, sd = sk.R["chest"] @ Z, sk.R["chest"] @ Y, sk.R["chest"] @ X
            nb = sk.p["neck"] + up * (0.05 * hh) + fw * (-0.03 * hh)
            rx, ry = 0.36 * hh + e, 0.33 * hh + e
            th = 0.11 * hh + e * 0.5
            phis = np.linspace(0, 2 * np.pi, 19)
            C = []
            for f in phis:
                front = max(0.0, np.sin(f)) ** 2
                C.append(nb + sd * np.cos(f) * rx * (1 - 0.35 * front) + fw * np.sin(f) * ry - up * (0.16 * hh * front))
            secs = []
            for i, f in enumerate(phis):
                tg = unit(C[(i + 1) % 18] - C[(i - 1) % 18])
                u = unit(ortho_part(up, tg))
                v = np.cross(tg, u)
                k = 1 - 0.3 * max(0.0, np.sin(f)) ** 2
                secs.append(Section(C[i], u * th * k, v * th * 1.25 * k))
            return [self.surf(fig, "collar", [secs], [(f"{nm}.{self.name}.body", sk.p["neck"], 0.3 * hh)],
                              mat=m, streak=False, decor=[_fur_tufts], self_occlude=True,
                              over={f"{nm}.": 0.6 * self.layer + 1.0})]
        if self.collar == "hood":
            c = sk.point("chest", v3(0, -0.42, 0.95) * hh)
            ax = sk.R["chest"] @ unit(v3(0, -0.4, 1))
            u = sk.R["chest"] @ X
            v = np.cross(ax, u)
            secs = [Section(c + ax * k * 0.18 * hh, u * w * 0.42 * hh, v * w * 0.2 * hh)
                    for k, w in ((-1, 0.5), (-0.4, 0.95), (0.3, 0.85), (0.9, 0.35))]
            return [self.surf(fig, "hood", [densify(secs, 2)], [(f"{nm}.{self.name}.body", c, 0.3 * hh)], streak=False)]
        return []


def _fur_tufts(leaf, p, cam, light):
    """Мех: короткие штрихи вдоль контура внутрь — ворс без шума по всей заливке."""
    from .look import brush_line, polys

    m = p.surf.mat
    rng = np.random.default_rng(11)
    for poly in polys(p.vis):
        L = poly.exterior.length
        n = int(L / 5)
        if n < 4:
            continue
        cx, cy = poly.centroid.x, poly.centroid.y
        for s in np.linspace(0, L, n, endpoint=False):
            q = poly.exterior.interpolate(s + rng.uniform(0, 3))
            d = np.array([cx - q.x, cy - q.y])
            d = d / (np.linalg.norm(d) + 1e-9)
            ln = rng.uniform(3, 7)
            pts = np.array([[q.x, q.y], [q.x + d[0] * ln + rng.uniform(-1.5, 1.5), q.y + d[1] * ln + rng.uniform(-1.5, 1.5)]])
            brush_line(leaf, pts, m.lit if rng.random() < 0.5 else m.shade, 1.1, 0.5, tin=0.1, tout=0.8)


@dataclass
class Pants(Garment):
    """Брюки: сиденье и две штанины, каждая — бедро и голень (разрез на колене). Ниже колена штанина
    висит почти прямо (не облегает икру), над обувью — залом. length — доля голени до низа (1 — до
    лодыжки), break_ — сколько ткани собирается над обувью, см."""

    ease: float = 1.2
    length: float = 1.0
    break_: float = 1.5
    cuff: bool = False

    def __post_init__(self):
        cov = ["leg.r.thigh", "leg.l.thigh"]
        if self.length >= 0.98:
            cov += ["leg.r.shin", "leg.l.shin"]
        self.covers = tuple(cov)

    def shape(self, ctx):
        sk = ctx.sk
        e = self.ease
        under = ctx.under(self)
        tor = rings(sk, "torso")
        gs = F.guide([r.sec for r in tor[0:5]], step=2.0, K_=KT, e1_hint=sk.R["pelvis"] @ X)
        Rs = F.envelope_around(F.envelope_along(gs.Rb + e, gs.s, 0.3), 0.3)
        seat = F.settle(gs.points(Rs), under + ctx.breasts(), gap=0.3)
        legs = {}
        tubes = [F.Tube.of_grid(seat, name=f"{self.name}.seat")]
        pieces = {"seat": seat}
        for n in SIDES:
            th = rings(sk, f"leg.{n}.thigh")
            sh = rings(sk, f"leg.{n}.shin")
            gt = F.guide([r.sec for r in cut(th, 1.0)], step=1.6, K_=KL)
            gn = F.guide([r.sec for r in cut(sh, min(1.02, self.length * 1.02), 0.0)], step=1.6, K_=KL)
            G = F.join(gt, gn)
            s_k = gt.s[-1]
            slope = np.where(G.s <= s_k, 0.3, 0.07)
            R = F.envelope_along(G.Rb + e, G.s, slope)
            R = F.envelope_around(R, 0.25)
            R = R + F.sag(G, 0.3 * e)
            ang, inner = bend(sk, f"hip.{n}", f"knee.{n}", f"ankle.{n}")
            kb = float(np.clip((ang - 15) / 90, 0, 1))
            if kb > 0:
                thz = F.thetas(KL)
                ain = np.array([G.angle_of(i, inner) for i in range(len(G.s))])
                cin = np.cos(thz[None, :] - ain[:, None])
                R = R + (0.45 * e + 0.3) * kb * F.bump(G.s, s_k, 6.0)[:, None] * np.maximum(cin, 0) ** 2
                R = R - 0.6 * e * kb * F.bump(G.s, s_k, 8.0)[:, None] * np.maximum(-cin, 0) ** 3
            if self.length >= 0.95:
                R = R + self.break_ * 0.35 * F.bump(G.s, G.s[-1] - 3.0, 2.6)[:, None]
                R[-1] += self.break_ * 0.3
            P = G.points(R)
            ik = int(np.argmin(np.abs(G.s - s_k)))
            rk = float(np.mean(np.linalg.norm(P[ik] - P[ik].mean(axis=0), axis=1)))
            a_th = unit(sk.p[f"knee.{n}"] - sk.p[f"hip.{n}"])
            a_sh = unit(sk.p[f"ankle.{n}"] - sk.p[f"knee.{n}"])
            cols = ctx.skin(f"leg.{n}.thigh", f"leg.{n}.shin", f"foot.{n}") + under
            Pt = F.settle(np.concatenate([P[:ik + 1], F.dome(P[ik], a_th, 0.85 * rk, n=4)]), cols, gap=0.3)
            Ps = F.settle(np.concatenate([F.dome(P[ik], -a_sh, 0.85 * rk, n=4, back=True), P[ik:]]), cols, gap=0.3)
            folds = [Folds(), Folds()]
            if kb > 0:
                for j, Pg in enumerate((Pt, Ps)):
                    s_rows = (np.r_[G.s[:ik + 1], np.full(4, s_k)] if j == 0 else np.r_[np.full(4, s_k), G.s[ik:]])
                    rows = [i for i in range(len(Pg)) if 1.5 < abs(s_rows[i] - s_k) < 10.0][::2]
                    folds[j].lines += _zigzag_arcs(Pg, rows, _angle_rows(Pg, inner), KL * 0.17, 0.3 + 0.6 * kb,
                                                   sign0=1 if j == 0 else -1)
                if ang > 40:
                    # натяжение спереди по бедру — длинная пологая складка
                    kf = _angle_rows(Pt, -inner + sk.R["pelvis"] @ X * SIDES[n] * 0.5)
                    i1 = ik - 1
                    i0 = max(1, int(ik * 0.3))
                    folds[0].lines.append((np.array([F.grid_line(Pt[i:i + 1], kf[i], lift=0.2)[0] for i in range(i0, i1)]), 0.3))
            hip_ang, hip_in = bend(sk, "neck", f"hip.{n}", f"knee.{n}")
            if hip_ang > 40:
                folds[0].lines += _zigzag_arcs(Pt, [3, 5], _angle_rows(Pt, hip_in), KL * 0.15, (hip_ang - 40) / 60)
            if self.length >= 0.95:
                m = len(Ps)
                folds[1].lines += _zigzag_arcs(Ps, [m - 3, m - 5], _angle_rows(Ps, sk.R[f"ankle.{n}"] @ Y), KL * 0.2, 0.3)
            if self.cuff:
                folds[1].seams.append((F.ring_path(Ps, len(Ps) - 3, 0, KL - 1e-6, lift=0.2, n=KL + 1), self.mat.deep, 0.8, 0.6))
            legs[n] = (Pt, Ps, folds)
            pieces[f"leg_up.{n}"] = Pt
            pieces[f"leg.{n}"] = Ps
            tubes += [F.Tube.of_grid(Pt, name=f"{self.name}.leg_up.{n}"), F.Tube.of_grid(Ps, name=f"{self.name}.leg.{n}")]
        ctx.wear(self, pieces, tubes)
        return {"seat": seat, "legs": legs}

    def draw(self, built, ctx):
        sk, fig = ctx.sk, ctx.fig
        hh = sk.build.head_h
        nm = fig.name
        p = sk.p
        out = [self.surf(fig, "seat", [F.to_sections(built["seat"])],
                         [(f"{nm}.{self.name}.leg_up.{n}", p[f"hip.{n}"], 0.4 * hh) for n in SIDES], streak=False)]
        for n, (Pt, Ps, folds) in built["legs"].items():
            out.append(self.surf(fig, f"leg_up.{n}", [F.to_sections(Pt)],
                                 [(f"{nm}.{self.name}.seat", p[f"hip.{n}"], 0.4 * hh),
                                  (f"{nm}.{self.name}.leg.{n}", p[f"knee.{n}"], 0.22 * hh)], decor=[folds[0].draw]))
            out.append(self.surf(fig, f"leg.{n}", [F.to_sections(Ps)],
                                 [(f"{nm}.{self.name}.leg_up.{n}", p[f"knee.{n}"], 0.22 * hh)],
                                 decor=[folds[1].draw], open_end=True))
        return out


def _waist_ring(ctx, extra, K_, under=(), gap=0.3):
    """Пояс юбки или фартука: кольцо по талии тела с запасом, вытолкнутое из того, что уже надето."""
    sk = ctx.sk
    w = rings(sk, "torso")[4].sec
    e1 = unit(ortho_part(sk.R["pelvis"] @ X, w.axis))
    e2 = np.cross(w.axis, e1)
    if np.dot(e2, sk.R["pelvis"] @ Y) < 0:
        e2 = -e2
        e1 = -e1
    R = F.ellipse_polar(w, e1, e2, F.thetas(K_)) + extra
    P = _ring_points(w.c, e1, e2, R)
    if under:
        P, _ = F.push(P, list(under), gap, iters=3)
    return P, w.c, e1, e2


@dataclass
class Skirt(Garment):
    """Юбка: пряди от пояса, под весом. Сидит на бёдрах, ниже свободно висит, у идущей — качается и
    обтекает колено, у сидящей — лежит на коленях и провисает между ними. length — доля длины ноги
    (0,5 — до колена, 0,9 — до щиколотки), flare — расширение к подолу, см; pleats — сколько крупных
    складок; gather — сборка у пояса (0 — гладкая, 0,5 — на 50 % больше ткани)."""

    layer: int = 1
    length: float = 0.75
    flare: float = 8.0
    ease: float = 1.5
    pleats: int = 7
    gather: float = 0.25

    def __post_init__(self):
        cov = []
        if self.length >= 0.5:
            cov += ["leg.r.thigh", "leg.l.thigh"]
        self.covers = tuple(cov)

    def build_order(self):
        return 1.4  # поверх брюк и голенищ сапог

    def shape(self, ctx):
        sk = ctx.sk
        rig = ctx.fig.rig
        under = ctx.under(self)
        top, c, e1, e2 = _waist_ring(ctx, self.ease, KD, under)
        leg = rig.bone["knee.r"] + rig.bone["ankle.r"]
        hip_drop = float(rig.rest["spine"][2] - rig.rest["hip.r"][2])
        length = hip_drop + self.length * leg
        rows = _rows_for(length, 2.5)
        s = np.cumsum(rows)
        q = np.clip((s - hip_drop * 1.15) / max(1e-6, length - hip_drop * 1.15), 0, 1)
        flare = 0.04 + self.flare / max(1.0, length - hip_drop) * 0.9 * q
        w0 = np.linalg.norm(np.roll(top, -1, axis=0) - top, axis=1)
        Cw = w0.sum()
        hipC = 2 * np.pi * float(np.sqrt(np.linalg.norm(rings(sk, "torso")[2].sec.u) * np.linalg.norm(rings(sk, "torso")[2].sec.v)) + self.ease + 1.0)
        Cs = np.where(s < hip_drop * 1.15, Cw + (hipC - Cw) * np.clip(s / (hip_drop * 1.15), 0, 1), hipC + 2 * np.pi * self.flare * q)
        Cs = Cs * (1 + self.gather * (0.35 + 0.65 * q))
        hoop = [w0 * (C / Cw) for C in Cs]
        cols = ctx.skin("torso") + ctx.legs() + under + ctx.world()
        X_ = F.drape(top, rows, cols, flare=flare, hoop=hoop, gap=0.4)
        X_ = F.hang(X_, rows, cols, hoop=hoop, gap=0.4)
        w = np.r_[0.0, q ** 1.4]
        X2 = ctx.lagged(self, "skirt", X_, w, omega=6.5, zeta=0.3)
        if X2 is not X_:
            X_ = relax(X2, rows, cols, hoop, gap=0.4)
        rest = np.array([w0 * (Cw / Cw)] + hoop)
        X_, valleys, A = _flutes(X_, rest, self.pleats + 2, q_rows=np.r_[0.0, q], cols=cols)
        ctx.wear(self, {"skirt": X_}, [F.Tube.of_grid(X_, cap=(False, True), name=self.name)])
        return {"P": X_, "valleys": valleys, "amp": A, "q": np.r_[0.0, q], "cols": cols}

    def draw(self, built, ctx):
        fig = ctx.fig
        P = built["P"]
        folds = Folds()
        q = built["q"]
        i0 = int(np.searchsorted(q, 0.05))
        for k, a in built["valleys"]:
            amp = float(np.mean(built["amp"][i0:, int(k) % P.shape[1]]))
            if amp > 0.25:
                folds.lines.append((F.grid_line(P, k, i0, len(P), lift=0.15), float(np.clip(amp / 2.5, 0.25, 1.0))))
        folds.seams.append((F.ring_path(P, len(P) - 1, 0, KD - 1e-6, lift=0.25, n=KD + 1), self.mat.line, 0.7, 0.5))
        folds.seams.append((F.ring_path(P, 1, 0, KD - 1e-6, lift=0.2, n=KD + 1), self.mat.deep, 0.6, 0.45))
        Pd = F.refine(P, built["cols"], gap=0.3)
        return [self.surf(fig, "", [F.to_sections(Pd)], (), streak=False, decor=[folds.draw], open_end=True,
                          shade_blur=1.5)]


def _flutes(P, rest, count, q_rows, cols, scale=0.6):
    """Лишняя ткань по кругу (сжатие против выкройки) уходит в волны-складки, привязанные к ткани:
    гребни на тех же нитях в каждом кадре, на натянутом (колено) — гладко."""
    S, K_, _ = P.shape
    strain = F.hoop_strain(P, rest)
    strain = F.smooth_ring(strain, n=2)
    circ = np.linalg.norm(np.roll(P, -1, axis=1) - P, axis=2).sum(axis=1)
    lam = (circ / count)[:, None]
    A = F.flute_amp(strain, lam) * scale
    A = np.minimum(A, 0.16 * lam) * np.clip(np.asarray(q_rows) * 4, 0, 1)[:, None]
    u = np.arange(K_) / K_
    wav = np.sin(2 * np.pi * count * u + 0.6 * np.sin(2 * np.pi * 2 * u + 1.1) + 0.3 * np.sin(2 * np.pi * 3 * u + 2.4))
    C = P.mean(axis=1, keepdims=True)
    ax = np.zeros((S, 3))
    ax[1:-1] = C[2:, 0] - C[:-2, 0]
    ax[0] = C[1, 0] - C[0, 0]
    ax[-1] = C[-1, 0] - C[-2, 0]
    ax = F.unit_rows(ax)
    rel = P - C
    rel = rel - ax[:, None, :] * np.einsum("skx,sx->sk", rel, ax)[..., None]
    rad = F.unit_rows(rel)
    Q = P + rad * (A * wav[None, :])[..., None]
    Q, _ = F.push(Q, cols, 0.25, iters=1)
    uf = np.linspace(0, 1, 720, endpoint=False)
    wf = np.sin(2 * np.pi * count * uf + 0.6 * np.sin(2 * np.pi * 2 * uf + 1.1) + 0.3 * np.sin(2 * np.pi * 3 * uf + 2.4))
    mins = [(uf[i] * K_, wf[i]) for i in range(720) if wf[i] < wf[i - 1] and wf[i] <= wf[(i + 1) % 720]]
    return Q, mins, A


@dataclass
class Apron(Garment):
    """Фартук (престилка): лист ткани от пояса спереди, пряди под весом. Лежит на юбке и бёдрах, у
    наклонившейся отвисает вперёд, у идущей качается от коленей. Тесёмка пояса — кольцом по талии.
    length — доля длины ноги от бедра, width — доля ширины бёдер, trim — цвет вышивки у низа."""

    layer: int = 3
    length: float = 0.55
    width: float = 1.0
    trim: object = None

    def shape(self, ctx):
        sk = ctx.sk
        rig = ctx.fig.rig
        hh = sk.build.head_h
        under = ctx.under(self)
        Kp = 13
        band, c, e1, e2 = _waist_ring(ctx, 1.2, KS, under, gap=0.25)
        hw = 0.62 * hh * self.width
        Rw = float(np.mean(np.linalg.norm(band - c, axis=1)))
        half = min(np.pi * 0.42, hw / max(Rw, 1e-6))
        ang = np.pi / 2 + np.linspace(half, -half, Kp)  # спереди (+y), справа налево по лицу
        R0 = F.ellipse_polar(rings(sk, "torso")[4].sec, e1, e2, ang) + 1.6
        top = c + np.outer(np.cos(ang) * R0, e1) + np.outer(np.sin(ang) * R0, e2)
        top, _ = F.push(top, under, 0.35, iters=3)
        leg = rig.bone["knee.r"] + rig.bone["ankle.r"]
        hip_drop = float(rig.rest["spine"][2] - rig.rest["hip.r"][2])
        length = hip_drop + self.length * leg * 0.8
        rows = _rows_for(length, 2.5)
        q = np.cumsum(rows) / rows.sum()
        gap0 = np.linalg.norm(np.diff(top, axis=0), axis=1)
        hoop = [np.r_[gap0 * (1.0 + 0.12 * qq), 1e3] for qq in q]
        fw = sk.R["pelvis"] @ Y
        cols = under + ctx.skin("torso") + ctx.legs() + ctx.world()
        X_ = F.drape(top, rows, cols, flare=0.04, hoop=hoop, gap=0.45, out_dir=fw, sheet=True)
        X_ = F.hang(X_, rows, cols, hoop=hoop, sheet=True, gap=0.45)
        w = np.r_[0.0, q ** 1.2]
        X2 = ctx.lagged(self, "apron", X_, w, omega=6.0, zeta=0.28)
        if X2 is not X_:
            X_ = relax(X2, rows, cols, hoop, sheet=True, gap=0.45)
        ring = F.sheet_ring(X_, thick=0.4, normal=fw)
        b_ax = rings(sk, "torso")[4].sec.axis
        strap = np.array([band - b_ax * 1.4, band, band + b_ax * 1.4])
        strap = np.array([F.push(r, under, 0.3, iters=2)[0] for r in strap])
        ctx.wear(self, {"apron": X_}, [F.Tube.of_grid(strap, name=f"{self.name}.band")])
        return {"P": X_, "ring": ring, "strap": strap}

    def draw(self, built, ctx):
        fig = ctx.fig
        P, ring = built["P"], built["ring"]
        folds = Folds()
        Kp = P.shape[1]
        for k, a in ((Kp * 0.3, 0.4), (Kp * 0.55, 0.35), (Kp * 0.78, 0.3)):
            folds.lines.append((F.grid_line(P, k, int(len(P) * 0.3), len(P), lift=0.3), a))
        if self.trim is not None:
            for i in (len(P) - 4, len(P) - 6):
                line = np.array([F.grid_line(P[i:i + 1], k, lift=0.3)[0] for k in np.linspace(0.5, Kp - 1.5, 14)])
                folds.seams.append((line, self.trim, 1.6, 0.9))
        out = [self.surf(fig, "", [F.to_sections(ring)], (), streak=False, decor=[folds.draw],
                         over={f"{fig.name}.": 0.6 * self.layer + 1.0}, shade_blur=1.0)]
        out.append(self.surf(fig, "band", [F.to_sections(built["strap"])], (), streak=False,
                             over={f"{fig.name}.": 0.6 * self.layer + 1.2}))
        return out


@dataclass
class Belt(Garment):
    """Пояс (широкий тканый): кольцо по талии поверх того, что надето, — обхватывает вещь, а не тело."""

    width: float = 6.0
    ease: float = 3.0
    layer: int = 4

    def shape(self, ctx):
        sk = ctx.sk
        under = ctx.under(self)
        w = rings(sk, "torso")[4].sec
        ax = w.axis
        out = []
        for z, k in ((-0.5, 0.25), (-0.35, 0.6), (0.0, 0.7), (0.35, 0.6), (0.5, 0.25)):
            P, _, _, _ = _waist_ring(ctx, 0.6, KT, (), 0.0)
            P = P + ax * (z * self.width)
            P, _ = F.push(P, under, 0.25 + k * 0.5, iters=3)
            out.append(P)
        P = F.smooth_ring(np.array(out), n=1, w=0.2)
        ctx.wear(self, {"belt": P}, [F.Tube.of_grid(P, name=self.name)])
        return {"P": P}

    def draw(self, built, ctx):
        P = built["P"]
        folds = Folds()
        for i in (1, 3):
            folds.seams.append((F.ring_path(P, i, 0, KT - 1e-6, lift=0.2, n=KT + 1), self.mat.lit, 0.6, 0.4))
        return [self.surf(ctx.fig, "", [F.to_sections(P)], (), streak=False, decor=[folds.draw])]


# ------------------------------------------------------------------ голова
def _head_to(sk):
    hh = sk.build.head_h
    p0, R = sk.p["head"], sk.R["head"]
    return (lambda q: p0 + R @ (np.asarray(q, float) * hh)), R, hh


@dataclass
class Kerchief(Garment):
    """Платок, повязанный под подбородком. Длинный край идёт рамкой вокруг лица (лоб над бровями,
    щёки перед ушами, под подбородком — узел), ткань облегает темя, с затылка свободно спадает
    уголком на спину и качается; два конца висят из узла.

    Кольца — по высоте головы. Вырез для лица в каждом кольце — точная дуга: край идёт ровно
    через узлы сетки (без ступенек), передняя часть кольца уходит внутрь головы за лицо.
    top — высота края на лбу (в hh от центра головы), width — ширина выреза, tail — длина уголка."""

    top: float = 0.5
    width: float = 1.0
    tail: float = 0.55
    ease: float = 0.045
    layer: int = 3

    KA, KF = 30, 6  # узлы дуги вокруг затылка и узлы внутренней части выреза

    def __post_init__(self):
        self.covers = ("hair", "ear.r", "ear.l")

    # ---------------- вырез
    def _gamma(self, z):
        """Половина угла выреза (от направления вперёд) на высоте z: у лба край почти прямой,
        у щёк — перед ушами, к подбородку сходится."""
        zs = np.array([-0.2, -0.05, 0.1, 0.3, 0.45])
        gs = np.radians([38, 48, 57, 60, 58]) * self.width
        g = np.interp(z, zs, gs)
        arch = np.clip((self.top - np.asarray(z)) / 0.09, 0, 1) ** 0.3
        return g * arch

    @staticmethod
    def _skull_row(z):
        from .head import SKULL

        sk_z = np.array([r[0] for r in SKULL])
        zz = float(np.clip(z, sk_z[0], sk_z[-1]))
        yc = np.interp(zz, sk_z, [r[1] for r in SKULL])
        w = np.interp(zz, sk_z, [r[2] for r in SKULL])
        d = np.interp(zz, sk_z, [r[3] for r in SKULL])
        if z < -0.14:  # ниже челюсти ткань идёт к шее, а не по подбородку
            q = min(1.0, (-0.14 - z) / 0.28)
            yc, w, d = 0.07 - 0.07 * q, 0.28 - 0.06 * q, 0.38 - 0.1 * q
        return yc, w, d

    @staticmethod
    def _polar(a, yc, w, d):
        """Расстояние от оси головы до эллипса ряда по направлению a (x = cos a, y = sin a)."""
        c, s = np.cos(a), np.sin(a)
        qa = c * c / (w * w) + s * s / (d * d)
        qb = s * yc / (d * d)
        qc = yc * yc / (d * d) - 1
        return (qb + np.sqrt(np.maximum(qb * qb - qa * qc, 0))) / qa

    def _shell(self, zs, A):
        """Полярные радиусы оболочки (len(zs), len(A)): череп + припуск, узел волос под тканью на
        затылке; ниже затылка сзади ткань висит, а не уходит вслед за черепом к шее."""
        back = np.maximum(0, -np.sin(A))
        hang = back ** 4  # свободно висит только середина затылка, бока тянутся к узлу
        z_d, top = 0.6, 0.755
        yc, w, d = self._skull_row(z_d)
        r_d = self._polar(A, yc, w, d) + self.ease
        out = []
        for z in zs:
            e = self.ease + 0.055 * np.exp(-((z - 0.4) / 0.17) ** 2) * back ** 2
            if z > z_d:  # темя — мягкий купол, ткань не повторяет острую макушку черепа
                out.append(r_d * np.sqrt(max(0.0, 1 - ((z - z_d) / (top - z_d)) ** 2)) + (e - self.ease))
                continue
            yc, w, d = self._skull_row(z)
            out.append(self._polar(A, yc, w, d) + e)
        Rr = np.array(out)
        slope = 0.25 + 2.6 * (1 - hang) ** 2
        for j in range(1, len(zs)):
            if zs[j] < 0.15:
                Rr[j] = np.maximum(Rr[j], Rr[j - 1] - slope * (zs[j - 1] - zs[j]))
        return Rr

    def _ring(self, A, Rrow, z, gam):
        """Кольцо: дуга вокруг затылка от края до края + внутренняя часть выреза за лицом."""
        KA, KF = self.KA, self.KF
        g = max(float(gam), 1e-3)
        a = np.pi / 2 + g + (2 * np.pi - 2 * g) * np.linspace(0, 1, KA)
        r = np.interp(np.mod(a, 2 * np.pi), A, Rrow, period=2 * np.pi)
        z = np.broadcast_to(z, a.shape) if np.ndim(z) == 0 else np.interp(np.mod(a, 2 * np.pi), A, z, period=2 * np.pi)
        arc = np.stack([np.cos(a) * r, np.sin(a) * r, z], axis=1)
        p0, p1 = arc[-1], arc[0]  # правый край → левый край
        s = np.linspace(0, 1, KF + 2)[1:-1]
        chord = p0[None] * (1 - s[:, None]) + p1[None] * s[:, None]
        D = min(0.3, 1.2 * float(np.linalg.norm(p1 - p0)))
        inner = chord - np.array([0, 1.0, 0]) * (D * np.sin(np.pi * s) ** 0.7)[:, None]
        return np.vstack([arc, inner])

    def _hem_z(self, a):
        da = np.angle(np.exp(1j * (a + np.pi / 2)))
        return -0.42 - self.tail * np.maximum(0, 1 - np.abs(da) / (0.3 * np.pi))

    def shape(self, ctx):
        sk = ctx.sk
        to, R, hh = _head_to(sk)
        A = np.linspace(0, 2 * np.pi, 181)[:-1]
        z_hood = np.r_[0.752, 0.74, 0.72, 0.695, 0.665, 0.632, 0.6, 0.56, self.top + 0.025,
                       np.linspace(self.top, self.top - 0.08, 7)[1:], np.linspace(self.top - 0.11, -0.2, 10)]
        Rr = self._shell(z_hood, A)
        rows = [self._ring(A, Rr[j], z, self._gamma(z)) for j, z in enumerate(z_hood)]
        n_h = len(rows)
        # Низ: от уровня челюсти ткань спадает к подолу — сзади уголком, спереди уходит под подбородок к узлу.
        g0 = float(self._gamma(-0.2))
        n_b = 6
        back = np.maximum(0, -np.sin(A))
        pull = 0.35 * (1 - back ** 4) ** 2
        for t in np.linspace(0, 1, n_b + 1)[1:]:
            z_a = -0.2 + (self._hem_z(A) + 0.2) * t
            r_a = Rr[-1] * (1 - pull * t)
            rows.append(self._ring(A, r_a, z_a, g0 + (np.radians(22) - g0) * t))
        L = np.array(rows)
        P = np.array([[to(q) for q in r] for r in L])
        # Уголок сзади висит по мировой вертикали, а не по оси головы: при наклоне головы он падает
        # вниз на спину, а не задирается вслед за затылком.
        Q0 = P[n_h - 1]
        a_k = np.mod(np.arctan2(L[n_h - 1][:, 1], L[n_h - 1][:, 0]), 2 * np.pi)
        hk = np.interp(a_k, A, back ** 4, period=2 * np.pi)[None, :, None]
        dl = np.linalg.norm(P[n_h:] - Q0[None], axis=2, keepdims=True)
        P[n_h:] = P[n_h:] * (1 - hk) + (Q0[None] + F.GRAVITY * dl) * hk
        under = ctx.under(self)
        cols = ctx.skin("neck", "torso", "yoke") + ctx.breasts() + under
        P = F.settle(P, ctx.skin("neck") + under, gap=0.3, smooth=1)
        # подол с уголком качается
        Ph = P[n_h - 1:]
        w = np.r_[0.0, np.linspace(0, 1, n_b + 1)[1:] ** 1.3]
        Ph2 = ctx.lagged(self, "hem", Ph, w, omega=7.0, zeta=0.3)
        if Ph2 is not Ph:
            Ph2 = F.settle(Ph2, cols, gap=0.3, smooth=1)
        else:
            Ph2 = F.settle(Ph, cols, gap=0.3, smooth=1)
        P = np.concatenate([P[:n_h - 1], Ph2])
        # узел и концы под подбородком
        knot_c = to((0.0, 0.24, -0.44))
        knot = [Section(to((0, 0.2, -0.39)), R @ X * 0.075 * hh, R @ Y * 0.06 * hh),
                Section(to((0, 0.235, -0.44)), R @ X * 0.095 * hh, R @ Y * 0.07 * hh),
                Section(to((0, 0.24, -0.49)), R @ X * 0.06 * hh, R @ Y * 0.05 * hh)]
        ends = []
        fw = R @ Y
        cols_e = ctx.skin("neck", "torso") + ctx.breasts() + under
        n_e = 5
        for sgn in (1, -1):
            top = np.array([to((sgn * 0.035 + x, 0.25, -0.49)) for x in np.linspace(-0.045, 0.045, 5)])
            seg = np.linalg.norm(np.diff(top, axis=0), axis=1)
            hoop = [np.r_[seg * max(0.12, 1 - 0.85 * (j + 1) / n_e), 1e3] for j in range(n_e)]
            E = F.drape(top, np.full(n_e, 0.065 * hh), cols_e, flare=0.25, hoop=hoop, gap=0.3,
                        out_dir=fw + R @ X * sgn * 0.6, sheet=True)
            E = ctx.lagged(self, f"end{sgn}", E, np.linspace(0, 1, len(E)) ** 1.2, omega=9.0, zeta=0.3)
            mid = E.mean(axis=1, keepdims=True)
            k = (np.arange(n_e + 1) / n_e)[:, None, None] ** 1.4 * 0.8
            E = E * (1 - k) + mid * k
            ends.append(F.sheet_ring(E, thick=0.3, normal=fw))
        ctx.wear(self, {"head": P}, [F.Tube.of_grid(P[:n_h], name=f"{self.name}.head")])
        open_rows = [j for j, z in enumerate(z_hood) if self._gamma(z) > 0.02] + list(range(n_h, len(P)))
        return {"P": P, "knot": knot, "ends": ends, "knot_c": knot_c, "n_h": n_h, "open": open_rows}

    def draw(self, built, ctx):
        sk, fig = ctx.sk, ctx.fig
        nm = fig.name
        P = built["P"]
        n_h = built["n_h"]
        KA = self.KA
        folds = Folds()
        to, R, hh = _head_to(sk)
        rows = built["open"]
        i0 = rows[0]
        # кромка вокруг лица: подвёрнутый край — тёмная полоска и светлый отблеск у самого края
        for k, sgn in ((0, 1), (KA - 1, -1)):
            edge = P[i0:, k]
            inward = P[i0:, k + sgn * 2] - edge
            folds.seams.append((edge + inward * 0.35, self.mat.deep, 1.6, 0.35))
            folds.seams.append((edge + inward * 0.12, self.mat.sheen or self.mat.lit, 0.9, 0.3))
        # складки: от узла вверх по щекам и с затылка к уголку
        for k, a in ((3, 0.5), (6, 0.35), (KA - 4, 0.5), (KA - 7, 0.35)):
            folds.lines.append((F.grid_line(P, k, n_h - 6, len(P) - 1, lift=0.3), a))
        for k in (KA // 2 - 5, KA // 2 + 5, KA // 2 - 2, KA // 2 + 2):
            folds.lines.append((F.grid_line(P, k, n_h - 4, len(P) - 1, lift=0.3), 0.35))
        # С лицом платок спорит слабо (край лежит на щеке), с одеждой под ним — как слой поверх.
        over = {f"{nm}.": 0.8, f"{nm}.hair": 3.0,
                **{f"{nm}.{g.name}": 0.6 * self.layer for g in fig.garments if g is not self and g.build_order() < self.build_order()}}
        out = [self.surf(fig, "", [F.to_sections(P)], (), streak=False, decor=[folds.draw], over=over)]
        out.append(self.surf(fig, "knot", [densify(built["knot"], 2)] + [F.to_sections(E) for E in built["ends"]], (),
                             streak=False, over={**over, f"{nm}.{self.name}": 1.0}))
        return out


@dataclass
class Hat(Garment):
    """Шапка в системе головы. kind: 'kalpak' (меховой калпак), 'beanie' (вязаная с помпоном),
    'ushanka', 'cap' (кепка)."""

    kind: str = "beanie"
    trim: object = None  # мат отворота / помпона / меха
    layer: int = 4

    def shape(self, ctx):
        ctx.wear(self)
        return None

    def draw(self, built, ctx):
        from .head import SKULL

        sk, fig = ctx.sk, ctx.fig
        to, R, hh = _head_to(sk)
        nm = fig.name
        over = {f"{nm}.": 1.0, f"{nm}.hair": 3.0}
        trim = self.trim or self.mat
        out = []
        if self.kind == "kalpak":
            secs = []
            for z, k in ((0.36, 1.0), (0.5, 1.03), (0.75, 1.0), (0.98, 0.93), (1.08, 0.75), (1.12, 0.3)):
                secs.append(Section(to((0, -0.06, z)), R @ X * 0.42 * k * hh, R @ Y * 0.55 * k * hh))
            out.append(self.surf(fig, "", [densify(secs, 2)], (), streak=False, over=over, decor=[_fur_tufts]))
            return out
        dome = []
        for z, y, w, d in SKULL[::-1]:
            if z < 0.38:
                continue
            dome.append(Section(to((0, y - 0.02, z + 0.02)), R @ X * (w + 0.05) * hh, R @ Y * (d + 0.05) * hh))
        dome = dome[::-1]
        if self.kind == "beanie":
            dome += [Section(to((0, -0.08, 0.86)), R @ X * 0.1 * hh, R @ Y * 0.12 * hh)]
            cuff = [Section(to((0, -0.03, z)), R @ X * 0.43 * hh, R @ Y * 0.58 * hh) for z in (0.36, 0.5)]
            folds = Folds()
            ch = densify(dome, 3)
            for a in np.linspace(0, 2 * np.pi, 28, endpoint=False):
                folds.seams.append((np.array([on_ring(s, a, 0.15) for s in ch[:int(len(ch) * 0.85)]]), self.mat.deep, 0.5, 0.3))
            out.append(self.surf(fig, "", [ch], (), streak=False, over=over, decor=[folds.draw]))
            out.append(self.surf(fig, "cuff", [cuff], (), mat=trim, streak=False, over={**over, f"{nm}.{self.name}": 0.8}))
            pc = to((0, -0.1, 0.98))
            pom = [Section(pc + R @ Z * k * 0.14 * hh, R @ X * w * 0.15 * hh, R @ Y * w * 0.15 * hh)
                   for k, w in ((-0.9, 0.4), (-0.4, 0.95), (0.3, 0.95), (0.85, 0.45))]
            out.append(self.surf(fig, "pompom", [densify(pom, 2)], (), mat=trim, streak=False, over=over, decor=[_fur_tufts]))
            return out
        if self.kind == "ushanka":
            out.append(self.surf(fig, "", [densify(dome + [Section(to((0, -0.07, 0.8)), R @ X * 0.12 * hh, R @ Y * 0.15 * hh)], 3)],
                                 (), streak=False, over=over))
            for s in (1, -1):
                flap = [Section(to((s * 0.42, -0.05, z)), R @ Y * w * hh, R @ X * 0.05 * hh) for z, w in ((0.42, 0.3), (0.15, 0.26), (-0.08, 0.18))]
                out.append(self.surf(fig, f"flap.{'r' if s > 0 else 'l'}", [densify(flap, 2)], (), mat=trim, streak=False,
                                     over=over, decor=[_fur_tufts]))
            brim = [Section(to((0, 0.38, z)), R @ X * 0.4 * hh, R @ Y * 0.09 * hh) for z in (0.45, 0.62)]
            out.append(self.surf(fig, "brim", [brim], (), mat=trim, streak=False, over={**over, f"{nm}.{self.name}": 1.0},
                                 decor=[_fur_tufts]))
            return out
        if self.kind == "cap":
            out.append(self.surf(fig, "", [densify(dome, 3)], (), streak=False, over=over))
            visor = [Section(to((0, 0.45 + k * 0.14, 0.44 - k * 0.02)), R @ X * w * hh, R @ Z * 0.015 * hh)
                     for k, w in ((0, 0.3), (0.6, 0.3), (1, 0.22))]
            out.append(self.surf(fig, "visor", [densify(visor, 2)], (), streak=False, over={**over, f"{nm}.{self.name}": 1.0}))
            return out
        raise KeyError(self.kind)


# ------------------------------------------------------------------ перчатки
KNIT_DARK = Mat("6a6878", "4b4858", "35323f", "221f2b", "100e16", bounce="5b5868", sheen="a9a4b8", gloss=0.04, wrap=0.18, name="knit")


def _courses(chain, step):
    """Кольца сечений цепочки через каждые step см вдоль неё — ряды вязки."""
    P = [np.asarray(sec.points(), float) for sec in chain]
    if len({len(q) for q in P}) != 1:
        return P
    P = np.array(P)
    mids = P.mean(axis=1)
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(mids, axis=0), axis=1))])
    out = []
    for s in np.arange(step * 0.5, run[-1], step):
        i = min(int(np.searchsorted(run, s, side="right")) - 1, len(P) - 2)
        u = (s - run[i]) / max(run[i + 1] - run[i], 1e-9)
        out.append(P[i] * (1 - u) + P[i + 1] * u)
    return out


def _knit(leaf, p, cam, light):
    """Петли вязки: поперечные ряды по пальцам и ладони, светлый ворс по краю на свету."""
    s, m = p.surf, p.surf.mat
    mid = np.mean([sec.c for sec in s.sections()], axis=0)
    k = float(cam.scale_at(mid))
    step = s.tags.get("course", 0.3)
    if step * k < 3.5:
        return  # мельче трёх пикселей ряды сливаются в серое — оставляем чистый тон
    w = float(np.clip(0.07 * k, 0.5, 2.6))
    for chain in s.chains:
        for ring in _courses(chain, step):
            ring = np.vstack([ring, ring[:1]])
            surface_line(leaf, p, cam, ring, m.deep, w, 0.17, tin=0.3, tout=0.3, tol=1.2)
            off = ring + unit(v3(light.key)) * step * 0.35
            surface_line(leaf, p, cam, off, m.sheen or m.lit, w * 0.55, 0.07, tin=0.4, tout=0.4, tol=1.2)


@dataclass
class Gloves(Garment):
    """Вязаные перчатки. Кисть та же — фаланги, хват и касания из Hand, — но из ткани: без ногтей и
    складок кожи, с рядами петель; манжета резинкой от запястья уходит под рукав (надевается до верха)."""

    name: str = "gloves"
    mat: object = KNIT_DARK
    cuff: float = 0.32  # доля предплечья под манжетой
    ease: float = 0.5
    course: float = 0.42  # шаг рядов вязки, см

    def __post_init__(self):
        self.covers = ("hand.r", "hand.l")

    def build_order(self):
        return 1.4

    def shape(self, ctx):
        sk = ctx.sk
        parts, tubes = {}, []
        for n in SIDES:
            rs = rings(sk, f"arm.{n}.fore", ease=self.ease)
            cuff = [r.sec for r in cut(rs, 1.0, 1.0 - self.cuff)]
            parts[n] = cuff
            tubes.append(F.Tube.of_sections(cuff, name=f"{self.name}.cuff.{n}"))
        ctx.wear(self, {}, tubes)
        return parts

    def draw(self, parts, ctx):
        from .hand import _finger_marks, _palm_marks, hand_surfaces

        sk, fig = ctx.sk, ctx.fig
        nm = fig.name
        geos = getattr(fig, "last_geos", {}) or {}
        out = []
        for n, cuff in parts.items():
            cname = f"{nm}.{self.name}.cuff.{n}"
            folds = Folds()
            ch = densify(cuff, 3)
            P = np.array([sec.points() for sec in ch])
            for kk in range(0, P.shape[1], 2):
                folds.lines.append((F.grid_line(P, kk, 0, len(ch) - 1, lift=0.12), 0.35))
            folds.seams.append((np.vstack([P[0], P[0][:1]]), self.mat.deep, 1.3, 0.6))
            out.append(self.surf(fig, f"cuff.{n}", [ch], (), streak=False, decor=[folds.draw], open_end=False))
            geo = geos.get(n)
            if geo is None:
                continue
            hs = hand_surfaces(geo, self.mat, name=f"{nm}.{self.name}.hand.{n}", group=f"{nm}.{self.name}.hand.{n}",
                               joins=((cname, sk.p[f"wrist.{n}"], 0.14 * sk.build.head_h),))
            for h in hs:
                h.decor = [d for d in h.decor if d not in (_finger_marks, _palm_marks)] + [_knit]
                h.tags["course"] = self.course
                h.over = self.over(fig)
            out += hs
        return out


# ------------------------------------------------------------------ обувь
@dataclass
class Shoes(Garment):
    """Обувь. kind: 'sneaker', 'boot' (до щиколотки), 'tall' (сапог до колена), 'valenki'.
    Низкую обувь надевают до брюк (штанина ложится на неё), голенища — после (брюки заправлены)."""

    kind: str = "sneaker"
    sole: object = None
    ease: float = 0.9

    def __post_init__(self):
        self.covers = ("foot.r", "foot.l")
        if self.kind in ("tall", "valenki"):
            self.covers += ("leg.r.shin", "leg.l.shin")

    def build_order(self):
        return 1.2 if self.kind in ("tall", "valenki") else 0.5

    def shape(self, ctx):
        sk = ctx.sk
        under = ctx.under(self)
        e = self.ease * (1.6 if self.kind == "valenki" else 1.0)
        parts = {}
        tubes = []
        for n in SIDES:
            foot = [r.sec for r in rings(sk, f"foot.{n}", ease=e)]
            chains = [densify(foot, 3)]
            if self.kind != "sneaker":
                top = {"boot": 0.78, "tall": 0.12, "valenki": 0.1}[self.kind]
                sh = rings(sk, f"leg.{n}.shin", ease=e + 0.4)
                shaft = [r.sec for r in cut(sh, 1.02, top)]
                shaft[0] = shaft[0].scaled(1, 1, 0.8, 0.8)
                # голенище поверх заправленной штанины: радиус не меньше того, что под ним
                if under:
                    P = np.array([s.points() for s in shaft])
                    P, _ = F.push(P, under, 0.35, iters=2)
                    shaft_ch = F.to_sections(P)
                    chains.append(_densify_free(shaft_ch))
                else:
                    chains.append(densify(shaft, 3))
            parts[n] = (foot, chains)
            tubes += [F.Tube.of_sections(foot, name=f"{self.name}.{n}")]
            if len(chains) > 1:
                tubes.append(F.Tube.of_grid(np.array([s.points() for s in chains[1]]), name=f"{self.name}.shaft.{n}"))
        ctx.wear(self, {}, tubes)
        return parts

    def draw(self, parts, ctx):
        sk, fig = ctx.sk, ctx.fig
        nm = fig.name
        out = []
        for n, (foot, chains) in parts.items():
            folds = Folds()
            if self.kind == "sneaker":
                ch = chains[0]
                up = sk.R[f"ankle.{n}"] @ Z
                for k in range(3):
                    s = ch[int(len(ch) * (0.35 + k * 0.1))]
                    a = angle_of(s, up)
                    folds.seams.append((np.array([on_ring(s, a + d, 0.3) for d in np.linspace(-0.5, 0.5, 5)]), WHITE_SOLE.lit, 1.0, 0.8))
            if self.kind == "valenki":
                ch = np.array([s.points() for s in chains[1]])
                for kk, a in ((KS * 0.16, 0.3), (KS * 0.38, 0.3), (KS * 0.67, 0.3)):
                    folds.lines.append((F.grid_line(ch, kk * ch.shape[1] / KS, 1, len(ch) - 2, lift=0.2), a))
            tucked = self.kind in ("tall", "valenki")
            out.append(self.surf(fig, f"{n}", chains, (), streak=False, decor=[folds.draw], open_end=False,
                                 over={f"{nm}.": 1.2 if tucked else 0.6}))
            sole = []
            for s in foot:
                down = sk.R[f"ankle.{n}"] @ (-Z)
                c = s.c + down * (np.linalg.norm(s.v) * 0.8)
                sole.append(Section(c, s.u * 1.06, unit(s.v) * 0.9))
            sole_m = self.sole or (WHITE_SOLE if self.kind == "sneaker" else Mat(self.mat.shade, self.mat.deep, self.mat.line, self.mat.line, self.mat.line, gloss=0.05, edge=0.2, name="sole"))
            out.append(self.surf(fig, f"sole.{n}", [densify(sole, 2)], (), mat=sole_m, streak=False,
                                 over={f"{nm}.": 0.4}))
        return out


def _densify_free(chain, per=3):
    return densify(chain, per)


# ------------------------------------------------------------------ одеть фигуру
def dress(fig, sk, t=0.0, history=None, env=(), dynamic=True):
    """Все вещи фигуры в позе sk: собираются от нижнего слоя к верхнему, каждая — поверх надетых."""
    ctx = Dress(sk, fig, t, history, list(env), dynamic=dynamic)
    out = []
    order = sorted(fig.garments, key=lambda x: x.build_order())
    for g in order:
        surfs = g.draw(g.shape(ctx), ctx)
        _layer_over(fig, g, surfs, order)
        out += surfs
    fig.last_dress = ctx
    return out


def _layer_over(fig, g, surfs, order):
    """Кто кого закрывает при касании — по порядку одевания: вещь поверх тех, что надеты раньше
    (с её общим запасом), и не спорит с надетыми позже (юбка поверх голенищ, а не наоборот).
    Частные ключи, заданные самой вещью, остаются."""
    nm = fig.name
    for s in surfs:
        if not s.over:
            continue
        over = dict(s.over)
        base = over.get(f"{nm}.", 0.0)
        for g2 in order:
            if g2 is g:
                continue
            key = f"{nm}.{g2.name}"
            if key in s.over:
                continue
            over[key] = base if g2.build_order() < g.build_order() else 0.0
        s.over = over
