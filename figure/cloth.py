"""Одежда: оболочки поверх тела по тем же кольцам, что и само тело (body.rings с запасом ease).

Почему так: в сценах 2–3 одежда рисовалась отдельными контурами поверх фигуры и при повороте
съезжала с тела. Здесь рукав — это кольца руки плюс запас, штанина — кольца ноги плюс запас,
поэтому вещь сидит по позе всегда, с любого ракурса, а складки выводятся из углов суставов:
согнул локоть — на внутренней стороне сгиба собираются дуги, сел — на животе и под коленями.

Вещи: Top (свитер, куртка, пуховик, кожух, жилет), Pants, Skirt, Apron, Kerchief (платок),
Hat (калпак, шапка с помпоном, ушанка, кепка), Shoes (кроссовки, ботинки, сапоги, валенки), Belt.
Все — Garment: name, mat, covers (какие части тела скрыты целиком — их нет в кадре вовсе),
layer (порядок слоёв: что поверх чего при касании). surfaces(sk, fig, t, history) → поверхности.

Складки — декор поверх заливки (look.surface_line): видны только на ближнем слое поверхности.
"""

from dataclasses import dataclass, field

import numpy as np

from .body import TORSO, Ring, breasts, girth_of, rings
from .geom import X, Y, Z, ortho_part, unit, v3
from .look import Mat, surface_line
from .rig import SIDES
from .volume import Section, Surface, densify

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


# ------------------------------------------------------------------ геометрия колец
def lerp_sec(a, b, w):
    u2 = b.u if np.dot(a.u, b.u) >= 0 else -b.u
    v2 = b.v if np.dot(a.v, b.v) >= 0 else -b.v
    return Section(a.c + (b.c - a.c) * w, a.u + (u2 - a.u) * w, a.v + (v2 - a.v) * w)


def cut(rs, t_end, t_start=None):
    """Кольца части от t_start до t_end, концы — интерполированные кольца."""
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


def resample(secs, step):
    """Цепочка с сечениями через равные step см по дуге центров (для стёжки и складок)."""
    C = np.array([s.c for s in secs])
    seg = np.linalg.norm(np.diff(C, axis=0), axis=1)
    acc = np.concatenate([[0], np.cumsum(seg)])
    L = acc[-1]
    if L < 1e-6:
        return list(secs), acc
    n = max(2, int(np.ceil(L / step)) + 1)
    out = []
    for s in np.linspace(0, L, n):
        i = int(np.clip(np.searchsorted(acc, s) - 1, 0, len(secs) - 2))
        w = (s - acc[i]) / max(1e-9, acc[i + 1] - acc[i])
        out.append(lerp_sec(secs[i], secs[i + 1], w))
    return out, np.linspace(0, L, n)


def puff(secs, step, amount, start=0.0):
    """Стёжка пуховика: секции надуваются между строчками через step см. Возвращает цепочку и
    положения строчек (индексы сечений)."""
    rs, s = resample(secs, step / 6)
    out, seams = [], []
    for i, (sec, d) in enumerate(zip(rs, s)):
        ph = ((d + start) / step) % 1.0
        b = amount * np.sin(np.pi * ph) ** 0.7
        out.append(sec.scaled(1, 1, b, b))
        if i and (((s[i - 1] + start) / step) % 1.0) > ph:
            seams.append(i)
    return out, seams


def angle_of(sec, d):
    """Угол на эллипсе сечения, точка которого смотрит в мировом направлении d."""
    ru, rv = np.linalg.norm(sec.u), np.linalg.norm(sec.v)
    return float(np.arctan2(np.dot(d, sec.v) / rv / rv, np.dot(d, sec.u) / ru / ru))


def on_ring(sec, a, lift=0.15):
    """Точка на сечении под углом a, чуть над поверхностью (чтобы линия не тонула в растре)."""
    n = sec.normal_plane(np.array([a]))[0]
    return sec.at(a) + n * lift


def bend(sk, a, b, c):
    """Угол сгиба в суставе b (0 — прямо, 180 — сложено) и направление внутрь сгиба."""
    u = unit(sk.p[a] - sk.p[b])
    w = unit(sk.p[c] - sk.p[b])
    ang = 180 - np.degrees(np.arccos(np.clip(np.dot(u, w), -1, 1)))
    inner = unit(u + w, fallback=(0, 0, 0))
    return float(ang), inner


# ------------------------------------------------------------------ складки
@dataclass
class Folds:
    """Линии складок в мире: (точки, сила 0…1). Рисуются тенью и светлой кромкой."""

    lines: list = field(default_factory=list)
    seams: list = field(default_factory=list)  # строчки, швы: тонкие линии без света

    def draw(self, leaf, p, cam, light):
        m = p.surf.mat
        k = float(cam.scale_at(np.mean([s.c for s in p.surf.sections()], axis=0)))
        w = float(np.clip(0.22 * k, 0.6, 3.2))
        for pts, f in self.lines:
            surface_line(leaf, p, cam, pts, m.deep, w * (0.7 + 0.6 * f), 0.35 + 0.35 * f, tin=0.35, tout=0.45)
            off = np.asarray(pts) + unit(v3(light.key)) * 0.35
            surface_line(leaf, p, cam, off, m.sheen or m.lit, w * 0.5, 0.22 * f, tin=0.4, tout=0.5)
        for pts, col, ww, a in self.seams:
            surface_line(leaf, p, cam, pts, col or m.deep, w * ww, a, tin=0.05, tout=0.05)


def bend_folds(secs, i_mid, inner, strength, n=3, span=1.6, spread=0.12):
    """Дуги сжатия на внутренней стороне сгиба: n дуг вокруг сечения i_mid, каждая — «галочка»."""
    out = []
    if strength <= 0.05 or not len(secs):
        return out
    m = len(secs)
    step = max(1, int(round(spread * m)))
    for k in range(n):
        i = int(np.clip(i_mid + (k - (n - 1) / 2) * step, 1, m - 2))
        sec = secs[i]
        a0 = angle_of(sec, inner)
        half = span * (0.6 + 0.4 * strength) / 2
        A = np.linspace(a0 - half, a0 + half, 11)
        ax = unit(secs[i + 1].c - secs[i - 1].c)
        L = float(np.linalg.norm(secs[i + 1].c - secs[i - 1].c))
        pts = []
        for j, a in enumerate(A):
            v = (j - 5) / 5
            pts.append(on_ring(sec, a) + ax * (abs(v) - 0.5) * L * 0.6 * ((-1) ** k))
        out.append((np.array(pts), float(np.clip(strength, 0, 1))))
    return out


def long_folds(secs, i0, i1, angles, strength=0.6, wobble=0.08, seed=1):
    """Длинные складки вдоль цепочки (юбка, подол, штанина) под заданными углами."""
    rng = np.random.default_rng(seed)
    out = []
    for a in angles:
        ph = rng.uniform(0, 6.28)
        pts = [on_ring(secs[i], a + wobble * np.sin(ph + i * 0.7)) for i in range(i0, i1)]
        if len(pts) >= 2:
            out.append((np.array(pts), strength * rng.uniform(0.6, 1.0)))
    return out


def ring_line(sec, lift=0.2, n=48):
    return np.array([on_ring(sec, a, lift) for a in np.linspace(0, 2 * np.pi, n)])


# ------------------------------------------------------------------ вещи
@dataclass
class Garment:
    name: str
    mat: object
    covers: tuple = ()
    sleeve_join: bool = False
    layer: int = 1

    def over(self, fig):
        """Слой поверх тела и нижних слоёв: при касании вещь впереди на 0,6 см на слой."""
        return {f"{fig.name}.": 0.6 * self.layer}

    def surf(self, fig, part, chains, joins=(), **kw):
        nm = f"{fig.name}.{self.name}.{part}" if part else f"{fig.name}.{self.name}"
        return Surface(nm, chains, kw.pop("mat", self.mat), kw.pop("group", f"{fig.name}.{self.name}"),
                       joins=tuple(joins), line_w=kw.pop("line_w", fig.line_w), over=kw.pop("over", self.over(fig)), **kw)


def _lag(sk, history, t, joint, k=0.5, dt=1 / 12):
    """Инерция подола: куда тело ушло за dt — ткань отстаёт на k этого пути."""
    if history is None:
        return np.zeros(3)
    prev = history(t - dt)
    if prev is None:
        return np.zeros(3)
    return (prev.p[joint] - sk.p[joint]) * k


def drape(sk, ease, u0, u1, flare, n=8, lag=None, front=0.0, hip=None):
    """Кольца ткани, обнимающей обе ноги (юбка, подол пальто): ось — середина между ногами,
    поэтому у сидящей юбка ложится на колени и падает с них вниз. u — доля длины ноги
    (0 — тазобедренный сустав, 1 — лодыжка)."""
    b = sk.build
    hh = b.head_h
    gk = girth_of(b, "leg.r.thigh")
    legs = {}
    for nn in SIDES:
        P = np.array([sk.p[f"hip.{nn}"], sk.p[f"knee.{nn}"], sk.p[f"ankle.{nn}"]])
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        legs[nn] = (P, np.concatenate([[0], np.cumsum(seg)]) / seg.sum(), seg[0] / seg.sum())

    def leg_at(nn, u):
        P, acc, _ = legs[nn]
        i = 0 if u <= acc[1] else 1
        w = (u - acc[i]) / max(1e-9, acc[i + 1] - acc[i])
        return P[i] + (P[i + 1] - P[i]) * w

    uk = legs["r"][2]

    def r_leg(u):
        if u <= uk:
            return (0.34 + (0.2 - 0.34) * u / uk) * hh * gk
        return (0.19 + (0.11 - 0.19) * (u - uk) / (1 - uk)) * hh * gk

    side0 = sk.R["pelvis"] @ X
    fwd0 = sk.R["pelvis"] @ Y
    us = np.linspace(u0, u1, n)
    C = []
    out = []
    for u in us:
        Lp, Rp = leg_at("l", u), leg_at("r", u)
        C.append(((Lp + Rp) / 2, np.linalg.norm(Rp - Lp) / 2, unit(Rp - Lp, fallback=side0)))
    for i, (u, (c, half, side)) in enumerate(zip(us, C)):
        a = C[max(0, i - 1)][0]
        bb = C[min(n - 1, i + 1)][0]
        ax = unit(bb - a, fallback=-Z)
        su = unit(ortho_part(side, ax), fallback=ortho_part(side0, ax))
        sv = np.cross(ax, su)
        if np.dot(sv, fwd0) < 0:
            sv = -sv
        q = (u - u0) / max(1e-9, u1 - u0)
        fl = flare * q
        rl = r_leg(u)
        cc = c + sv * (front * rl)
        if lag is not None:
            cc = cc + lag * q * q
        ru, rv = half + rl + ease + fl, rl + ease + fl * 0.55
        if hip is not None:
            # Сверху ткань не уже бёдер с тем, что под ней (брюки, юбка): иначе нижний слой
            # выпирает сквозь подол по бокам.
            k = float(np.clip(1 - q * 2.5, 0, 1))
            ru = max(ru, np.linalg.norm(hip.u) * k + ru * (1 - k))
            rv = max(rv, np.linalg.norm(hip.v) * k + rv * (1 - k))
        out.append(Section(cc, su * ru, sv * rv))
    return out


def torso_rings(sk, ease, i0, i1=None, belly=0.0):
    rs = rings(sk, "torso", ease=ease, belly=belly)
    return rs[i0:(i1 + 1 if i1 is not None else None)]


@dataclass
class Top(Garment):
    """Верх: свитер, кофта, куртка, пуховик, кожух, жилет (sleeve=0).

    hem: где низ — 'waist', 'hip', 'thigh' (до середины бедра), 'knee' (кожух, пальто);
    sleeve: 0 — без рукавов; до 1 — доля плеча (короткий); 1…2 — 1 + доля предплечья (2 — до запястья);
    puff/quilt — пуховик: выпуклость секций и шаг стёжки, см; collar: None, 'stand', 'turtle',
    'fur', 'hood'; open_front — распах, см (в распахе виден inner); rib — вязаные манжеты и низ."""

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

    def surfaces(self, sk, fig, t=0.0, history=None):
        b = sk.build
        hh = b.head_h
        nm = fig.name
        p = sk.p
        e = self.ease + self.puff * 0.5
        lag = _lag(sk, history, t, "pelvis")
        i0 = {"waist": 4, "hip": 2, "thigh": 1, "knee": 2}[self.hem]
        body = [r.sec for r in torso_rings(sk, e, i0, belly=self.belly)]
        # Низ: подол чуть шире (ткань не облегает), у длинных — по ногам.
        if self.hem in ("hip", "thigh"):
            body[0] = body[0].scaled(1, 1, self.flare * 0.5, self.flare * 0.4)
        hip = rings(sk, "torso", ease=e + 1.2)[2].sec
        if self.hem == "thigh":
            low = drape(sk, e, 0.12, 0.3, self.flare, n=3, lag=lag, hip=hip)
            body = low[::-1] + body
        if self.hem == "knee":
            low = drape(sk, e + 0.5, 0.15, 0.5, self.flare * 2, n=5, lag=lag, hip=hip)
            body = low[::-1] + body
        folds = Folds()
        if self.puff and self.quilt:
            main, seams = puff(densify(body, 3), self.quilt, self.puff)
            for i in seams:
                # Под строчкой — мягкая тень сжатой секции: объём пуховика без пятен на заливке.
                folds.seams.append((ring_line(main[i], 0.1) - Z * 0.9, self.mat.shade, 4.0, 0.22))
                folds.seams.append((ring_line(main[i], 0.1), self.mat.deep, 0.7, 0.55))
        else:
            main = densify(body, 3)
        chains = [main, densify([r.sec for r in rings(sk, "yoke", ease=e)], 3)]
        if b.sex == "f":
            chains += [densify(ch, 2) for ch in breasts(sk, ease=e * 0.8, scale=0.9)]
        # Складки корпуса: наклон и посадка собирают ткань на животе.
        hip_bend = max(bend(sk, "knee.r", "hip.r", "neck")[0], bend(sk, "knee.l", "hip.l", "neck")[0])
        if hip_bend > 35 and not self.puff:
            m = len(main)
            fw = sk.R["pelvis"] @ Y
            folds.lines += bend_folds(main, int(m * 0.22), fw, (hip_bend - 35) / 70, n=3, span=1.4, spread=0.06)
        if self.rib:
            for k in range(1, 4):
                folds.seams.append((ring_line(main[min(k, len(main) - 1)], 0.15), self.mat.deep, 0.5, 0.35))
        if self.zip or self.open_front:
            self._front(sk, main, folds)
        tj = [(f"{nm}.{self.name}.sleeve.{n}", p[f"shoulder.{n}"], 0.32 * hh) for n in SIDES]
        blur = self.quilt * 1.2 if self.puff else 0.0
        torso = self.surf(fig, "body", chains, tj, streak=False, decor=[folds.draw], shade_blur=blur)
        out = [torso]
        if self.sleeve > 0:
            for n in SIDES:
                out += self._sleeve(sk, fig, n)
        if self.collar:
            out += self._collar(sk, fig)
        return out

    def _front(self, sk, main, folds):
        fw = sk.R["chest"] @ Y
        pts = [on_ring(s, angle_of(s, fw), 0.2) for s in main]
        if self.zip:
            folds.seams.append((np.array(pts), self.mat.line, 0.9, 0.7))
        if self.open_front:
            # Края распаха — две линии по обе стороны от середины; между ними — то, что под низом.
            for sgn in (1, -1):
                q = []
                for s in main:
                    a = angle_of(s, fw)
                    r = max(1e-6, np.linalg.norm(s.u))
                    q.append(on_ring(s, a + sgn * self.open_front / r * 0.5, 0.25))
                folds.seams.append((np.array(q), self.mat.line, 1.1, 0.85))

    def _sleeve(self, sk, fig, n):
        b = sk.build
        hh = b.head_h
        nm = fig.name
        e = self.sleeve_ease + self.puff * 0.5
        up = rings(sk, f"arm.{n}.upper", ease=e)
        if self.sleeve <= 1.0:
            secs = [r.sec for r in cut(up, self.sleeve * 1.03)]
        else:
            fore = rings(sk, f"arm.{n}.fore", ease=e)
            ft = (self.sleeve - 1.0) * 1.05
            secs = [r.sec for r in up] + [r.sec for r in cut(fore, ft, 0.12)]
        end = secs[-1]
        cuff_k = 0.35 if self.rib else 0.9
        secs[-1] = end.scaled(1, 1, cuff_k, cuff_k)
        folds = Folds()
        if self.puff and self.quilt:
            chain_, seams = puff(densify(secs, 3), self.quilt * 0.8, self.puff * 0.8, start=self.quilt * 0.3)
            for i in seams:
                ax = unit(chain_[min(i + 1, len(chain_) - 1)].c - chain_[max(i - 1, 0)].c)
                folds.seams.append((ring_line(chain_[i], 0.1) + ax * 0.8, self.mat.shade, 3.5, 0.2))
                folds.seams.append((ring_line(chain_[i], 0.1), self.mat.deep, 0.6, 0.5))
        else:
            chain_ = densify(secs, 3)
        ang, inner = bend(sk, f"shoulder.{n}", f"elbow.{n}", f"wrist.{n}")
        if self.sleeve > 1.2 and ang > 20:
            ce = np.array([s.c for s in chain_])
            i_el = int(np.argmin(np.linalg.norm(ce - sk.p[f"elbow.{n}"], axis=1)))
            folds.lines += bend_folds(chain_, i_el, inner, (ang - 20) / 80, n=3 if ang < 70 else 4, spread=0.05)
        # Складки от плеча вниз, когда рука опущена (ткань висит), и у манжеты (сборка).
        if not self.puff:
            m = len(chain_)
            down = -Z
            folds.lines += long_folds(chain_, int(m * 0.08), int(m * 0.35), [angle_of(chain_[int(m * 0.2)], down) + 0.6], 0.35, seed=3)
            if self.sleeve > 1.6:
                folds.lines += bend_folds(chain_, m - 3, sk.R[f"wrist.{n}"] @ Y, 0.35, n=2, span=1.2, spread=0.03)
        if self.rib and self.sleeve >= 1.9:
            # Притачная манжета следует за предплечьем. Заканчиваем стёжку до резинки,
            # иначе пух раздувает отверстие вокруг узкого запястья.
            ax = unit(end.c - sk.p[f"elbow.{n}"])
            scale = hh / 24
            base = end.scaled(1, 1, -e + 0.65 * scale, -e + 0.65 * scale)
            while len(chain_) > 3 and (end.c - chain_[-1].c) @ ax < 2.45 * scale:
                chain_.pop()
            for dist, radius in ((2.3, 0.34), (2.1, 0.1), (1.84, 0.09), (0.32, 0.06),
                                 (0.14, 0.1), (0.02, 0.01), (0, -0.12)):
                chain_.append(base.moved(-ax * dist * scale).scaled(1, 1, radius * scale, radius * scale))
            for k in (6, 3):
                folds.seams.append((ring_line(chain_[-k], 0.04), self.mat.deep, 0.6, 0.57))
            for angle in np.linspace(0, 2 * np.pi, 34, endpoint=False):
                rib = np.array([on_ring(sec, angle, 0.04) for sec in chain_[-5:-2]])
                folds.seams.append((rib, self.mat.deep, 0.43, 0.35))
        elif self.rib:
            for k in (2, 4):
                folds.seams.append((ring_line(chain_[-k], 0.12), self.mat.deep, 0.45, 0.35))
        joins = [(f"{nm}.{self.name}.body", sk.p[f"shoulder.{n}"], 0.32 * hh)]
        if self.sleeve >= 1.9:
            joins.append((f"{nm}.hand.{n}.palm", sk.p[f"wrist.{n}"], 0.12 * hh))
        sl = self.surf(fig, f"sleeve.{n}", [chain_], joins, decor=[folds.draw], open_end=True,
                       lining=self.mat.deep, shade_blur=self.quilt if self.puff else 0.0)
        # Подкладка доходит точно до края рукава, иначе сбоку виден фон.
        c_end = chain_[-1]
        ax = unit(c_end.c - chain_[-3].c)
        disk = [c_end.moved(-ax * 0.85).scaled(0.92), c_end]
        lin = Mat(self.mat.deep, self.mat.deep, self.mat.line, self.mat.line, self.mat.line, gloss=0, edge=0, name="lining")
        lining = self.surf(fig, f"lining.{n}", [disk], (), mat=lin, streak=False, line_w=0.0, over={})
        return [sl, lining]

    def _collar(self, sk, fig):
        b = sk.build
        hh = b.head_h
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
            # Шалевый воротник кожуха: валик-тор вокруг основания шеи, лежит на плечах поверх
            # плечевого пояса вещи; спереди опускается мысом.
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
        ring = np.asarray(poly.exterior.coords)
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
    """Брюки: сиденье (таз с запасом) + две штанины по кольцам ног. length — доля голени до низа
    (1 — до лодыжки), break_ — залом над обувью, см."""

    ease: float = 1.2
    length: float = 1.0
    break_: float = 1.5
    cuff: bool = False

    def __post_init__(self):
        cov = ["leg.r.thigh", "leg.l.thigh"]
        if self.length >= 0.98:
            cov += ["leg.r.shin", "leg.l.shin"]
        self.covers = tuple(cov)

    def surfaces(self, sk, fig, t=0.0, history=None):
        hh = sk.build.head_h
        nm = fig.name
        seat = [r.sec for r in torso_rings(sk, self.ease, 0, 4)]
        out = [self.surf(fig, "seat", [densify(seat, 3)],
                         [(f"{nm}.{self.name}.leg.{n}", sk.p[f"hip.{n}"], 0.4 * hh) for n in SIDES], streak=False)]
        for n in SIDES:
            th = rings(sk, f"leg.{n}.thigh", ease=self.ease)
            sh = rings(sk, f"leg.{n}.shin", ease=self.ease * 0.9)
            secs = [r.sec for r in th] + [r.sec for r in cut(sh, self.length * 1.02, 0.12)]
            if self.length >= 0.95:
                # Залом: низ шире и чуть ниже сзади — штанина ложится на обувь.
                secs[-1] = secs[-1].scaled(1, 1, self.break_, self.break_ * 0.7).moved(-Z * 0.6)
            ch = densify(secs, 3)
            folds = Folds()
            ang, inner = bend(sk, f"hip.{n}", f"knee.{n}", f"ankle.{n}")
            ce = np.array([s.c for s in ch])
            i_k = int(np.argmin(np.linalg.norm(ce - sk.p[f"knee.{n}"], axis=1)))
            if ang > 25:
                folds.lines += bend_folds(ch, i_k, inner, (ang - 25) / 70, n=3, spread=0.04)
                # Натяжение спереди: от бедра к колену — длинные пологие складки.
                fw = unit(sk.p[f"knee.{n}"] - sk.p[f"hip.{n}"])
                out_dir = -inner
                folds.lines += long_folds(ch, int(len(ch) * 0.25), i_k, [angle_of(ch[i_k], out_dir) + 0.5], 0.3, seed=5)
            hip_ang, hip_in = bend(sk, "neck", f"hip.{n}", f"knee.{n}")
            if hip_ang > 40:
                folds.lines += bend_folds(ch, 4, hip_in, (hip_ang - 40) / 60, n=2, spread=0.04)
            if self.length >= 0.95:
                m = len(ch)
                fwd = sk.R[f"ankle.{n}"] @ Y
                folds.lines += bend_folds(ch, m - 4, fwd, 0.25, n=1, span=1.1, spread=0.02)
            if self.cuff:
                folds.seams.append((ring_line(ch[-3], 0.2), self.mat.deep, 0.8, 0.6))
            joins = [(f"{nm}.{self.name}.seat", sk.p[f"hip.{n}"], 0.4 * hh)]
            out.append(self.surf(fig, f"leg.{n}", [ch], joins, decor=[folds.draw], open_end=True))
        return out


@dataclass
class Skirt(Garment):
    """Юбка: от талии, по ногам; length — доля длины ноги (0,5 — до колена, 0,9 — до щиколотки),
    flare — расширение к подолу, см; pleats — число складок."""

    layer: int = 1  # под кофтой; заправленную блузку можно положить выше: layer=… у кофты
    length: float = 0.75
    flare: float = 8.0
    ease: float = 1.5
    pleats: int = 7

    def __post_init__(self):
        cov = []
        if self.length >= 0.5:
            cov += ["leg.r.thigh", "leg.l.thigh"]
        self.covers = tuple(cov)

    def surfaces(self, sk, fig, t=0.0, history=None):
        hh = sk.build.head_h
        lag = _lag(sk, history, t, "pelvis", 0.8)
        top = [r.sec for r in torso_rings(sk, self.ease, 2, 4)][::-1]  # талия → бёдра
        low = drape(sk, self.ease + 1.0, 0.22, self.length, self.flare, n=8, lag=lag)
        secs = top + low
        ch = densify(secs, 3)
        m = len(ch)
        folds = Folds()
        # Складки от бёдер к подолу, гуще к краю; у сидящей — провис между коленями.
        fw = sk.R["pelvis"] @ Y
        base = angle_of(ch[m // 2], fw)
        angles = [base + (k - (self.pleats - 1) / 2) * (2 * np.pi / (self.pleats + 3)) for k in range(self.pleats)]
        folds.lines += long_folds(ch, int(m * 0.35), m, angles, 0.55, wobble=0.12, seed=7)
        kn = (sk.p["knee.r"] + sk.p["knee.l"]) / 2
        ce = np.array([s.c for s in ch])
        i_k = int(np.argmin(np.linalg.norm(ce - kn, axis=1)))
        ang = bend(sk, "neck", "hip.r", "knee.r")[0]
        if ang > 50:
            # Сидит: ткань натянута поперёк колен и провисает между ними дугами.
            folds.lines += bend_folds(ch, min(m - 3, i_k + 2), fw, 0.6, n=2, span=0.9, spread=0.03)
        folds.seams.append((ring_line(ch[-1], 0.25), self.mat.line, 0.7, 0.5))
        return [self.surf(fig, "", [ch], (), streak=False, decor=[folds.draw], open_end=True)]


@dataclass
class Apron(Garment):
    """Фартук (престилка): плоский лист спереди от талии, по ногам; вышивка — полосой у низа."""

    layer: int = 3
    length: float = 0.55
    width: float = 1.0  # доля ширины бёдер
    trim: object = None

    def surfaces(self, sk, fig, t=0.0, history=None):
        hh = sk.build.head_h
        lag = _lag(sk, history, t, "pelvis", 0.8)
        # Лежит на юбке: те же кольца, что у юбки по умолчанию (запас 2,5 см, расширение 8 см), плюс слой.
        body = drape(sk, 2.5, 0.22, self.length, 8.0 * self.length / 0.75, n=7, lag=lag)
        fw = sk.R["pelvis"] @ Y
        hw = 0.62 * hh * self.width
        tor = rings(sk, "torso", ease=2.5)
        secs = []
        for r in (tor[4], tor[3], tor[2]):
            s = r.sec
            c = s.c + unit(ortho_part(fw, s.axis)) * (np.linalg.norm(s.v) + 0.6)
            secs.append(Section(c, sk.R["pelvis"] @ X * hw * (1.0 if r is tor[4] else 1.08), unit(ortho_part(fw, s.axis)) * 0.3))
        for s in body[1:]:
            c = s.c + unit(s.v) * (np.linalg.norm(s.v) + 0.6)
            secs.append(Section(c, unit(s.u) * hw * 1.12, unit(s.v) * 0.3))
        ch = densify(secs, 3)
        folds = Folds()
        m = len(ch)
        folds.lines += long_folds(ch, int(m * 0.3), m, [0.15, 2.9, -0.2, 3.3], 0.35, wobble=0.05, seed=9)
        if self.trim is not None:
            for k in (3, 5):
                folds.seams.append((np.array([on_ring(ch[-k], a, 0.35) for a in np.linspace(-1.3, 1.3, 12)]), self.trim, 1.6, 0.9))
        return [self.surf(fig, "", [ch], (), streak=False, decor=[folds.draw], over={f"{fig.name}.": 0.6 * self.layer + 1.5})]


@dataclass
class Belt(Garment):
    """Пояс (червен пояс — широкий тканый): кольцо по талии поверх верхней вещи."""

    width: float = 6.0
    ease: float = 3.0
    layer: int = 4

    def surfaces(self, sk, fig, t=0.0, history=None):
        w = rings(sk, "torso", ease=self.ease)[4].sec
        ax = w.axis
        secs = [w.moved(-ax * self.width / 2).scaled(1, 1, 0.3, 0.3), w.moved(-ax * self.width * 0.3).scaled(1, 1, 0.6, 0.6),
                w.moved(ax * self.width * 0.3).scaled(1, 1, 0.6, 0.6), w.moved(ax * self.width / 2).scaled(1, 1, 0.3, 0.3)]
        folds = Folds()
        for k in (1, 2):
            folds.seams.append((ring_line(lerp_sec(secs[1], secs[2], k / 3), 0.2), self.mat.lit, 0.6, 0.4))
        return [self.surf(fig, "", [secs], (), streak=False, decor=[folds.draw])]


# ------------------------------------------------------------------ голова
def _head_to(sk):
    hh = sk.build.head_h
    p0, R = sk.p["head"], sk.R["head"]
    return (lambda q: p0 + R @ (np.asarray(q, float) * hh)), R, hh


@dataclass
class Kerchief(Garment):
    """Платок: облегает голову, обрамляет лицо, завязан под подбородком, угол спадает на спину."""

    ease: float = 0.05  # в hh
    face: float = 0.24  # где край у лица (y в hh): больше — уже открытое лицо
    layer: int = 3

    def __post_init__(self):
        self.covers = ("hair", "ear.r", "ear.l")

    def surfaces(self, sk, fig, t=0.0, history=None):
        from .head import SKULL

        to, R, hh = _head_to(sk)
        nm = fig.name
        e = self.ease
        secs = []
        for z, y, w, d in SKULL[::-1]:
            if z < -0.2:
                continue
            back = y - d - e
            front = y + d + e
            if z < 0.62:
                k = np.clip((0.62 - z) / 0.25, 0, 1)
                front = front * (1 - k) + self.face * k
            c = (front + back) / 2
            secs.append(Section(to((0, c, z)), R @ X * (w + e) * hh, R @ Y * (front - back) / 2 * hh))
        # Под подбородком: ткань обхватывает челюсть.
        for z, yc, w, d in ((-0.26, 0.0, 0.3, 0.36), (-0.36, 0.05, 0.2, 0.26)):
            secs.append(Section(to((0, yc, z)), R @ X * w * hh, R @ Y * d * hh))
        main = densify(secs, 2)
        folds = Folds()
        m = len(main)
        # Складки от узла к макушке по бокам и край у лица.
        for sgn in (1, -1):
            pts = [on_ring(s, np.pi / 2 - sgn * 0.9, 0.3) for s in main[int(m * 0.45):]]
            folds.lines.append((np.array(pts), 0.5))
        edge = [to((sgn * x, self.face - 0.01, z)) for sgn, (x, z) in [(1, (0.0, 0.62))]]
        knot = [Section(to((0, 0.18, -0.4)), R @ X * 0.07 * hh, R @ Y * 0.06 * hh),
                Section(to((0, 0.2, -0.46)), R @ X * 0.09 * hh, R @ Y * 0.07 * hh),
                Section(to((0, 0.2, -0.52)), R @ X * 0.05 * hh, R @ Y * 0.05 * hh)]
        # Угол платка на спине: треугольник от затылка вниз, лежит на спине (на верхней вещи).
        fwc = sk.R["chest"] @ Y
        top = to((0, -0.4, -0.12))
        tor = rings(sk, "torso", ease=3.2)[8].sec
        low = tor.c - unit(ortho_part(fwc, tor.axis)) * np.linalg.norm(tor.v)
        tail = []
        for k, wd in ((0.0, 0.3), (0.4, 0.22), (0.75, 0.12), (1.0, 0.03)):
            c = top * (1 - k) + low * k
            tail.append(Section(c, sk.R["chest"] @ X * wd * hh, -fwc * 0.03 * hh))
        surf = self.surf(fig, "", [main, densify(knot, 2), densify(tail, 2)], (), streak=False, decor=[folds.draw],
                         over={f"{nm}.": 0.8, f"{nm}.hair": 3.0})
        return [surf]


@dataclass
class Hat(Garment):
    """Шапка в системе головы. kind: 'kalpak' (меховой калпак), 'beanie' (вязаная с помпоном),
    'ushanka', 'cap' (кепка)."""

    kind: str = "beanie"
    trim: object = None  # мат отворота / помпона / меха
    layer: int = 4

    def surfaces(self, sk, fig, t=0.0, history=None):
        from .head import SKULL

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


# ------------------------------------------------------------------ обувь
@dataclass
class Shoes(Garment):
    """Обувь. kind: 'sneaker', 'boot' (до щиколотки), 'tall' (сапог до колена), 'valenki'."""

    kind: str = "sneaker"
    sole: object = None
    ease: float = 0.9

    def __post_init__(self):
        self.covers = ("foot.r", "foot.l")
        if self.kind in ("tall", "valenki"):
            self.covers += ("leg.r.shin", "leg.l.shin")

    def surfaces(self, sk, fig, t=0.0, history=None):
        nm = fig.name
        hh = sk.build.head_h
        out = []
        e = self.ease * (1.6 if self.kind == "valenki" else 1.0)
        for n in SIDES:
            foot = [r.sec for r in rings(sk, f"foot.{n}", ease=e)]
            chains = [densify(foot, 3)]
            if self.kind != "sneaker":
                top = {"boot": 0.78, "tall": 0.12, "valenki": 0.1}[self.kind]
                sh = rings(sk, f"leg.{n}.shin", ease=e + 0.4)
                shaft = [r.sec for r in cut(sh, 1.02, top)]
                shaft[0] = shaft[0].scaled(1, 1, 0.8, 0.8)
                chains.append(densify(shaft, 3))
            folds = Folds()
            if self.kind == "sneaker":
                ch = chains[0]
                up = sk.R[f"ankle.{n}"] @ Z
                for k in range(3):
                    s = ch[int(len(ch) * (0.35 + k * 0.1))]
                    a = angle_of(s, up)
                    folds.seams.append((np.array([on_ring(s, a + d, 0.3) for d in np.linspace(-0.5, 0.5, 5)]), WHITE_SOLE.lit, 1.0, 0.8))
            if self.kind == "valenki":
                ch = chains[1]
                folds.lines += long_folds(ch, 1, len(ch) - 2, [1.0, 2.4, 4.2], 0.3, seed=13)
            tucked = self.kind in ("tall", "valenki")  # штанины заправлены в голенище
            out.append(self.surf(fig, f"{n}", chains, (), streak=False, decor=[folds.draw], open_end=False,
                                 over={f"{nm}.": 1.2 if tucked else 0.6}))
            # Подошва: плоская полоса под стопой, шире и светлее.
            sole = []
            for s in foot:
                down = sk.R[f"ankle.{n}"] @ (-Z)
                c = s.c + down * (np.linalg.norm(s.v) * 0.8)
                sole.append(Section(c, s.u * 1.06, unit(s.v) * 0.9))
            sole_m = self.sole or (WHITE_SOLE if self.kind == "sneaker" else Mat(self.mat.shade, self.mat.deep, self.mat.line, self.mat.line, self.mat.line, gloss=0.05, edge=0.2, name="sole"))
            out.append(self.surf(fig, f"sole.{n}", [densify(sole, 2)], (), mat=sole_m, streak=False,
                                 over={f"{nm}.": 0.4}))
        return out
