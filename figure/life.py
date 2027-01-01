"""Жизнь тела поверх позы: какие мышцы напряжены, как качается мягкое, дыхание, погода.

    fig.solve(motion.pose(t))        # Motion кладёт Life в позу сама
    sk.life = life.statics(sk)       # одна неподвижная поза: какие мышцы держат её

Напряжение не рисуется «вообще»: у каждой мышцы есть путь через сустав, значит, есть и плечо силы.
Мышца включается настолько, насколько её плечо совпадает с моментом, который держит сустав, —
поэтому у руки с гантелью твердеет бицепс, а у толкающей — трицепс, и никто этого не указывает.
"""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .. import _native
from .geom import v3
from .rig import ORDER, SIDES

G = 981.0
IX = {j: i for i, j in enumerate(ORDER)}

# Моменты, при которых мышцы сустава напряжены полностью, Н·м (средний взрослый мужчина).
TOP = {"spine": 150, "chest": 110, "neck": 30, "head": 22, "clav": 90, "shoulder": 60, "elbow": 55, "wrist": 9,
       "hip": 170, "knee": 170, "ankle": 125}  # fmt: skip

# Мягкое на теле: (узел-сустав, точка относительно него в эталоне, частота Гц, затухание, предел см,
# доля от жира, область — чем её держит одежда).
SOFT = {
    "икра внутренняя": ("knee", (-2.0, -4.5, -13), 6.0, 0.22, 1.1, 0.2, "голень"), "икра наружная": ("knee", (2.0, -4.5, -12), 6.4, 0.22, 1.0, 0.2, "голень"),
    "прямая бедра": ("hip", (0.5, 6.0, -17), 5.2, 0.26, 0.9, 0.3, "бедро"), "латеральная широкая": ("hip", (4.5, 2.0, -18), 5.0, 0.26, 1.0, 0.3, "бедро"),
    "медиальная широкая": ("hip", (-3.0, 3.0, -28), 5.4, 0.26, 0.9, 0.3, "бедро"), "приводящие": ("hip", (-4.5, -1.0, -14), 4.4, 0.24, 1.4, 0.5, "бедро"),
    "двуглавая бедра": ("hip", (2.0, -5.0, -20), 4.8, 0.24, 1.1, 0.4, "бедро"), "полусухожильная": ("hip", (-2.0, -5.0, -20), 4.8, 0.24, 1.1, 0.4, "бедро"),
    "большая ягодичная": ("pelvis", (7.5, -8.0, -2), 4.2, 0.24, 1.4, 0.6, "таз"), "жир бедра": ("hip", (5.0, -1.0, -6), 3.8, 0.24, 1.4, 0.6, "таз"),
    "внутренняя сторона бедра": ("hip", (-4.0, 0.0, -9), 3.8, 0.24, 1.3, 0.6, "бедро"), "трицепс, длинная": ("shoulder", (-0.5, -3.0, -14), 5.6, 0.24, 0.8, 0.5, "плечо"),
    "живот": ("spine", (0, 7.0, 0), 3.3, 0.24, 1.8, 1.0, "живот"),
}  # fmt: skip


def held(wear, region):
    """Какую долю качания гасит всё, что надето: слои складываются."""
    free = 1.0
    for g in wear:
        free *= 1 - float(np.clip(g.holds(region), 0, 0.92))
    return 1 - free


# ------------------------------------------------------------------ грудь
# Не пружинка, а груз на ткани. Cai и др. (J Biomech 2018) роняли живую грудь и сняли колебания:
# вверх от места покоя ткань тянет слабо, 73,5 Н/м, вниз — вдевятеро крепче, 658 Н/м. То есть вес
# почти целиком выбирает запас кожи и связок, и дальше она держит. Отсюда вид веса: всплывает
# медленно и невысоко, вниз приходит коротко, а не дрожит одинаково во все стороны.
BUST_AT = (8.0, 8.5, -2.0)  # центр относительно сустава «chest» в эталоне, см
BUST_SOFT, BUST_FIRM, BUST_DRAG, BUST_WALL = 73.5, 658.0, 1.9, 4.0


def bust(b, stiff=1.0):
    """Масса одной груди (кг) и её ткань для _native.hang. stiff — на холоде ткани жёстче."""
    h = b.height / 176
    m = 0.42 * h**3 * (0.62 + b.fat)
    k = (m / 0.35) ** 0.6
    return m, BUST_SOFT * k * stiff, BUST_FIRM * k * stiff, m * G / (BUST_SOFT * k), BUST_DRAG * k * stiff**0.5, BUST_WALL


def bust_wear(share, body, h):
    """Опора одежды: жёсткость, трение и место, куда она укладывает грудь, — выше и ближе к рёбрам."""
    _, soft, _, slack, _, _ = body
    k = GRIP * soft * share / (1 - share)
    return k, 0.018 * k, (0.0, -1.3 * share * h, -slack + 5.0 * share * h)


GRIP = 2.0  # подобрано по замерам: спортивный топ гасит 56% вертикального хода на бегу, обычный бюстгальтер — 23%


def bust_motion(b, wear, at, R, lifted, fps=60.0, stiff=1.0):
    """Смещение груди от того места, где она лежит у стоящего без одежды: (T, 3) в осях мира.
    at, R — путь точки крепления и повороты грудной клетки, lifted — насколько поднята рука (0…1)."""
    h = b.height / 176
    body = bust(b, stiff)
    up = np.asarray(lifted, float)[:, None] * np.array([0.0, 0.2, 2.2]) * h  # рука тянет кожу и мышцу вверх
    at = at + np.einsum("tij,tj->ti", R, up)
    x = np.asarray(_native.hang(fps, at.tolist(), R.tolist(), body, bust_wear(held(wear, "грудь"), body, h), G))
    return np.einsum("tij,tj->ti", R, x - _bust_rest(body) + up)


@lru_cache(64)
def _bust_rest(body):
    return np.asarray(_native.hang(60.0, [(0.0, 0.0, 0.0)], [np.eye(3).tolist()], body, (0.0, 0.0, (0.0, 0.0, 0.0)), G))[0]


def arm_lift(R_chest, R_shoulder):
    """Насколько рука поднята над плечом: 0 — опущена или вытянута вперёд, 1 — над головой."""
    c = np.einsum("...i,...i->...", R_chest[..., :, 2], R_shoulder[..., :, 2])  # 1 — вниз, −1 — вверх
    x = np.clip((np.degrees(np.arccos(np.clip(c, -1, 1))) - 55) / 100, 0, 1)
    return x * x * (3 - 2 * x)


@dataclass
class Life:
    """Состояние тела в кадре. torque — момент мышц в суставах (мир, Н·м), soft — смещения мягкого
    (мир, см), breath — вдох (−1…1), depth — глубина дыхания, tense — общее напряжение (0…1),
    grip — сила хвата по рукам, climate — climate.Skin (кровь, пот, мурашки) или None."""

    torque: dict = field(default_factory=dict)
    soft: dict = field(default_factory=dict)
    breath: float = 0.0
    depth: float = 1.0
    tense: float = 0.0
    grip: dict = field(default_factory=dict)
    exertion: float = 0.0
    climate: object = None
    t: float = 0.0
    phase: float = 0.0  # доля дыхательного цикла: 0 — начало вдоха


# ------------------------------------------------------------------ чем мышца занята
def _rank(frame):
    """Место узла вдоль цепи костей: (цепь, номер звена)."""
    base, _, w = frame.partition(":")
    w = float(w) if w else 0.0
    axis = {"pelvis": 0, "spine": 1, "chest": 2, "neck": 3, "head": 4}
    if base in axis:
        return "axis", axis[base]
    if base in ("clav", "scap", "blade"):
        return "arm", 0
    if base == "arm":
        return "arm", 1
    if base == "elb":
        return "arm", 1 if w < 0.5 else 2
    if base in ("fore", "wrist"):
        return "arm", 2
    if base == "hip":
        return "leg", 0 if w < 0.4 else 1
    if base == "thigh":
        return "leg", 1
    if base == "kne":
        return "leg", 1 if w < 0.5 else 2
    if base == "shin":
        return "leg", 2
    return "leg", 3


_CROSS = {"axis": ("spine", "chest", "neck", "head"), "arm": ("shoulder", "elbow"), "leg": ("hip", "knee", "ankle")}


def crossed(frames, side):
    """Через какие суставы и между какими узлами проходит мышца: [(ближний к телу узел, дальний,
    сустав)…]. Узел на самом сгибе (elb, kne, hip) едет вполсилы и плеча не показывает — берём следующий."""
    out = []
    blend = [f.partition(":")[0] in ("elb", "kne", "hip") for f in frames]

    def solid(i, step):
        while 0 <= i + step < len(frames) and blend[i]:
            i += step
        return i

    for i, (a, b) in enumerate(zip(frames, frames[1:])):
        (ca, ra), (cb, rb) = _rank(a), _rank(b)
        if ca != cb:  # с туловища на руку или ногу
            limb = cb if ca == "axis" else ca
            far = rb if ca == "axis" else ra
            joints = _CROSS[limb][: max(far, 0)]
            sign = 1 if ca == "axis" else -1
        else:
            lo, hi, sign = min(ra, rb), max(ra, rb), 1 if rb > ra else -1
            joints, limb = _CROSS[ca][lo:hi], ca
        a, b = solid(i, -1), solid(i + 1, 1)
        out += [(*((a, b) if sign > 0 else (b, a)), j if limb == "axis" else f"{j}.{side}") for j in joints]
    return tuple(out)


def activation(life, cross, P, p, size=1.0):
    """Насколько включена мышца с узлами P: проекция моментов суставов на её плечи силы."""
    best = 0.0
    for a, b, j in cross:
        tau = life.torque.get(j)
        if tau is None:
            continue
        near, far = P[a], P[b]
        lever = np.cross(far - p[j], near - far)
        L = float(np.linalg.norm(lever))
        if L < 1e-6:
            continue
        arm = L / float(np.linalg.norm(near - far))  # см: у мышцы рядом с осью сустава работы нет
        best = max(best, float(lever @ tau) / L / (TOP[j.split(".")[0]] * size) * min(1.0, arm / 2.0))
    return best


# ------------------------------------------------------------------ моменты ног и статика
def leg_torques(seg, p, R, press, force, down, acc=None):
    """Моменты в ногах от реакции пола и веса самих ног. p, R — (n, J, …); press (n, 2) — точка
    давления, force (n, 3) — сила пола (кг·см/с²), down (n, 2) — стоят ли стопы. → (n, J, 3), Н·м."""
    n = len(p)
    tau = np.zeros((n, len(ORDER), 3))
    feet = np.stack([p[:, IX[f"ankle.{s}"]] + (R[:, IX[f"ankle.{s}"]] @ v3(0, 5.0, 0)) for s in SIDES], 1)
    # Кто из стоящих ног несёт вес: ближе к точке давления — больше.
    ax = feet[:, 1, :2] - feet[:, 0, :2]
    w = np.clip(((press - feet[:, 0, :2]) * ax).sum(1) / np.maximum((ax * ax).sum(1), 1e-6), 0, 1)
    share = np.stack([1 - w, w], 1) * down
    share = share / np.maximum(share.sum(1, keepdims=True), 1e-6) * (down.any(1)[:, None])
    for k, s in enumerate(SIDES):
        one = share[:, k] > 0.985
        cp = np.where(one[:, None], press, feet[:, k, :2])
        cp = np.concatenate([cp, np.zeros((n, 1))], 1)
        F = force * share[:, k : k + 1]
        for j, below in (("hip", ("hip", "knee", "ankle")), ("knee", ("knee", "ankle")), ("ankle", ("ankle",))):
            J = p[:, IX[f"{j}.{s}"]]
            m = -np.cross(cp - J, F)
            for q in below:
                i = IX[f"{q}.{s}"]
                mass, com, _ = seg[i]
                c = p[:, i] + R[:, i] @ v3(com)
                a = 0.0 if acc is None else acc[:, i]
                m -= np.cross(c - J, mass * (np.array([0, 0, -G]) - a))
            tau[:, IX[f"{j}.{s}"]] = m * 1e-4
    return tau


def statics(sk, loads=(), tense=0.0, wear=()):
    """Life для неподвижной позы: моменты от веса частей тела, грузов в руках и опоры на пол.
    loads — [(сустав, точка в его осях, кг)…], wear — что надето (fig.garments)."""
    from .dynamics import segments
    from .rig import PARENT

    seg = segments(sk.build)
    p, R = np.array([sk.p[j] for j in ORDER]), np.array([sk.R[j] for j in ORDER])
    items = [(j, p[i] + R[i] @ v3(seg[i][1]), seg[i][0]) for i, j in enumerate(ORDER)]
    items += [(j, sk.p[j] + sk.R[j] @ v3(q), m) for j, q, m in loads]
    tau = {j: np.zeros(3) for j in ORDER}
    for j, c, m in items:
        q = j
        while q is not None:
            tau[q] -= np.cross(c - sk.p[q], (0, 0, -G * m)) * 1e-4
            q = PARENT[q]
    M = sum(m for _, _, m in items)
    C = sum(m * c for _, c, m in items) / M
    down = np.array([[sk.p[f"ankle.{s}"][2] < 0.09 * sk.build.height for s in SIDES]])
    legs = leg_torques(seg, p[None], R[None], C[None, :2], np.array([[0, 0, G * M]]), down)[0]
    for s in SIDES:
        for j in ("hip", "knee", "ankle"):
            tau[f"{j}.{s}"] = legs[IX[f"{j}.{s}"]]
    grip = {s: min(1.0, sum(m for j, _, m in loads if j == f"wrist.{s}") / 14) for s in SIDES}
    soft = {}
    if sk.build.sex == "f" and sk.build.adult:  # наклонился, лёг, поднял руки — грудь легла иначе
        Rc = sk.R["chest"]
        for s, sg in SIDES.items():
            lift = arm_lift(Rc, sk.R[f"shoulder.{s}"])
            at = sk.p["chest"] + Rc @ (v3(sg * BUST_AT[0], *BUST_AT[1:]) * sk.build.height / 176)
            soft["грудь", s] = bust_motion(sk.build, wear, at[None], Rc[None], [lift])[0]
    return Life(torque=tau, tense=tense, grip=grip, soft=soft)
