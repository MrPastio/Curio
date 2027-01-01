"""Скелет рисованной фигуры: пропорции, суставы с пределами, прямая и обратная кинематика.

Зачем: в сценах 2–3 руки и ноги ставились трубами по экранным координатам, длины плыли от плана
к плану, кисть сидящего была вдвое меньше нормы. Здесь каждая фигура — один скелет в сантиметрах
с длинами костей из пропорций (в «головах»), позы — углы в суставах или цели (кисть — к предмету,
стопа — на пол), а проекцию делает камера. Длины костей не меняются никогда: недостижимая цель —
ошибка (или флаг в отчёте), а не незаметно растянутая рука.

Оси фигуры как в curio.walk: x — её правая сторона, y — вперёд (куда смотрит), z — вверх.
Правая сторона — суффикс .r и знак s=+1, левая — .l и s=−1.

Углы суставов в градусах, положительные — «как у человека»:
  pelvis/spine/chest/neck/head: bend — наклон вперёд, side — вбок вправо, turn — поворот влево;
  clav: shrug — плечо вверх, forward — плечо вперёд;
  shoulder: forward — рука вперёд (подъём), out — в сторону, twist — внутрь;
  elbow: bend — сгиб (0 — прямая рука), twist — пронация (ладонь назад);
  wrist: flex — кисть к ладони, dev — к большому пальцу;
  hip: flex — бедро вперёд, out — в сторону, twist — внутрь;
  knee: bend — сгиб; ankle: flex — носок вверх, roll — наружу; toe: bend — пальцы вверх.
"""

from dataclasses import dataclass, field, replace
from math import degrees

import numpy as np

from .. import _native
from .geom import X, Y, Z, angle_between, frame, ortho_part, rx, ry, rz, unit, v3

SIDES = {"r": 1, "l": -1}

# Порядок важен: родитель всегда раньше ребёнка.
JOINTS = (
    ("pelvis", None),
    ("spine", "pelvis"),
    ("chest", "spine"),
    ("neck", "chest"),
    ("head", "neck"),
    ("clav.r", "chest"),
    ("shoulder.r", "clav.r"),
    ("elbow.r", "shoulder.r"),
    ("wrist.r", "elbow.r"),
    ("clav.l", "chest"),
    ("shoulder.l", "clav.l"),
    ("elbow.l", "shoulder.l"),
    ("wrist.l", "elbow.l"),
    ("hip.r", "pelvis"),
    ("knee.r", "hip.r"),
    ("ankle.r", "knee.r"),
    ("toe.r", "ankle.r"),
    ("hip.l", "pelvis"),
    ("knee.l", "hip.l"),
    ("ankle.l", "knee.l"),
    ("toe.l", "ankle.l"),
)
PARENT = dict(JOINTS)
ORDER = [j for j, _ in JOINTS]
_PARENTS = tuple(ORDER.index(par) if par else None for _, par in JOINTS)

# Пределы суставов (градусы). Источник — средние амплитуды движений взрослого
# (ортопедические таблицы), с запасом для рисованной игры.
LIMITS = {
    "pelvis": {"bend": (-30, 60), "side": (-25, 25), "turn": (-180, 180)},
    "spine": {"bend": (-25, 45), "side": (-25, 25), "turn": (-35, 35)},
    "chest": {"bend": (-20, 35), "side": (-20, 20), "turn": (-35, 35)},
    "neck": {"bend": (-40, 45), "side": (-30, 30), "turn": (-55, 55)},
    "head": {"bend": (-30, 30), "side": (-20, 20), "turn": (-35, 35)},
    "clav": {"shrug": (-10, 35), "forward": (-15, 25)},
    "shoulder": {"forward": (-55, 180), "out": (-30, 180), "twist": (-80, 95)},
    "elbow": {"bend": (-5, 150), "twist": (-85, 90)},
    "wrist": {"flex": (-70, 80), "dev": (-30, 25)},
    "hip": {"flex": (-25, 130), "out": (-25, 70), "twist": (-40, 45)},
    "knee": {"bend": (-5, 155)},
    "ankle": {"flex": (-50, 30), "roll": (-25, 25)},
    "toe": {"bend": (-30, 65)},
}


def kind(joint):
    return joint.split(".")[0]


def side_of(joint):
    return SIDES.get(joint.split(".")[-1], 0) if "." in joint else 0


def _turns(joint, a):
    """Порядок поворотов и знаки анатомических углов. Оси 0, 1, 2 соответствуют x, y, z."""
    k, s = kind(joint), side_of(joint)
    g = a.get
    if k in ("pelvis", "spine", "chest", "neck", "head"):
        return [(2, g("turn", 0)), (0, -g("bend", 0)), (1, g("side", 0))]
    if k == "clav":
        return [(2, s * g("forward", 0)), (1, -s * g("shrug", 0))]
    if k in ("shoulder", "hip"):
        return [(0, g("forward" if k == "shoulder" else "flex", 0)),
                (1, -s * g("out", 0)), (2, s * g("twist", 0))]
    if k == "elbow":
        return [(0, g("bend", 0)), (2, s * g("twist", 0))]
    if k == "wrist":
        return [(1, s * g("flex", 0)), (0, g("dev", 0))]
    if k == "knee":
        return [(0, -g("bend", 0))]
    if k == "ankle":
        return [(0, g("flex", 0)), (1, s * g("roll", 0))]
    if k == "toe":
        return [(0, g("bend", 0))]
    raise KeyError(joint)


def local_matrix(joint, a):
    """Углы сустава (словарь, градусы) → локальный поворот."""
    return np.asarray(_native.local_matrix(_turns(joint, a)))


def _euler_spine(R):
    # R = Rz(turn) · Rx(−bend) · Ry(side)
    side = np.arctan2(-R[2, 0], R[2, 2])
    bend = -np.arcsin(np.clip(R[2, 1], -1, 1))
    turn = np.arctan2(-R[0, 1], R[1, 1])
    return {"bend": degrees(bend), "side": degrees(side), "turn": degrees(turn)}


def angles_of(joint, R):
    """Обратная задача: локальный поворот → анатомические углы (для проверки пределов)."""
    k, s = kind(joint), side_of(joint)
    if k in ("pelvis", "spine", "chest", "neck", "head"):
        return _euler_spine(R)
    if k == "clav":
        # Rz(s·f) · Ry(−s·sh): первый столбец = (c f c sh, s(...)...). Берём по направлению ключицы.
        d = R @ (s * X)
        return {
            "shrug": degrees(np.arcsin(np.clip(d[2], -1, 1))),
            "forward": degrees(np.arctan2(d[1], s * d[0])),
        }
    if k in ("shoulder", "hip"):
        d = R @ (-Z)  # направление кости в системе родителя
        fwd = degrees(np.arctan2(d[1], -d[2]))
        out = degrees(np.arctan2(s * d[0], np.hypot(d[1], d[2])))
        # Поворот вокруг кости: сравниваем ось сгиба с осью без поворота.
        R0 = rx(fwd) @ ry(-s * out)
        tw = R0.T @ R
        twist = s * degrees(np.arctan2(tw[1, 0], tw[0, 0]))
        key = "forward" if k == "shoulder" else "flex"
        return {key: fwd, "out": out, "twist": twist}
    if k == "elbow":
        d = R @ (-Z)
        bend = degrees(np.arctan2(d[1], -d[2]))
        tw = rx(-bend) @ R
        return {"bend": bend, "twist": s * degrees(np.arctan2(tw[1, 0], tw[0, 0])), "off": degrees(np.arcsin(np.clip(d[0], -1, 1)))}
    if k == "knee":
        d = R @ (-Z)
        return {"bend": degrees(np.arctan2(-d[1], -d[2])), "off": degrees(np.arcsin(np.clip(d[0], -1, 1)))}
    if k == "wrist":
        flex = np.arctan2(-R[2, 0], R[0, 0])
        dev = np.arctan2(-R[1, 2], R[1, 1])
        return {"flex": s * degrees(flex), "dev": degrees(dev), "twist": degrees(np.arcsin(np.clip(R[1, 0], -1, 1)))}
    if k == "ankle":
        flex = np.arctan2(R[2, 1], R[1, 1])
        roll = np.arctan2(R[0, 2], R[0, 0])
        return {"flex": degrees(flex), "roll": s * degrees(roll)}
    if k == "toe":
        d = R @ Y
        return {"bend": degrees(np.arctan2(d[2], d[1]))}
    raise KeyError(joint)


# ------------------------------------------------------------------ пропорции
@dataclass(frozen=True)
class Build:
    """Пропорции фигуры. Все длины — из роста и числа «голов» (высота головы = рост / heads).

    legs — высота тазобедренного сустава в долях роста (у ребёнка ноги короче),
    shoulders / hips — половина расстояния между плечевыми / тазобедренными суставами,
    hand / foot — длина кисти / стопы в долях роста, girth — множитель толщины тела,
    arms — множитель длины рук, neck — множитель длины шеи, sex — 'm' или 'f' (форма груди и таза),
    muscle — развитость мышц (1 — обычный взрослый), fat — жир под кожей (0 — сухой, 1 — полный),
    slope — насколько плечи ниже обычного, доля роста: без него их высоту задаёт размер головы,
    form — готовая форма тела (пол, комплекция, ранг) из physique.py; пусто — таблица anatomy.MUSCLES.
    Руками form не пишут: physique.physique("f", 9, "slim") сразу даёт и кости, и плоть.
    """

    height: float = 176.0
    heads: float = 7.5
    legs: float = 0.51
    shoulders: float = 0.105
    hips: float = 0.052
    hand: float = 0.108
    foot: float = 0.152
    girth: float = 1.0
    arms: float = 1.0
    neck: float = 1.0
    sex: str = "m"
    name: str = "man"
    muscle: float = 1.0
    fat: float = 0.15
    slope: float = 0.0
    form: tuple = ()

    @property
    def head_h(self):
        return self.height / self.heads

    @property
    def grown(self):
        """0 — ребёнок (6 голов и меньше), 1 — взрослый: развитие мышц и формы таза."""
        return float(np.clip((self.heads - 6.0) / 0.9, 0, 1))

    @property
    def adult(self):
        """Мягкие ткани женской фигуры и бёдер двигаются отдельно от костей только у взрослых."""
        return self.grown >= 1 and self.name not in ("teen", "girl", "boy", "child")


MAN = Build()
WOMAN = Build(164, 7.3, 0.505, 0.092, 0.058, 0.106, 0.148, 0.97, sex="f", name="woman", muscle=0.72, fat=0.35)
TEEN = Build(171, 7.1, 0.51, 0.101, 0.05, 0.109, 0.153, 0.9, name="teen", muscle=0.7, fat=0.1)
GIRL = Build(128, 6.0, 0.46, 0.098, 0.05, 0.106, 0.148, 0.92, sex="f", name="girl", muscle=0.4, fat=0.35)
OLD_WOMAN = Build(154, 6.9, 0.49, 0.094, 0.058, 0.106, 0.146, 1.08, 0.98, 0.9, sex="f", name="old_woman", muscle=0.6, fat=0.6)
OLD_MAN = Build(170, 7.3, 0.505, 0.103, 0.052, 0.109, 0.152, 1.04, 1.0, 0.95, name="old_man", muscle=0.75, fat=0.4)
BUILDS = {b.name: b for b in (MAN, WOMAN, TEEN, GIRL, OLD_WOMAN, OLD_MAN)}


def rest_positions(b: Build):
    """Положения суставов в позе покоя (стоит прямо, руки вдоль тела, ладони к бёдрам)."""
    H, hh = b.height, b.head_h
    child = float(np.clip((b.heads - 5.5) / 2.0, 0, 1))
    arm_k = (0.93 + 0.07 * child) * b.arms
    hip_z = b.legs * H
    sh_z = H - 1.47 * hh - b.slope * H  # центр плечевого сустава; акромион на 0,16 hh выше
    head_z = H - 0.7 * hh
    neck_z = head_z - 0.5 * hh * b.neck  # основание шеи — между C7 и ярёмной ямкой
    chest_z = H - 2.18 * hh
    spine_z = hip_z + 0.45 * (chest_z - hip_z)
    upper = 0.186 * H * arm_k
    fore = 0.146 * H * arm_k
    ankle_z = 0.039 * H
    thigh = 0.5 * (hip_z - ankle_z)
    sw, hw = b.shoulders * H, b.hips * H
    foot = b.foot * H
    p = {
        "pelvis": (0, 0, hip_z),
        "spine": (0, -0.04 * hh, spine_z),
        "chest": (0, -0.06 * hh, chest_z),
        "neck": (0, -0.12 * hh, neck_z),
        "head": (0, -0.05 * hh, head_z),
    }
    for n, s in SIDES.items():
        # Звенья рук и ног в покое строго вертикальны: кость идёт по −z своего сустава,
        # поэтому IK и углы считаются без поправок. Естественный развал рук и стоп — в позе.
        p[f"clav.{n}"] = (s * 0.1 * hh, 0.22 * hh, sh_z + 0.07 * hh)
        p[f"shoulder.{n}"] = (s * sw, -0.06 * hh, sh_z)
        p[f"elbow.{n}"] = (s * sw, -0.06 * hh, sh_z - upper)
        p[f"wrist.{n}"] = (s * sw, -0.06 * hh, sh_z - upper - fore)
        p[f"hip.{n}"] = (s * hw, 0, hip_z)
        p[f"knee.{n}"] = (s * hw, 0, hip_z - thigh)
        p[f"ankle.{n}"] = (s * hw, 0, ankle_z)
        p[f"toe.{n}"] = (s * (hw + 0.012 * H), 0.48 * foot, 0.013 * H)
    return {k: v3(v) for k, v in p.items()}


# ------------------------------------------------------------------ цели обратной кинематики
@dataclass(frozen=True)
class Reach:
    """Запястье — в точку at (мир). hand — мировой поворот кисти (столбцы: оси кисти,
    см. hand.py) или None — кисть продолжает предплечье. pole — куда смотрит локоть (точка в мире).
    follow от 0 до 1 — участие ключицы при вытягивании руки вперёд и вверх."""

    at: tuple
    hand: object = None
    pole: tuple = None
    follow: float = 0.0


@dataclass(frozen=True)
class Plant:
    """Стопа на пол: at — точка под лодыжкой на полу (мир), heading — куда смотрит носок
    (градусы, 0 — +y), pitch — подъём носка (градусы), heel — подъём пятки (носок на полу)."""

    at: tuple
    heading: float = 0.0
    pitch: float = 0.0
    heel: float = 0.0
    pole: tuple = None


@dataclass
class Pose:
    """Поза: корень (таз) в мире, углы суставов, цели IK, взгляд."""

    root: tuple = (0.0, 0.0, None)  # z=None — стоит на полу по росту
    heading: float = 0.0  # куда смотрит фигура, градусы вокруг z (0 — на +y, 90 — на −x)
    angles: dict = field(default_factory=dict)
    reach: dict = field(default_factory=dict)  # 'r'/'l' → Reach
    plant: dict = field(default_factory=dict)  # 'r'/'l' → Plant
    look: tuple = None  # точка взгляда в мире
    look_share: float = 0.45  # доля поворота на шею (остальное — голова)
    girdle: bool = True  # поднятая рука сама ведёт ключицу; False — ключица задана точно (запись, физика)
    life: object = None  # life.Life: напряжение мышц, дыхание, качание мягкого, погода

    def copy(self, **kw):
        p = replace(self, angles={k: dict(v) for k, v in self.angles.items()}, reach=dict(self.reach), plant=dict(self.plant))
        for k, v in kw.items():
            setattr(p, k, v)
        return p

    def set(self, joint, **a):
        self.angles.setdefault(joint, {}).update(a)
        return self


def mix_pose(a: Pose, b: Pose, t: float) -> Pose:
    """Смешать две позы (углы и корень линейно; цели — от той, что ближе по t)."""
    out = a.copy()
    ra = np.array([x if x is not None else np.nan for x in a.root], float)
    rb = np.array([x if x is not None else np.nan for x in b.root], float)
    r = ra * (1 - t) + rb * t
    out.root = tuple(None if np.isnan(x) else float(x) for x in r)
    out.heading = a.heading * (1 - t) + b.heading * t
    keys = set(a.angles) | set(b.angles)
    out.angles = {}
    for j in keys:
        da, db = a.angles.get(j, {}), b.angles.get(j, {})
        out.angles[j] = {d: da.get(d, 0) * (1 - t) + db.get(d, 0) * t for d in set(da) | set(db)}
    src = a if t < 0.5 else b
    out.reach, out.plant, out.look = dict(src.reach), dict(src.plant), src.look
    return out


# ------------------------------------------------------------------ решённый скелет
@dataclass
class Skel:
    """Решённая поза: мировые положения p[j] и повороты R[j] суставов, локальные L[j]."""

    build: Build
    p: dict
    R: dict
    L: dict
    notes: list
    life: object = None

    def length(self, a, b):
        return float(np.linalg.norm(self.p[a] - self.p[b]))

    def axis(self, j, local):
        return self.R[j] @ np.asarray(local, float)

    def angles(self, j):
        return angles_of(j, self.L[j])

    def point(self, j, local):
        """Точка в системе сустава (см) → мир."""
        return self.p[j] + self.R[j] @ np.asarray(local, float)

    @property
    def heading_vec(self):
        return self.R["pelvis"] @ Y


class Rig:
    """Скелет одной фигуры. solve(pose) → Skel."""

    def __init__(self, build: Build = MAN):
        self.build = build
        self.wear = ()  # что на теле: одежда держит мягкое (life.held); список ставит Figure
        self.rest = rest_positions(build)
        self.offset = {}
        for j, par in JOINTS:
            self.offset[j] = self.rest[j] - (self.rest[par] if par else 0)
        self.bone = {j: float(np.linalg.norm(self.offset[j])) for j, par in JOINTS if par}

    # длины
    def upper(self, n):
        return self.bone[f"elbow.{n}"]

    def fore(self, n):
        return self.bone[f"wrist.{n}"]

    def thigh(self, n):
        return self.bone[f"knee.{n}"]

    def shin(self, n):
        return self.bone[f"ankle.{n}"]

    def fk(self, root_p, root_R, L, only=None, p=None, R=None):
        p = {} if p is None else p
        R = {} if R is None else R
        for j, par in JOINTS:
            if only is not None and j not in only:
                continue
            if par is None:
                p[j] = v3(root_p)
                R[j] = root_R @ L[j]
            else:
                p[j] = p[par] + R[par] @ self.offset[j]
                R[j] = R[par] @ L[j]
        return p, R

    def subtree(self, j):
        out = {j}
        for c, par in JOINTS:
            if par in out:
                out.add(c)
        return out

    def solve(self, pose: Pose) -> Skel:
        b = self.build
        notes = []
        turns = [_turns(j, pose.angles.get(j, {})) for j in ORDER]
        rp = list(pose.root)
        if rp[2] is None:
            rp[2] = self.rest["pelvis"][2]
        root_R = rz(pose.heading)
        offsets = np.asarray([self.offset[j] for j in ORDER], float)
        arrays = _native.forward(rp, root_R.tolist(), _PARENTS, offsets, turns)
        p, R, L = (dict(zip(ORDER, values)) for values in arrays)
        for n in SIDES:
            if pose.girdle and n not in pose.reach:
                self._girdle(n, p, R, L)
        for n, goal in pose.plant.items():
            self._plant(n, goal, p, R, L, notes, root_R)
        for n, goal in pose.reach.items():
            self._reach(n, goal, p, R, L, notes)
        if pose.look is not None:
            self._look(pose.look, pose.look_share, p, R, L, notes)
        sk = Skel(b, p, R, L, notes, pose.life)
        return sk

    # ---------------- IK
    @staticmethod
    def two_bone(a, t, l1, l2, pole, notes, name):
        """Средний сустав двухзвенника. Длины сохраняются; недостижимая цель — заметка и упор."""
        joint, target, overshoot, close = _native.two_bone(a, t, l1, l2, pole)
        if overshoot is not None:
            notes.append(("unreachable", name, round(overshoot, 2)))
        if close is not None:
            notes.append(("too_close", name, round(close, 2)))
        return np.asarray(joint), np.asarray(target)

    def _girdle(self, n, p, R, L):
        """Рука выше 35° поднимается вместе с ключицей: плечо идёт вверх и вперёд, как у человека.
        Направление самой руки в мире остаётся заданным — едет только плечевой сустав."""
        sh, clav = f"shoulder.{n}", f"clav.{n}"
        d = R[clav].T @ R[sh] @ (-Z)
        up = degrees(np.arccos(np.clip(-d[2], -1, 1)))
        if up <= 35:
            return
        a = angles_of(clav, L[clav])
        k = (up - 35) / 135
        a["shrug"] = min(a["shrug"] + 24 * k, LIMITS["clav"]["shrug"][1])
        a["forward"] = float(np.clip(a["forward"] + 10 * k * d[1], *LIMITS["clav"]["forward"]))
        world = R[sh]
        L[clav] = local_matrix(clav, a)
        L[sh] = (R["chest"] @ L[clav]).T @ world
        self.fk(p["pelvis"], R["pelvis"] @ L["pelvis"].T, L, only=self.subtree(clav), p=p, R=R)

    def _reach(self, n, goal: Reach, p, R, L, notes):
        s = SIDES[n]
        sh, el, wr = f"shoulder.{n}", f"elbow.{n}", f"wrist.{n}"
        chest = R["chest"]
        if goal.follow:
            # Дуга ключицы переносит весь плечевой сустав, длины костей неизменны.
            # Поворот плавно включается по мере выноса запястья из нейтральной позы.
            clav = f"clav.{n}"
            d = chest.T @ (v3(goal.at) - p[sh]) / (self.upper(n) + self.fore(n))
            angles = angles_of(clav, L[clav])
            for key, amount, span in (("forward", d[1], 19), ("shrug", d[2] + 0.45, 24)):
                u = np.clip(amount, 0, 1)
                delta = np.clip(goal.follow, 0, 1) * span * u * u * (3 - 2 * u)
                angles[key] = np.clip(angles[key] + delta, *LIMITS["clav"][key])
            L[clav] = local_matrix(clav, angles)
            R[clav] = chest @ L[clav]
            p[sh] = p[clav] + R[clav] @ self.offset[sh]
        S = p[sh]
        pole = goal.pole
        if pole is None:
            pole = S + chest @ v3(s * 0.45, -0.75, -0.55) * 40
        E, T = self.two_bone(S, v3(goal.at), self.upper(n), self.fore(n), pole, notes, f"рука {n}")
        u = unit(E - S)
        f = unit(T - E)
        bend_dir = ortho_part(f, u)
        if np.linalg.norm(bend_dir) < 1e-4:
            bend_dir = ortho_part(v3(pole) - S, u)
        Rw = frame(y=unit(bend_dir, Y), z=-u)
        # frame(y, z) строит x = y × z
        L[sh] = R[f"clav.{n}"].T @ Rw
        bend = degrees(angle_between(u, f))
        if bend > LIMITS["elbow"]["bend"][1] + 1:
            notes.append(("elbow_bend", n, round(bend, 1)))
        if goal.hand is not None:
            F0 = Rw @ rx(bend)
            rel = F0.T @ np.asarray(goal.hand, float)
            alpha = np.arctan2(rel[1, 0], rel[0, 0])
            tw = s * degrees(alpha)
            lo, hi = LIMITS["elbow"]["twist"]
            if not lo - 1 <= tw <= hi + 1:
                notes.append(("forearm_twist", n, round(tw, 1)))
            W = rz(-degrees(alpha)) @ rel
            L[el] = rx(bend) @ rz(degrees(alpha))
            L[wr] = W
            wrist = angles_of(wr, W)
            for key, (lo, hi) in LIMITS["wrist"].items():
                value = wrist[key]
                if not lo - 1 <= value <= hi + 1:
                    notes.append(("wrist_limit", n, key, round(value, 1)))
        else:
            L[el] = rx(bend) @ rz(L_twist_keep(L[el]))
        self.fk(p["pelvis"], R["pelvis"] @ L["pelvis"].T, L, only=self.subtree(sh), p=p, R=R)

    def _plant(self, n, goal: Plant, p, R, L, notes, root_R):
        hp, kn, an, to = f"hip.{n}", f"knee.{n}", f"ankle.{n}", f"toe.{n}"
        ankle_h = self.rest[an][2]
        heading = rz(goal.heading)
        # Стопа: пятка/носок; при heel>0 — перекат на носке (точка носка остаётся на полу).
        foot_R = heading @ rx(goal.pitch - goal.heel)
        A = v3(goal.at) + foot_R @ v3(0, 0, ankle_h)
        if goal.heel:
            toe_ground = v3(goal.at) + heading @ v3(0, self.rest[to][1] - self.rest[an][1], 0)
            A = toe_ground + foot_R @ (v3(0, 0, ankle_h) - v3(0, self.rest[to][1] - self.rest[an][1], 0))
        Hj = p[hp]
        pole = goal.pole if goal.pole is not None else Hj + unit(np.cross(heading @ X, v3(A) - Hj)) * 200
        K, A = self.two_bone(Hj, A, self.thigh(n), self.shin(n), pole, notes, f"нога {n}")
        u = unit(K - Hj)
        f = unit(A - K)
        bend_dir = -ortho_part(f, u)
        if np.linalg.norm(bend_dir) < 1e-4:
            bend_dir = -ortho_part(v3(pole) - Hj, u)
        Rw = frame(y=unit(bend_dir, -Y), z=-u)
        L[hp] = R["pelvis"].T @ Rw
        bend = degrees(angle_between(u, f))
        L[kn] = rx(-bend)
        shin_R = Rw @ L[kn]
        L[an] = shin_R.T @ foot_R
        if goal.heel:
            L[to] = rx(goal.heel)
        self.fk(p["pelvis"], R["pelvis"] @ L["pelvis"].T, L, only=self.subtree(hp), p=p, R=R)

    def _look(self, target, share, p, R, L, notes):
        """Взгляд: шея берёт долю поворота, голова — остальное; с пределами."""
        d = unit(v3(target) - p["head"])
        dc = R["chest"].T @ d
        turn = degrees(np.arctan2(-dc[0], dc[1]))
        bend = degrees(np.arctan2(-dc[2], np.hypot(dc[0], dc[1])))
        ln, lh = LIMITS["neck"], LIMITS["head"]
        tn = np.clip(turn * share, *ln["turn"])
        th = np.clip(turn - tn, *lh["turn"])
        bn = np.clip(bend * share, *ln["bend"])
        bh = np.clip(bend - bn, *lh["bend"])
        if abs(turn - tn - th) > 2 or abs(bend - bn - bh) > 2:
            notes.append(("look_limit", round(turn, 1), round(bend, 1)))
        L["neck"] = local_matrix("neck", {"turn": tn, "bend": bn})
        L["head"] = local_matrix("head", {"turn": th, "bend": bh})
        self.fk(p["pelvis"], R["pelvis"] @ L["pelvis"].T, L, only=self.subtree("neck"), p=p, R=R)


def L_twist_keep(Lel):
    """Поворот предплечья из уже заданных углов (локоть без цели кисти)."""
    d = Lel @ (-Z)
    bend = degrees(np.arctan2(d[1], -d[2]))
    tw = rx(-bend) @ Lel
    return degrees(np.arctan2(tw[1, 0], tw[0, 0]))


RELAXED = {
    # Руки висят свободно: чуть в стороны, локти мягко согнуты, ладони к бёдрам.
    "shoulder.r": {"out": 6, "forward": 2},
    "shoulder.l": {"out": 6, "forward": 2},
    "elbow.r": {"bend": 12, "twist": 18},
    "elbow.l": {"bend": 12, "twist": 18},
    "wrist.r": {"flex": 6},
    "wrist.l": {"flex": 6},
    "chest": {"bend": 2},
    "neck": {"bend": 6},
    "head": {"bend": -4},
}


def stand(rig: Rig, at=(0, 0), heading=0.0, stance=0.0, soft=0.3, **angles):
    """Стоит на полу: обе стопы поставлены, ширина стойки stance (см к норме).
    soft — насколько таз ниже прямых ног (см): колени не «заперты», нога живая."""
    pose = Pose(root=(at[0], at[1], rig.rest["pelvis"][2] - soft), heading=heading)
    for j, a in RELAXED.items():
        pose.set(j, **a)
    for j, a in angles.items():
        pose.set(j.replace("_", "."), **a)
    Rh = rz(heading)
    for n, s in SIDES.items():
        a = rig.rest[f"ankle.{n}"]
        g = v3(at[0], at[1], 0) + Rh @ v3(a[0] + s * stance / 2, a[1], 0)
        pose.plant[n] = Plant(tuple(g), heading - s * 6)
    return pose


def sit(rig: Rig, seat_z, at=(0, 0), heading=0.0, knee_gap=0.0, feet_fwd=None, slouch=8.0):
    """Сидит на сиденье высотой seat_z (верх сиденья, см от пола). at — точка под тазом.

    Таз опирается седалищными буграми: тазобедренные суставы выше сиденья на 0,055 роста.
    Стопы — на полу под коленями (или дальше на feet_fwd см), колени чуть разведены.
    """
    b = rig.build
    H = b.height
    pose = Pose(root=(at[0], at[1], seat_z + 0.055 * H), heading=heading)
    pose.set("pelvis", bend=-6)
    pose.set("spine", bend=slouch * 0.6)
    pose.set("chest", bend=slouch * 0.6)
    pose.set("neck", bend=-slouch * 0.5)
    Rh = rz(heading)
    thigh = rig.thigh("r")
    fwd = thigh * 0.97 if feet_fwd is None else feet_fwd
    for n, s in SIDES.items():
        hx = rig.rest[f"hip.{n}"][0]
        g = v3(at[0], at[1], 0) + Rh @ v3(hx + s * (knee_gap / 2 + 2), fwd + 0.02 * H, 0)
        pose.plant[n] = Plant(tuple(g), heading - s * 8)
    for j, a in RELAXED.items():
        if kind(j) in ("shoulder", "elbow", "wrist"):
            pose.set(j, **a)
    # Высокое сиденье (ребёнок на взрослой скамье): если стопы не достают пола, ноги висят —
    # голень свисает чуть вперёд, носки опущены, — а не тянутся к полу с ошибкой IK.
    if any(n[0] == "unreachable" and "нога" in str(n[1]) for n in rig.solve(pose).notes):
        pose.plant = {}
        for n in SIDES:
            pose.set(f"hip.{n}", flex=86)
            pose.set(f"knee.{n}", bend=74)
            pose.set(f"ankle.{n}", flex=-18)
    return pose
