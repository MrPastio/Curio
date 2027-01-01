"""Движение живых людей: запись BVH → скелет Curio, клип с опорными стопами.

    clip = load_bvh("07_01.bvh")            # запись на эталонный скелет
    pose = clip.pose(rig, t, at=(0, 0), heading=90)

Перенос идёт по поворотам костей относительно Т-позы, а не по углам Эйлера исходника: у чужих
скелетов другие оси и длины. Плоскости локтя и колена берутся из самих костей — у нас это шарниры,
лишнего бокового сгиба в них быть не может. Стопа, которая у живого человека стояла, у нас стоит
насмерть: в опоре она прибита к полу, а в переносе ошибка разгоняется от одной опоры к другой.

Клип хранит движение в долях длины ноги, поэтому одна запись годится и взрослому, и ребёнку.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from .geom import X, Y, rx, ry, rz, v3
from .rig import LIMITS, MAN, SIDES, Plant, Pose, Rig, angles_of, local_matrix

# Наш сустав → имена в BVH (MotionBuilder, CMU, Mixamo, LAFAN1): берётся первое найденное.
NAMES = {
    "pelvis": ("Hips", "hip", "pelvis"),
    "low": ("LowerBack", "Spine"),
    "mid": ("Spine", "Spine1"),
    "chest": ("Spine2", "Spine1", "Chest"),
    "neck": ("Neck1", "Neck"),
    "head": ("Head",),
    "clav": ("{S}Shoulder", "{S}Collar"),
    "shoulder": ("{S}Arm", "{S}UpArm"),
    "elbow": ("{S}ForeArm", "{S}LowArm"),
    "wrist": ("{S}Hand",),
    "hip": ("{S}UpLeg", "{S}Thigh"),
    "knee": ("{S}Leg", "{S}Shin"),
    "ankle": ("{S}Foot",),
    "toe": ("{S}ToeBase", "{S}Toe"),
}
SIDE_NAME = {"r": "Right", "l": "Left"}
# BVH: X — влево от человека, Y — вверх, Z — вперёд. У нас x — вправо, y — вперёд, z — вверх.
AXES = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])

BODY = ("pelvis", "spine", "chest", "neck", "head", "clav.r", "shoulder.r", "elbow.r", "wrist.r",
        "clav.l", "shoulder.l", "elbow.l", "wrist.l")  # fmt: skip


# ------------------------------------------------------------------ файл BVH
def parse_bvh(text):
    """→ (имена, родители, смещения, каналы, кадры, шаг времени)."""
    names, parent, offset, chans, stack = [], [], [], [], []
    lines = iter(text.splitlines())
    end = False
    for line in lines:
        w = line.split()
        if not w:
            continue
        if w[0] in ("ROOT", "JOINT"):
            names.append(w[1].split(":")[-1])
            parent.append(stack[-1] if stack else -1)
            offset.append(None)
            chans.append([])
        elif w[0] == "End":
            end = True
        elif w[0] == "{":
            stack.append(-1 if end else len(names) - 1)
        elif w[0] == "}":
            stack.pop()
            end = False
        elif w[0] == "OFFSET" and not end:
            offset[-1] = [float(x) for x in w[1:4]]
        elif w[0] == "CHANNELS":
            chans[-1] = w[2:]
        elif w[0] == "MOTION":
            break
    n = int(next(lines).split()[-1])
    dt = float(next(lines).split()[-1])
    rows = np.array([[float(x) for x in next(lines).split()] for _ in range(n)])
    return names, parent, np.array(offset), chans, rows, dt


def _axis_rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((len(a), 3, 3))
    i, j = {"X": (1, 2), "Y": (2, 0), "Z": (0, 1)}[axis]
    k = 3 - i - j
    R[:, k, k] = 1
    R[:, i, i] = R[:, j, j] = c
    R[:, i, j], R[:, j, i] = -s, s
    return R


def _world(names, parent, offset, chans, rows):
    """Мировые положения и повороты всех костей во всех кадрах (в осях BVH)."""
    P, R, at = [], [], 0
    for i, nm in enumerate(names):
        L = np.broadcast_to(np.eye(3), (len(rows), 3, 3))
        pos = np.broadcast_to(offset[i], (len(rows), 3)).copy()
        for c in chans[i]:
            v = rows[:, at]
            at += 1
            if c.endswith("position"):
                pos[:, "XYZ".index(c[0])] = v if parent[i] < 0 else v + 0 * pos[:, 0]
            else:
                L = L @ _axis_rot(c[0], v)
        if parent[i] < 0:
            P.append(pos)
            R.append(L)
        else:
            q = parent[i]
            P.append(P[q] + (R[q] @ pos[:, :, None])[:, :, 0])
            R.append(R[q] @ L)
    return P, R


# ------------------------------------------------------------------ сглаживание и повороты
def smooth(x, fps, cut):
    """Нулевая фаза, гауссово окно с частотой среза cut Гц: дрожь маркеров, а не движение."""
    s = fps / (2 * np.pi * cut) * 1.18
    r = int(np.ceil(4 * s))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    y = np.asarray(x, float)
    flat = y.reshape(len(y), -1)
    pad = np.vstack([2 * flat[:1] - flat[r:0:-1] if len(flat) > r else np.repeat(flat[:1], r, 0), flat,
                     2 * flat[-1:] - flat[-2 : -r - 2 : -1] if len(flat) > r + 1 else np.repeat(flat[-1:], r, 0)])  # fmt: skip
    out = np.stack([np.convolve(pad[:, j], k, "valid") for j in range(flat.shape[1])], 1)
    return out.reshape(y.shape)


def orthonormal(R):
    """Ближайшие повороты к почти-поворотам (после усреднения матриц)."""
    u, _, vt = np.linalg.svd(R)
    d = np.sign(np.linalg.det(u @ vt))
    u[..., :, 2] *= d[..., None]
    return u @ vt


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _hinge(u, f, y0, lo=12.0, hi=30.0):
    """Поперечная ось кости u, согнутой шарниром к f: плоскость сгиба, а у прямой ноги или руки,
    где плоскости нет, — ось y0 из записанного поворота."""
    b = f - np.sum(f * u, -1, keepdims=True) * u
    bend = np.degrees(np.arctan2(np.linalg.norm(b, axis=-1), np.sum(f * u, -1)))
    w = np.clip((bend - lo) / (hi - lo), 0, 1)
    w = (w * w * (3 - 2 * w))[:, None]
    y = w * _unit(b) + (1 - w) * _unit(y0 - np.sum(y0 * u, -1, keepdims=True) * u)
    return _unit(y - np.sum(y * u, -1, keepdims=True) * u), bend


def _frame(y, z):
    return np.stack([np.cross(y, z), y, z], axis=-1)


# ------------------------------------------------------------------ клип
@dataclass
class Clip:
    """Движение в системе эталонного скелета. Все длины — в долях длины ноги (бедро + голень).

    root (n, 3) — центр между тазобедренными суставами, z от пола; R (n, 13, 3, 3) — повороты BODY
    (таз — мировой, остальные — относительно родителя); foot (n, 2, 7) — лодыжка x, y, z, курс,
    тангаж (носок вверх, градусы), сгиб пальцев, разворот колена от курса стопы; down (n, 2) — стопа на полу. Порядок стоп: r, l.
    """

    root: np.ndarray
    R: np.ndarray
    foot: np.ndarray
    down: np.ndarray
    fps: float = 30.0
    name: str = ""
    loop: bool = False
    shift: np.ndarray = field(default_factory=lambda: np.zeros(2))  # путь за один оборот цикла
    note: str = ""

    def __len__(self):
        return len(self.root)

    @property
    def dur(self):
        return (len(self) - (0 if self.loop else 1)) / self.fps

    def cut(self, a, b):
        i, j = int(round(a * self.fps)), int(round(b * self.fps)) + 1
        return replace(self, root=self.root[i:j], R=self.R[i:j], foot=self.foot[i:j], down=self.down[i:j])

    def facing(self, i=0):
        """Курс таза в кадре i, градусы."""
        f = self.R[i, 0] @ Y
        return float(np.degrees(np.arctan2(-f[0], f[1])))

    def home(self, i=0):
        """Клип, начинающийся из начала координат лицом на +y."""
        T = rz(-self.facing(i))
        c = np.array([*self.root[i, :2], 0.0])
        out = replace(self, root=(self.root - c) @ T.T, R=self.R.copy(), foot=self.foot.copy())
        out.R[:, 0] = T @ self.R[:, 0]
        out.foot[..., :3] = (self.foot[..., :3] - c) @ T.T
        out.foot[..., 3] = self.foot[..., 3] - self.facing(i)
        out.shift = (T[:2, :2] @ self.shift) if self.loop else self.shift
        return out

    def mirror(self):
        """Зеркально: правая рука становится левой."""
        M = np.diag([-1.0, 1, 1])
        swap = [0, 1, 2, 3, 4, 9, 10, 11, 12, 5, 6, 7, 8]
        foot = self.foot[:, ::-1].copy()
        foot[..., 0] *= -1
        foot[..., 3] *= -1
        foot[..., 6:] *= -1
        return replace(self, root=self.root * (-1, 1, 1), R=M @ self.R[:, swap] @ M, foot=foot, down=self.down[:, ::-1],
                       shift=self.shift * (-1, 1))  # fmt: skip

    def sample(self, t):
        """Кадр в момент t (с): корень, повороты, стопы, опора — между кадрами плавно."""
        n = len(self)
        x = t * self.fps
        turns = 0
        if self.loop:
            turns, x = divmod(x, n)
            i = int(x)
            j = (i + 1) % n
        else:
            x = float(np.clip(x, 0, n - 1))
            i = min(int(x), n - 2)
            j = i + 1
        w = x - i
        jump = np.array([*self.shift, 0.0]) if self.loop and j < i else 0.0
        base = np.array([*(self.shift * turns), 0.0])
        root = self.root[i] * (1 - w) + (self.root[j] + jump) * w + base
        R = orthonormal(self.R[i] * (1 - w) + self.R[j] * w)
        fa, fb = self.foot[i], self.foot[j].copy()
        for q in (3, 6)[: foot_turns(fa)]:
            fb[:, q] = fa[:, q] + (fb[:, q] - fa[:, q] + 180) % 360 - 180
        foot = fa * (1 - w) + fb * w
        foot[:, :3] += base + jump * w
        return root, R, foot, self.down[i] | self.down[j] if w > 0 else self.down[i]

    def pose(self, rig: Rig, t, at=(0.0, 0.0), heading=0.0):
        """Поза фигуры rig в момент t; at и heading — откуда и куда начинается клип."""
        root, R, foot, _ = self.sample(t)
        return to_pose(rig, root, R, foot, at, heading)


def foot_turns(foot):
    return 2 if foot.shape[-1] > 6 else 1


def knee_pole(hip, ankle, lat):
    """Точка, на которую смотрит колено: lat — ось сгиба (вправо). Верно для любой позы ноги — и когда
    голень позади, где правило «колено смотрит туда же, куда стопа» выворачивает его назад."""
    d = v3(ankle) - v3(hip)
    f = np.cross(lat, d)
    return tuple(v3(hip) + f / max(np.linalg.norm(f), 1e-6) * 200)


def to_pose(rig, root, R, foot, at=(0.0, 0.0), heading=0.0):
    k = rig.thigh("r") + rig.shin("r")
    T = rz(heading)
    ankle = rig.rest["ankle.r"][2]
    # Таз по высоте: длина ног — в долях, а лодыжка над полом — своя у каждого телосложения.
    p = T @ (root * k) + v3(at[0], at[1], ankle * (1 - k * ANKLE / ankle) if ANKLE else 0)
    pose = Pose(root=tuple(p), heading=0.0, girdle=False)
    for j, L in zip(BODY, R):
        a = angles_of(j, T @ L if j == "pelvis" else L)
        a.pop("off", None)
        if j.startswith("wrist"):
            a.pop("twist", None)
        pose.angles[j] = a
    for i, n in enumerate(SIDES):
        A = T @ (foot[i, :3] * k) + v3(at[0], at[1], ankle * (1 - k * ANKLE / ankle) if ANKLE else 0)
        hd, pitch = float(foot[i, 3] + heading), float(foot[i, 4])
        g = A - rz(hd) @ rx(pitch) @ v3(0, 0, ankle)
        hip = p + v3(*(pose_hip(rig, T @ R[0], n)))
        knee = float(foot[i, 6]) if foot.shape[-1] > 6 else 0.0
        pose.plant[n] = Plant(tuple(g), hd, pitch, 0.0, knee_pole(hip, A, rz(hd + knee) @ X))
        pose.set(f"toe.{n}", bend=float(foot[i, 5]))
    return pose


def pose_hip(rig, Rp, n):
    return Rp @ rig.offset[f"hip.{n}"]


_REF = Rig(MAN)
ANKLE = _REF.rest["ankle.r"][2] / (_REF.thigh("r") + _REF.shin("r"))  # высота лодыжки эталона в долях ноги


# ------------------------------------------------------------------ перенос
def load_bvh(path, fps=30.0, rest="auto", cut=7.0, name=None, legs=None):
    """Запись BVH → Clip. rest: 'frame0' — первый кадр Т-поза (набор CMU), 'zero' — Т-поза при
    нулевых углах (Mixamo), 'auto' — определить самому. cut — срез дрожи, Гц.

    legs — поправка длины ног записи (None — подобрать). Скелеты в базах подогнаны по маркерам, и
    ноги в них обычно длиннее настоящих на 1–3 %: человек стоит на полусогнутых. У живого стоящего
    колено почти прямое, по нему длина и возвращается на место."""
    names, parent, offset, chans, rows, dt = parse_bvh(open(path, encoding="utf-8", errors="replace").read())
    src = 1.0 / dt
    P, G = _world(names, parent, offset, chans, np.vstack([rows, np.zeros_like(rows[:1])]))
    idx = {}

    def find(key, side=""):
        for nm in NAMES[key]:
            nm = nm.format(S=SIDE_NAME.get(side, ""))
            if nm in names:
                return names.index(nm)
        raise ValueError(f"в записи нет кости {key} ({', '.join(NAMES[key])})")

    for key in NAMES:
        for n in SIDES if "{S}" in NAMES[key][0] else ("",):
            idx[f"{key}.{n}" if n else key] = find(key, n)
    if rest == "auto":
        arm = P[idx["elbow.r"]][0] - P[idx["shoulder.r"]][0]
        rest = "frame0" if abs(arm[1]) < 0.35 * np.linalg.norm(arm) and np.linalg.norm(rows[0, 6:] - rows[1, 6:]) > 60 else "zero"
    T0 = 0 if rest == "frame0" else len(rows)
    first = 1 if rest == "frame0" else 0
    keep = np.arange(first, len(rows))

    Q = {}  # поворот кости от Т-позы, в наших осях
    pos = {}
    for k, i in idx.items():
        q = AXES @ G[i][keep] @ G[i][T0].T @ AXES.T
        Q[k] = orthonormal(smooth(q, src, cut))
        pos[k] = smooth(P[i][keep] @ AXES.T, src, cut)
    tp = {k: P[i][T0] @ AXES.T for k, i in idx.items()}

    leg_src = np.mean([np.linalg.norm(tp[f"{a}.{s}"] - tp[f"{b}.{s}"]) for s in SIDES for a, b in (("hip", "knee"), ("knee", "ankle"))]) * 2
    if legs is None:
        legs = leg_scale(np.stack([np.linalg.norm(pos[f"ankle.{s}"] - pos[f"hip.{s}"], axis=1) for s in SIDES]) / leg_src)
    leg_src = leg_src * legs

    n = len(keep)
    body = np.zeros((n, len(BODY), 3, 3))
    W = {"pelvis": Q["pelvis"], "chest": Q["chest"], "neck": Q["neck"], "head": Q["head"]}
    W["spine"] = orthonormal(0.5 * Q["low"] + 0.5 * Q["mid"])
    for s, sg in SIDES.items():
        sh, el, wr, cl = (f"{j}.{s}" for j in ("shoulder", "elbow", "wrist", "clav"))
        # Ключица: наклон плечевого пояса — по тому, куда ушёл сам плечевой сустав.
        d0 = _unit(tp[sh] - tp[cl])
        d = _unit(pos[sh] - pos[cl])
        rel = np.einsum("nji,nj->ni", Q["chest"], d)  # в осях груди
        # Рукоятка грудины смещена вперёд, поэтому считаем отклонение от Т-позы, а не само направление.
        shrug = np.degrees(np.arcsin(np.clip(rel[:, 2], -1, 1)) - np.arcsin(np.clip(d0[2], -1, 1)))
        fwd = np.degrees(np.arctan2(rel[:, 1], sg * rel[:, 0]) - np.arctan2(d0[1], sg * d0[0]))
        shrug = np.clip(shrug, *LIMITS["clav"]["shrug"])
        fwd = np.clip(fwd, *LIMITS["clav"]["forward"])
        W[cl] = np.stack([W["chest"][i] @ local_matrix(cl, {"shrug": a, "forward": b}) for i, (a, b) in enumerate(zip(shrug, fwd))])
        # Рука: в Т-позе ладони вниз — это наша рука, отведённая в сторону без скручивания.
        u, f = _unit(pos[el] - pos[sh]), _unit(pos[wr] - pos[el])
        lift = np.degrees(np.arcsin(np.clip(_unit(tp[el] - tp[sh])[2], -1, 1)))
        rest_R = ry(-sg * (90 + lift))
        y, bend = _hinge(u, f, (Q[sh] @ rest_R)[:, :, 1])
        W[sh] = _frame(y, -u)
        E = np.stack([W[sh][i] @ rx(b) for i, b in enumerate(bend)])
        rel = np.swapaxes(E, 1, 2) @ Q[el] @ rest_R
        tw = np.unwrap(np.arctan2(rel[:, 1, 0], rel[:, 0, 0]))
        tw -= 2 * np.pi * np.round(np.median(tw) / (2 * np.pi))
        lo, hi = LIMITS["elbow"]["twist"]
        tw = sg * np.radians(np.clip(sg * np.degrees(tw), lo, hi))
        W[el] = np.stack([E[i] @ rz(np.degrees(a)) for i, a in enumerate(tw)])
        W[wr] = Q[wr] @ rest_R
    parent_of = {"spine": "pelvis", "chest": "spine", "neck": "chest", "head": "neck"}
    for i, j in enumerate(BODY):
        if j == "pelvis":
            body[:, i] = W[j]
            continue
        k, _, s = j.partition(".")
        par = parent_of.get(k) or {"clav": "chest", "shoulder": f"clav.{s}", "elbow": f"shoulder.{s}", "wrist": f"elbow.{s}"}[k]
        L = np.swapaxes(W[par], 1, 2) @ W[j]
        if k == "wrist":
            L = np.stack([local_matrix(j, {q: float(np.clip(v, *LIMITS["wrist"][q])) for q, v in angles_of(j, m).items() if q != "twist"}) for m in L])
        body[:, i] = L

    root = 0.5 * (pos["hip.r"] + pos["hip.l"]) / leg_src
    foot = np.zeros((n, 2, 7))
    toe_z = np.zeros((n, 2))
    for i, s in enumerate(SIDES):
        F = Q[f"ankle.{s}"]
        v = F @ Y
        foot[:, i, :3] = pos[f"ankle.{s}"] / leg_src
        foot[:, i, 3] = np.degrees(np.unwrap(np.arctan2(-v[:, 0], v[:, 1])))
        foot[:, i, 4] = np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))
        lat = Q[f"hip.{s}"] @ X
        foot[:, i, 6] = np.degrees(np.unwrap(np.arctan2(lat[:, 1], lat[:, 0]) - np.radians(foot[:, i, 3])))
        foot[:, i, 6] -= 360 * np.round(np.median(foot[:, i, 6]) / 360)
        toe_z[:, i] = pos[f"toe.{s}"][:, 2] / leg_src
    clip = _ground(root, body, foot, toe_z, src)
    clip.name = name or str(path).rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return resample(clip, fps)


def leg_scale(d):
    """d (…, n) — расстояния бедро — лодыжка в долях длины ноги. Верхние 15 % — почти прямая нога
    (колено 6°, как в норме походки)."""
    return float(np.clip(np.mean(np.percentile(d, 85, axis=-1)) / 0.9985, 0.95, 1.0))


def _runs(mask):
    """Отрезки [a, b) подряд идущих True."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _heel_toe(foot, A):
    """Точки пятки и носка на подошве (в долях ноги) по лодыжке, курсу и тангажу. Подушечка под
    пальцами круглая: на перекате она катится, и точка носка — та, что стояла под ней сначала."""
    L = _REF.thigh("r") + _REF.shin("r")
    b = _REF.build
    heel, toe = -0.22 * b.foot * b.height / L, (_REF.rest["toe.r"][1]) / L
    hd, pt = np.radians(foot[:, 3]), np.radians(foot[:, 4])
    f = np.stack([-np.sin(hd) * np.cos(pt), np.cos(hd) * np.cos(pt), np.sin(pt)], 1)
    up = np.stack([np.sin(hd) * np.sin(pt), -np.cos(hd) * np.sin(pt), np.cos(pt)], 1)
    r = _REF.rest["toe.r"][2] / L
    flat = np.stack([-np.sin(hd), np.cos(hd), np.zeros(len(hd))], 1)
    ball = A + f * toe - up * (ANKLE - r)
    return A + f * heel - up * ANKLE, ball - [0, 0, r] + flat * (r * np.minimum(pt, 0))[:, None]


def _ground(root, body, foot, toe_z, fps):
    """Пол, опоры и прибитые стопы. Пол — уровень, на котором подошва чаще всего неподвижна."""
    n = len(root)
    still = []
    for i in range(2):
        for P in _heel_toe(foot[:, i], foot[:, i, :3]):
            v = np.linalg.norm(np.gradient(P, axis=0), axis=1) * fps
            still.append(P[v < 0.25])
    plane = _floor(np.vstack(still), foot)
    level = lambda q: plane[0] + q[..., 0] * plane[1] + q[..., 1] * plane[2]  # noqa: E731
    root[:, 2] -= level(root)
    foot[..., 2] -= level(foot)
    down = np.zeros((n, 2), bool)
    for i in range(2):
        A = foot[:, i, :3].copy()
        heel, toe = _heel_toe(foot[:, i], A)
        on = {}
        for nm, P in (("heel", heel), ("toe", toe)):
            v = np.linalg.norm(np.gradient(P[:, :2], axis=0), axis=1) * fps
            m = (v < 0.55) & (P[:, 2] < 0.075)
            for a, b in _runs(~m):  # короткий провал — шум, а не шаг
                if a > 0 and b < n and b - a < 0.07 * fps:
                    m[a:b] = True
            for a, b in _runs(m):
                if b - a < 0.06 * fps:
                    m[a:b] = False
            on[nm] = m
        m = on["heel"] | on["toe"]
        # Опорная точка: пятка, пока носок поднят, потом носок. Прибиваем её и ведём стопу вокруг неё.
        fix, w = np.zeros((n, 3)), np.zeros(n)
        for a, b in _runs(m):
            pivot_toe = on["toe"][a:b]
            aim = np.zeros((b - a, 3))
            flat = np.flatnonzero(pivot_toe)
            t_at = np.median(toe[a:b][flat], 0) if len(flat) else None
            h_idx = np.flatnonzero(on["heel"][a:b])
            h_at = np.median(heel[a:b][h_idx], 0) if len(h_idx) else None
            for q in range(b - a):
                if pivot_toe[q]:
                    aim[q] = v3(t_at[0], t_at[1], 0) - toe[a + q]
                else:
                    aim[q] = v3(h_at[0], h_at[1], 0) - heel[a + q]
            # Смена опорной точки с пятки на носок — плавно, иначе стопу дёрнет.
            aim = smooth(aim, fps, 9.0) if b - a > 12 else aim
            fix[a:b], w[a:b] = aim, 1
            down[a:b, i] = True
        known = np.flatnonzero(w)
        if len(known):  # в переносе поправка переезжает от прошлой опоры к следующей
            for j in range(3):
                fix[:, j] = np.interp(np.arange(n), known, fix[known, j])
            fix = np.where(w[:, None] > 0, fix, smooth(fix, fps, 5.0))
        foot[:, i, :3] = A + fix
        # Пальцы: пятка ушла вверх, а носок ещё на полу — они гнутся ровно на этот угол.
        bend = np.where(on["toe"], np.clip(-foot[:, i, 4], 0, 55), 0.0)
        foot[:, i, 5] = smooth(bend, fps, 6.0)
        # Подошва не уходит под пол ни пяткой, ни носком.
        heel, toe = _heel_toe(foot[:, i], foot[:, i, :3])
        sink = np.minimum(0, np.minimum(heel[:, 2], toe[:, 2]))
        foot[:, i, 2] -= sink
        # Стопа, которая едет, не шаркает: чем быстрее, тем выше над полом (у сцены нет трения подошвы).
        heel, toe = _heel_toe(foot[:, i], foot[:, i, :3])
        v = smooth(np.linalg.norm(np.gradient(foot[:, i, :2], axis=0), axis=1) * fps, fps, 6.0)
        gap = 0.022 * np.tanh(np.maximum(v - 0.15, 0) / 0.6) - np.minimum(heel[:, 2], toe[:, 2])
        gap = np.where(down[:, i], 0, np.maximum(gap, 0))
        edge = np.array([min([abs(q - k) for k in np.flatnonzero(down[:, i])] or [99]) for q in range(n)]) / fps
        foot[:, i, 2] += gap * np.clip(edge / 0.07, 0, 1)
    root[:, 2] -= _short(root, body[:, 0], foot, fps)
    return Clip(root, body, foot, down, fps)


def _floor(P, foot):
    """Плоскость пола по точкам, где стопа стояла: калибровка студии бывает с уклоном в пару
    градусов, и человек «всходил на горку». Уклон берём, только если прошли достаточно."""
    if len(P) < 6:
        return np.array([np.percentile(foot[:, :, 2], 5) - ANKLE, 0.0, 0.0])
    P = P[P[:, 2] < np.percentile(P[:, 2], 25) + 0.12]
    c = P.mean(0)
    A = np.column_stack([np.ones(len(P)), P[:, :2] - c[:2]])
    w = np.ones(len(P))
    for _ in range(8):  # редкие выбросы (нога на ступеньке, занесённая стопа) плоскость не тянут
        M = A.T @ (A * w[:, None]) + np.diag([0, 0.15, 0.15]) * len(P)
        x = np.linalg.solve(M, A.T @ (w * P[:, 2]))
        r = P[:, 2] - A @ x
        w = 1 / (1 + (r / 0.015) ** 2)
    return np.array([x[0] - x[1] * c[0] - x[2] * c[1], x[1], x[2]])


def _short(root, pelvis, foot, fps, reach=0.9985):
    """Насколько опустить таз, чтобы ноги доставали до своих стоп: огибающая без рывков."""
    L = _REF.thigh("r") + _REF.shin("r")
    need = np.zeros(len(root))
    for i, s in enumerate(SIDES.values()):
        hip = root + pelvis @ v3(s * _REF.rest["hip.r"][0] / L, 0, 0)
        d = foot[:, i, :3] - hip
        flat = np.hypot(d[:, 0], d[:, 1])
        need = np.maximum(need, -d[:, 2] - np.sqrt(np.maximum(reach**2 - flat**2, 0)))
    if need.max() <= 0:
        return need
    t = np.arange(-int(0.2 * fps), int(0.2 * fps) + 1)
    pad = np.pad(need, len(t) // 2, mode="edge")
    dip = np.max([np.roll(pad, k)[len(t) // 2 : len(pad) - len(t) // 2] - 6.0 * (k / fps) ** 2 for k in t], 0)
    return np.maximum(smooth(np.maximum(dip, 0), fps, 6.0), need)


def resample(clip, fps):
    n = int(round(clip.dur * fps)) + (0 if clip.loop else 1)
    got = [clip.sample(i / fps) for i in range(n)]
    foot = np.array([g[2] for g in got])
    foot[..., 3] = np.degrees(np.unwrap(np.radians(foot[..., 3]), axis=0))
    return replace(clip, root=np.array([g[0] for g in got]), R=np.array([g[1] for g in got]), foot=foot,
                   down=np.array([g[3] for g in got]), fps=fps)  # fmt: skip
