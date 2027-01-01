"""Погода сцены и что она делает с телом: температура кожи, кровь, пот, мурашки, дрожь, пар изо рта.

    c = Climate(air=-10, wind=4)                    # мороз; человек на нём уже 20 минут
    c = Climate([(0, Air(23)), (4, Air(-10, 4))])   # на 4-й секунде вышел из дома
    m = Motion(rig, scene.pose, 0, 12, climate=c)   # озноб, поза, дыхание
    fig.surfaces(fig.solve(m.pose(t)))              # кожа бледнеет, нос краснеет, гусиная кожа

Внутри — теплообмен тела: ядро и 11 участков (ткань + кожа), между ними кровь. Сигналы регуляции —
расширение и сужение сосудов, пот, дрожь — по модели Stolwijk в редакции JOS-3 (Takahashi и др.,
2021, Energy & Buildings 231:110575; код MIT); теплоотдача кожи — Ichihara, 1997. Проводимости
подогнаны по JOS-3 так, чтобы температура кожи совпадала (tests/test_climate.py).

Физиология идёт минутами, сцена — секундами. since — сколько минут человек уже в этой погоде,
pace — во сколько раз быстрее жизни идёт её смена внутри сцены (60: секунда сцены — минута тела).
"""

from dataclasses import dataclass, field

import numpy as np

SEG = ("head", "neck", "chest", "back", "pelvis", "arm", "fore", "hand", "thigh", "shin", "foot")
N2 = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2.0])  # парные — дважды
AREA = np.array([0.110, 0.029, 0.175, 0.161, 0.221, 0.096, 0.063, 0.050, 0.209, 0.112, 0.056])  # м²
FEEL = np.array([0.0549, 0.0146, 0.1492, 0.1321, 0.2122, 0.0227, 0.0117, 0.0923, 0.0501, 0.0251, 0.0167])
FLOW = np.array([1.754, 0.325, 1.967, 1.475, 2.272, 0.91, 0.508, 1.114, 1.456, 0.651, 0.934])  # л/ч в покое
WIDE = np.array([0.0692, 0.0992, 0.0580, 0.0679, 0.0707, 0.0400, 0.0373, 0.0632, 0.0736, 0.0411, 0.0623])
TIGHT = np.array([0.0213, 0.0213, 0.0638, 0.0638, 0.0638, 0.0213, 0.0213, 0.1489, 0.0213, 0.0213, 0.1489])
SWEAT = np.array([0.064, 0.017, 0.146, 0.129, 0.206, 0.051, 0.026, 0.0155, 0.073, 0.036, 0.0175])
SHAKE = np.array([0.0339, 0.0436, 0.27394, 0.24102, 0.38754, 0.00243, 0.00137, 0.0002, 0.0039, 0.00175, 0.00035])
SET = np.array([34.93, 35.02, 34.66, 34.58, 35.82, 34.29, 33.9, 34.28, 34.21, 34.01, 34.11])  # кожа в покое, °C
CORE = 37.0
STILL = np.array([4.48, 4.48, 2.97, 2.91, 2.85, 3.61, 3.55, 3.67, 2.80, 2.04, 2.04])  # Вт/(м²·К), штиль
BLOW = np.array([[15.0, 15.0, 11.0, 17.0, 13.0, 17.0, 17.0, 20.0, 14.0, 15.8, 15.1],
                 [0.62, 0.62, 0.67, 0.49, 0.60, 0.59, 0.61, 0.60, 0.61, 0.74, 0.62]])  # fmt: skip
WORK = np.array([0, 0, 0.09, 0.08, 0.12, 0.05, 0.02, 0.005, 0.19, 0.095, 0.005])  # доля теплоты движения
# Подогнано по JOS-3 (средняя ошибка ~1 °C от −10 до +38 °C): ткань→кожа (Вт/К), теплоёмкость ткани и кожи (Вт·ч/К), подогрев артерий (0 —
# кровь приходит тёплой, 1 — остыла по дороге).
COND = np.array([5.44, 2.00, 4.98, 4.80, 26.4, 2.87, 2.16, 2.29, 5.29, 2.85, 4.92])
MASS = np.array([0.70, 0.54, 1.25, 1.72, 2.34, 6.31, 0.78, 0.63, 8.33, 3.45, 0.29])
SKIN = np.array([0.289, 0.066, 0.420, 0.394, 0.552, 0.210, 0.131, 0.131, 0.473, 0.249, 0.158])
COOL = np.array([0, 0, 0.515, 0.551, 0, 0.90, 0, 0, 0.894, 0.889, 0])
SHUT = np.array([0, 0, 1, 1, 1, 1, 1, 0.35, 1, 1, 0.35])  # где бывает гусиная кожа


@dataclass(frozen=True)
class Air:
    """Погода: воздух °C, ветер м/с, влажность %, солнце 0…1 (1 — полуденное), дождь/мокрая кожа 0…1."""

    t: float = 23.0
    wind: float = 0.1
    humid: float = 50.0
    sun: float = 0.0
    wet: float = 0.0


ROOM = Air()


def antoine(t):
    """Насыщенный пар, кПа."""
    return np.exp(16.6536 - 4030.183 / (np.asarray(t, float) + 235))


@dataclass
class _State:
    core: float
    tissue: np.ndarray
    skin: np.ndarray
    flow: np.ndarray = None
    wet: np.ndarray = None
    shake: float = 0.0
    chill: float = 0.0  # сигнал холода от кожи

    def copy(self):
        return _State(self.core, self.tissue.copy(), self.skin.copy(), self.flow, self.wet, self.shake, self.chill)


def _step(s, air, clo, met, dt, p=None):
    """Шаг dt секунд. met — теплота движения, Вт сверх покоя."""
    cond, mass, skin, cool = p or (COND, MASS, SKIN, COOL)
    err, ec = s.skin - SET, s.core - CORE
    ec = ec + met / 900  # работающее тело потеет, не дожидаясь перегрева
    warm, cold = float((np.maximum(err, 0) * FEEL * N2).sum()), float((np.maximum(-err, 0) * FEEL * N2).sum())
    wide = max(100.5 * ec + 6.4 * (warm - cold), 0)
    tight = max(-10.8 * ec - 10.8 * (warm - cold), 0)
    flow = FLOW * (1 + WIDE * wide) / (1 + TIGHT * tight) * 2 ** np.clip(err / 6, -4, 2)
    sweat = SWEAT * max(371.2 * ec + 33.64 * (warm - cold), 0) * 2 ** np.clip(err / 10, -3, 1)
    shake = max(24.36 * cold * -ec, 0)
    hc = np.where(air.wind < 0.2, STILL, BLOW[0] * max(air.wind, 0.05) ** BLOW[1])
    h, fcl = hc + 4.7, 1 + 0.15 * clo
    dry = 1 / (0.155 * clo + 1 / (h * fcl))
    vapour = 1 / (0.155 * clo / 0.45 / 16.5 + 1 / (16.5 * hc * fcl))
    top = np.maximum(vapour * (antoine(s.skin) - antoine(air.t) * air.humid / 100) * AREA, 1e-3)
    e = np.minimum(np.maximum(0.06 + 0.94 * sweat / top, air.wet), 1.0)
    art = s.core - cool * np.maximum(s.core - s.skin, 0) * (0.5 + 0.5 * tight / (tight + 6))
    base = 0.9 * np.array([14, 0.4, 2.2, 2.0, 5.0, 0.6, 0.3, 0.12, 1.0, 0.4, 0.12])  # обмен покоя, Вт
    gain = base + met * WORK / (WORK * N2).sum() + shake * SHAKE
    # Солнце греет открытую кожу сильнее закрытой; летнее полуденное — до 800 Вт/м².
    solar = 800 * air.sun * AREA * 0.28 / (1 + 2.0 * clo)
    up = cond * (s.tissue - s.skin)
    blood = 1.067 * flow * (art - s.skin)
    perf = 1.067 * np.array([6, 0.6, 7, 6, 14, 1.0, 0.5, 0.15, 1.8, 0.7, 0.15]) * (1 + met / 160) * (art - s.tissue)
    tissue = s.tissue + dt / 3600 * (gain - up + perf) / mass
    sk = s.skin + dt / 3600 * (up + blood - dry * AREA * (s.skin - air.t) - e * top + solar) / skin
    trunk = 80.0 * 0.22  # Вт·ч/К: внутренности и кровь
    breath = 0.0014 * (75 + met + shake) * (34 - air.t) + 0.0173 * (75 + met) * (5.87 - float(antoine(air.t)) * air.humid / 100)
    core = s.core + dt / 3600 * (38 - float((blood * N2).sum()) - float((perf * N2).sum()) - breath) / trunk
    return _State(float(np.clip(core, 34.5, 39.6)), tissue, np.clip(sk, -2, 41), flow, e, shake, cold)


# ------------------------------------------------------------------ что видно на коже
# Маленькое остывает быстрее: часть → (участок-хозяин, доля разницы с воздухом, краснеет ли на морозе).
SMALL = {"nose": ("head", 0.34, 1.0), "ears": ("head", 0.40, 1.0), "cheeks": ("head", 0.27, 0.9), "lips": ("head", 0.10, 0.0),
         "fingers": ("hand", 0.22, 0.75), "toes": ("foot", 0.22, 0.6), "knees": ("shin", 0.06, 0.55), "elbows": ("fore", 0.06, 0.4)}  # fmt: skip
PARTS = SEG + tuple(SMALL)
# Сколько пота выступает там, где участок мокрый целиком: лоб, грудь и спина — первыми.
DRIP = {"head": 1.0, "neck": 0.9, "chest": 1.0, "back": 1.0, "pelvis": 0.5, "arm": 0.6, "fore": 0.45, "hand": 0.3, "thigh": 0.35, "shin": 0.3,
        "foot": 0.2, "nose": 0.9, "cheeks": 0.5, "lips": 0.6, "ears": 0.2, "fingers": 0.15, "toes": 0.1, "knees": 0.3, "elbows": 0.3}  # fmt: skip


def _s(x):
    x = float(np.clip(x, 0, 1))
    return x * x * (3 - 2 * x)


@dataclass
class Skin:
    """Кожа в этот момент по частям тела (PARTS): temp °C; blood — крови в коже против обычного
    (1 — как в комнате); oxygen — насыщение, 0…1 (мало — синева); sweat, bumps — 0…1.
    Для всего тела: shiver — дрожь, huddle — съёжился, droop — разморило, vapour — пар изо рта,
    stiff — во сколько раз ткани жёстче обычного."""

    temp: dict = field(default_factory=dict)
    blood: dict = field(default_factory=dict)
    oxygen: dict = field(default_factory=dict)
    sweat: dict = field(default_factory=dict)
    bumps: dict = field(default_factory=dict)
    shiver: float = 0.0
    huddle: float = 0.0
    droop: float = 0.0
    vapour: float = 0.0
    stiff: float = 1.0
    core: float = CORE
    air: Air = ROOM


def read(s, air, frozen=20.0, met=40.0):
    """Состояние тела → то, что видно. frozen — сколько минут открытое тело уже на холоде."""
    out = Skin(core=s.core, air=air)
    rise = max(s.core - 37.1, 0)
    busy = 1 - _s((met - 90) / 260)  # разогретый работой не дрожит, даже если кожу обдувает
    for i, k in enumerate(SEG):
        T = float(s.skin[i])
        out.temp[k] = T
        q = float(s.flow[i] / FLOW[i])
        out.blood[k] = float(np.clip(q**0.42, 0.52, 2.0))
        out.sweat[k] = float(np.clip((s.wet[i] - 0.10) / 0.75, 0, 1)) * DRIP[k]
        out.bumps[k] = float(busy * SHUT[i] * np.tanh(s.chill / 5) * _s((SET[i] - T - 1.0) / 5))
        out.oxygen[k] = float(np.clip(0.78 - 0.36 * _s((28 - T) / 14) + 0.05 * _s(q - 1), 0.4, 0.95))
    blow = 1 + 0.35 * np.tanh(air.wind / 5)
    for k, (host, share, red) in SMALL.items():
        Th = out.temp[host]
        T = Th - (Th - air.t) * min(share * blow, 0.7) if air.t < Th else Th
        # Мороз щиплет: сосуды носа, щёк и пальцев сначала сжимаются, а через несколько минут
        # открываются — и кожа краснеет (холодовая вазодилатация), хотя рядом она бледная.
        burn = red * _s((17 - T) / 9) * (1 - np.exp(-frozen / 5)) * _s((T + 6) / 6)
        pale = 1 - 0.45 * _s((28 - T) / 14)
        b = out.blood[host] * pale
        flush = 1 + 0.8 * rise if k in ("cheeks", "ears", "nose") else 1.0
        out.temp[k], out.blood[k] = T, float(np.clip((b * (1 - burn) + 2.5 * burn) * flush, 0.3, 3.0))
        out.oxygen[k] = float(np.clip((0.78 - 0.42 * _s((27 - T) / 18)) * (1 - burn) + 0.88 * burn, 0.35, 0.95))
        out.sweat[k], out.bumps[k] = out.sweat[host] * DRIP[k] / max(DRIP[host], 1e-3), 0.0
    out.shiver = float(busy * np.tanh((s.shake + 16 * max(s.chill - 3.0, 0)) / 90))
    out.huddle = float(busy * np.tanh(max(s.chill - 0.4, 0) / 6))
    heat = float((np.maximum(s.skin - SET, 0) * FEEL * N2).sum())
    out.droop = float(np.tanh(max(heat - 0.6, 0) / 1.6))
    # Выдох 34 °C и 100 % влажности: туман там, где смесь с воздухом насыщается, — сильнее при морозе.
    mix = max(antoine((34 + 3 * air.t) / 4) * -1 + (antoine(34) + 3 * antoine(air.t) * air.humid / 100) / 4, 0)
    out.vapour = float(np.clip(mix / 0.75, 0, 1)) * _s((14 - air.t) / 10)
    mean = float((s.skin * AREA * N2).sum() / (AREA * N2).sum())
    out.stiff = float(np.clip(1 + 0.035 * (33 - mean), 0.88, 1.9))
    return out


def fog(leaf, cam, puffs, col="f6f9fd"):
    """Пар изо рта: puffs — Motion.vapour(t). Рисуется после фигуры."""
    for at, r, a in puffs:
        if cam.cam(np.asarray(at)[None])[0, 2] < 5 or a < 0.004:
            continue
        u, w = cam.xy(np.asarray(at)[None])[0]
        k = float(cam.scale_at(at))
        leaf.glow(float(u), float(w), r * k, r * k * 0.85, col, a)


CLO = {"puffer": 2.2, "sheepskin": 2.6, "coat": 2.0, "leather": 1.6, "wool": 1.1, "knit": 0.9, "fleece": 1.4, "denim": 0.6, "jersey": 0.35, "linen": 0.3, "cloth": 0.5,
       "felt": 1.6, "scarf": 1.2, "sole": 0.8}  # fmt: skip
_COVER = {"torso": ("chest", "back", "pelvis"), "neck": ("neck",), "head": ("head",), "arm.upper": ("arm",), "arm.fore": ("fore",),
          "leg.thigh": ("thigh", "pelvis"), "leg.shin": ("shin",), "foot": ("foot",), "hand": ("hand",)}  # fmt: skip


def clothing(fig):
    """Утепление участков по тому, что на фигуре надето, clo."""
    out = np.full(len(SEG), 0.03)
    # Облегающее (fitted.Fitted) кожу не прячет, а натянуто на неё — у него вид, а не covers.
    tight = {"shorts": ("pelvis",), "leggings": ("pelvis", "thigh", "shin"), "tank": ("chest", "back"), "tee": ("chest", "back", "arm")}
    for g in fig.garments:
        w = CLO.get(getattr(getattr(g, "mat", None), "name", ""), 0.5)
        for q in tight.get(getattr(g, "kind", None), ()) if not g.covers else ():
            out[SEG.index(q)] += w
        for part in set(g.covers):
            bits = part.split(".")
            key = part if part in _COVER else ".".join([bits[0]] + bits[2:]) if len(bits) > 1 else part
            for q in _COVER.get(key, ()):
                out[SEG.index(q)] += w * (0.5 if len(bits) > 1 else 1.0)
    return out


class Climate:
    """Погода во времени сцены и тело в ней.

    air — градусы, Air или список [(секунда, Air)…] (между ними погода меняется за blend секунд).
    clothes — clo: число, словарь участок → clo или Figure (взять по одежде). activity — теплота
    движения, Вт сверх покоя (идёт ~150, бежит ~500); число или функция времени.
    before — где человек был раньше, since — сколько минут уже здесь к началу сцены."""

    HZ = 4.0

    def __init__(self, air=23.0, wind=None, humid=None, sun=None, clothes=0.4, activity=40.0, before=ROOM, since=20.0, pace=60.0, blend=0.8, wet=None):
        base = {k: v for k, v in (("wind", wind), ("humid", humid), ("sun", sun), ("wet", wet)) if v is not None}
        if isinstance(air, (list, tuple)):
            self.keys = [(float(t), a if isinstance(a, Air) else Air(float(a), **base)) for t, a in air]
        else:
            self.keys = [(-1e9, air if isinstance(air, Air) else Air(float(air), **base))]
        self.clo = clothing(clothes) if hasattr(clothes, "garments") else self._clo(clothes)
        self.activity = activity if callable(activity) else (lambda t: activity)
        self.pace, self.blend, self.since = pace, blend, since
        s = _State(CORE, np.full(len(SEG), 35.8), SET.copy())
        for _ in range(240):
            s = _step(s, before, self.clo, 40, 15)
        first, cold = self.air(0.0), 0.0
        for _ in range(int(since * 4)):
            s = _step(s, first, self.clo, float(self.activity(0.0)), 15)
            cold += 0.25 * (first.t < 12)
        s = _step(s, first, self.clo, float(self.activity(0.0)), 1)
        self._line = [(s, cold)]

    @staticmethod
    def _clo(c):
        if isinstance(c, dict):
            return np.array([float(c.get(k, 0.05)) for k in SEG])
        # Голова, шея и кисти обычно открыты.
        open_ = np.array([0.1, 0.2, 1, 1, 1.1, 1, 1, 0.1, 1, 1, 1.2])
        return float(c) * open_

    def air(self, t):
        a = self.keys[0][1]
        for t0, b in self.keys[1:]:
            if t < t0:
                break
            w = _s((t - t0) / max(self.blend, 1e-6))
            a = Air(*(x * (1 - w) + y * w for x, y in zip(_row(a), _row(b))))
        return a

    def _until(self, k):
        while len(self._line) <= k:
            s, cold = self._line[-1]
            t = len(self._line) / self.HZ
            a, dt = self.air(t), self.pace / self.HZ
            n = max(int(np.ceil(dt / 15)), 1)
            for _ in range(n):
                s = _step(s, a, self.clo, float(self.activity(t)), dt / n)
            self._line.append((s, cold + dt / 60 if a.t < 12 else cold * 0.9))

    def at(self, t) -> Skin:
        """Кожа и поведение тела в момент t сцены."""
        x = max(float(t), 0.0) * self.HZ
        i, w = int(x), x - int(x)
        self._until(i + 1)
        (a, ca), (b, cb) = self._line[i], self._line[i + 1]
        mix = lambda p, q: p * (1 - w) + q * w  # noqa: E731
        s = _State(mix(a.core, b.core), mix(a.tissue, b.tissue), mix(a.skin, b.skin), mix(a.flow, b.flow), mix(a.wet, b.wet), mix(a.shake, b.shake), mix(a.chill, b.chill))
        return read(s, self.air(t), mix(ca, cb), float(self.activity(t)))


def _row(a):
    return a.t, a.wind, a.humid, a.sun, a.wet


__all__ = ["PARTS", "ROOM", "SEG", "Air", "Climate", "Skin", "clothing", "fog"]
