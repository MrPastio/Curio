"""Тела: пол, комплекция и ранг красоты от 1 до 10, посчитанные, а не нарисованные на глаз.

    build = physique("f", 10)                     # идеал в обычной комплекции
    build = physique("m", 7, "strong")            # крепкий, приятной внешности
    build = physique("m", 4, ("medium", "full", 0.4))  # между обычным и полным
    body, skin = person("f", 7, "slim", tone=5)   # кости с плотью и материал кожи того же ранга
    measures(build)                               # обхваты, вес, жир — снято с готовой сетки
    appeal(build)                                 # оценка 1…10 по этим меркам, см. ниже

Ранг — насколько тело близко к тому, что люди в опытах называют привлекательным:
  1…3 — заметно хуже среднего, 4 — обычный человек, 7 — красивое тело, 10 — идеал.
Ранг считается внутри комплекции (slim, medium, strong, full): полный человек десятого ранга — лучшая
фигура из полных. Сравнивает всех по одной линейке appeal().

Откуда форма. Формы сняты с эталонов MakeHuman (сетка и морфы — CC0): решатель подгоняет
веретёна мышц anatomy.MUSCLES, пока поверхность не совпадёт с эталоном (около 1 мм), поэтому тело
остаётся живым: гнётся, напрягается, носит одежду. Таблицы — data/bodies.npz, собирает их
tools/fit_bodies.py. Между рангами и комплекциями узлы смешиваются, годится любое дробное число.

Откуда идеал. Цели по обхватам взяты из опытов, где люди оценивали тела или сами лепили идеал:
- женщина: талия/бёдра 0,70–0,73, талия/грудь 0,67–0,69 (Crossley и др., 2012), ИМТ около 20 — среднее
  пиков по прежним работам (Wang и др., 2015);
- мужчина: ИМТ 24,5, талия/грудь 0,74–0,77 (Crossley, 2012), жира 13–14 %, плечи шире талии в 1,57 раза
  и больше (Xia и др., 2025); видимая сила верха тела объясняет около 70 % оценки (Sell и др., 2017);
- ноги длиннее средних на 0,3–0,5 σ (Versluys и др., 2018) — длиннее уже не лучше;
- кожа: чем ровнее цвет, тем выше оценка (Fink, Matts и др., 2006–2008).
Опыты ставили в основном на молодых людях из нескольких стран, это средний вкус, а не закон природы.
Женский идеал в опытах худее здоровой нормы (18,8); здесь он нарочно сдвинут внутрь неё.
"""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from .geom import X, Y, v3
from .rig import Build

DATA = Path(__file__).resolve().parent / "data" / "bodies.npz"
FRAMES = ("slim", "medium", "strong", "full")
FIELDS = ("height", "heads", "legs", "shoulders", "hips", "hand", "foot", "arms", "slope", "muscle", "fat")
LOW = 0.55  # рангу ниже 4 верить труднее: за край таблицы идём вполсилы


@lru_cache(1)
def _store():
    with np.load(DATA) as z:
        return {k: z[k] for k in z.files}


def _steps(sex, frame):
    """Какие ранги этой комплекции подогнаны."""
    return [r for r in (4, 7, 10) if f"{sex}.{frame}.{r}.build" in _store()]


@lru_cache(256)
def _mix(form):
    """(пол, комплекция, ранг) → [(ключ таблицы, вес)]."""
    sex, frame, rank = form
    if sex not in "mf" or not 1 <= rank <= 10:
        raise ValueError(f"нужен пол 'm' или 'f' и ранг 1…10, а не {form}")
    parts = [(frame, 1.0)] if isinstance(frame, str) else [(frame[0], 1 - frame[2]), (frame[1], frame[2])]
    out = {}
    for name, w in parts:
        if name not in FRAMES:
            raise ValueError(f"комплекция {name!r}: есть {', '.join(FRAMES)}")
        steps = _steps(sex, name)
        i = int(np.clip(np.searchsorted(steps, rank) - 1, 0, len(steps) - 2))
        t = (rank - steps[i]) / (steps[i + 1] - steps[i])
        t = t * LOW if t < 0 else t
        for r, q in ((steps[i], 1 - t), (steps[i + 1], t)):
            if abs(q * w) > 1e-9:
                k = f"{sex}.{name}.{r}"
                out[k] = out.get(k, 0.0) + q * w
    return tuple(out.items())


def _blend(form, what):
    S = _store()
    return sum(w * S[f"{k}.{what}"] for k, w in _mix(form))


@lru_cache(256)
def physique(sex, rank=7.0, frame="medium", **over) -> Build:
    """Телосложение: кости и плоть. over — любые поля rig.Build поверх (рост, muscle, fat, girth…)."""
    form = (sex, frame, float(rank))
    q = dict(zip(FIELDS, (float(x) for x in _blend(form, "build"))))
    return Build(**{**q, "sex": sex, "name": "man" if sex == "m" else "woman", "form": form, **over})


@lru_cache(256)
def base(b: Build) -> Build:
    """То же тело без поправок пользователя: от него отсчитываются muscle и fat."""
    m, f = _blend(b.form, "build")[-2:]
    return replace(b, muscle=float(m), fat=float(f), girth=1.0)


@lru_cache(64)
def tubes(b: Build):
    """Форма для anatomy: {мышца: (узлы от своих суставов, толщины, радиус слияния)}, см."""
    S = _store()
    names, counts = S[f"{b.sex}.names"], S[f"{b.sex}.counts"]
    at, r, k = (_blend(b.form, q) * b.height for q in ("at", "r", "k"))
    out, i = {}, 0
    for name, n, q in zip(names, counts, k):
        out[str(name)] = (at[i : i + n], r[i : i + n], float(q))
        i += n
    return out


# ------------------------------------------------------------------ мерки
_TH = np.linspace(0, 2 * np.pi, 96, endpoint=False)


def _tape(body, zones, c, apart=0.0, wide=1e3):
    """Портновская лента: периметр выпуклой оболочки среза, его ширина и глубина. apart — мерить из
    двух точек в стороны от середины (между ног пусто), wide — дальше этого вбок уже рука."""
    from scipy.spatial import ConvexHull

    d = np.outer(np.cos(_TH), X) + np.outer(np.sin(_TH), Y)
    P = []
    for s in (-apart, apart) if apart else (0.0,):
        r = body.radius(zones, np.asarray(c) + X * s, d, 60.0)
        P.append((np.stack([s + r * np.cos(_TH), r * np.sin(_TH)], 1))[r > 0])
    P = np.concatenate(P)
    P = P[np.abs(P[:, 0]) < wide]
    if len(P) < 8:
        return 0.0, 0.0, 0.0
    q = P[ConvexHull(P).vertices]
    return float(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1).sum()), float(np.ptp(P[:, 0])), float(np.ptp(P[:, 1]))


def _volume(body, step=1.5):
    """Объём плоти, л: доля каждой ячейки внутри тела. Голова и кисти — по размеру (их лепят другие модули)."""
    from .anatomy import ZONES

    b = body.sk.build
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for z in ZONES:
        v = body.skin(z)[0]
        lo, hi = np.minimum(lo, v.min(0) - 1), np.maximum(hi, v.max(0) + 1)
    hi[2] = min(hi[2], b.height - b.head_h)
    G = np.stack(np.meshgrid(*(np.arange(a, c, step) for a, c in zip(lo, hi)), indexing="ij"), -1).reshape(-1, 3)
    f = np.full(len(G), 1e3)
    for i in range(len(ZONES)):
        f = np.minimum(f, body.flesh.field(i, G, False))
    inside = np.clip(0.5 - f / step, 0, 1).sum() * step**3 / 1000
    return float(inside + 4.1 * (b.head_h / 23.5) ** 3 + 2 * 0.36 * (b.hand * b.height / 19.0) ** 3)


@lru_cache(64)
def measures(b: Build):
    """Мерки стоя, снятые с поверхности тела: обхваты, см; вес, кг; доля жира, %; отношения."""
    from .anatomy import _neutral, of

    A = of(b)
    sk = A.rig.solve(_neutral())
    body, p, H = A.pose(sk), sk.p, b.height
    legs, t = ("leg.r", "leg.l"), ("trunk",)
    span = p["shoulder.r"][2] - p["hip.r"][2]
    at = lambda q: v3(0, -0.01 * H, p["hip.r"][2] + q * span)  # noqa: E731 — доля пути от таза к плечам
    hip = max((_tape(body, (*t, *legs), at(q), p["hip.r"][0]) for q in np.linspace(-0.16, 0.12, 9)), key=lambda q: q[0])
    waist = min((_tape(body, t, at(q)) for q in np.linspace(0.26, 0.60, 12)), key=lambda q: q[0])
    bust = max((_tape(body, t, at(q), 0.0, 0.93 * p["shoulder.r"][0]) for q in np.linspace(0.58, 0.76, 8)), key=lambda q: q[0])
    neck = min(_tape(body, t, p["neck"] + v3(0, 0, q * b.head_h))[0] for q in np.linspace(0.05, 0.3, 5))

    def limb(a, c, lo, hi, zone, pick):
        q = [_tape(body, (zone,), p[a] + (p[c] - p[a]) * x)[0] for x in np.linspace(lo, hi, 6)]
        return pick(q)

    # Ширина плеч — по дельтам с опущенными руками.
    z = np.linspace(p["shoulder.r"][2] - 0.05 * H, p["shoulder.r"][2] + 0.01 * H, 8)
    o = np.stack([np.full(8, p["shoulder.r"][0]), np.full(8, p["shoulder.r"][1]), z], 1)
    from .anatomy import ZONES

    r = body.flesh.exits(ZONES.index("arm.r"), o, np.tile(X, (8, 1)), 30.0, True)
    wide = 2 * (p["shoulder.r"][0] + float(np.nanmax(r)))
    kg = _volume(body) * 1.03
    out = dict(height=H, kg=kg, bmi=kg / (H / 100) ** 2, neck=neck, bust=bust[0], waist=waist[0], hips=hip[0], shoulders=wide,
               upper=limb("shoulder.r", "elbow.r", 0.35, 0.75, "arm.r", max), fore=limb("elbow.r", "wrist.r", 0.05, 0.4, "arm.r", max),
               thigh=limb("hip.r", "knee.r", 0.22, 0.45, "leg.r", max), calf=limb("knee.r", "ankle.r", 0.15, 0.45, "leg.r", max),
               ankle=limb("knee.r", "ankle.r", 0.8, 0.95, "leg.r", min))  # fmt: skip
    # Формула ВМС США (Hodgdon, Beckett, 1984): жир по шее, талии и бёдрам. Погрешность 3–4 %.
    if b.sex == "m":
        fat = 495 / (1.0324 - 0.19077 * np.log10(out["waist"] * 1.02 - neck) + 0.15456 * np.log10(H)) - 450
    else:
        fat = 495 / (1.29579 - 0.35004 * np.log10(out["waist"] + out["hips"] - neck) + 0.22100 * np.log10(H)) - 450
    out.update(fat=float(fat), arm=out["upper"] / H, whr=waist[0] / hip[0], wcr=waist[0] / bust[0], swr=wide / waist[1], legs=b.legs)
    return out


# Что в опытах нравится и насколько терпимо отклонение (вниз, вверх): величина → (лучшее, −σ, +σ, вес).
TASTE = {
    "m": {"fat": (13.0, 5.0, 7.0, 1.3), "swr": (1.60, 0.14, 0.60, 1.0), "wcr": (0.75, 0.08, 0.09, 1.0), "arm": (0.203, 0.014, 0.030, 1.0), "bmi": (24.6, 2.6, 3.8, 0.7),
          "whr": (0.86, 0.07, 0.07, 0.3), "legs": (0.538, 0.014, 0.022, 0.3)},
    "f": {"fat": (21.0, 4.5, 7.5, 1.2), "whr": (0.70, 0.06, 0.065, 1.0), "wcr": (0.70, 0.07, 0.080, 0.9), "bmi": (20.2, 1.8, 3.4, 0.9), "legs": (0.521, 0.014, 0.022, 0.3)},
}  # fmt: skip


def appeal(b: Build):
    """Оценка тела от 1 до 10 по меркам готовой сетки: чем ближе к TASTE, тем выше.
    Оптимумы взяты из работ в начале файла, а ширина «терпимости» и веса — наша сводка, не готовая формула."""
    m = measures(b)
    cost = 0.0
    for k, (best, lo, hi, w) in TASTE[b.sex].items():
        d = m[k] - best
        cost += w * (d / (lo if d < 0 else hi)) ** 2
    return float(1 + 9 * np.exp(-cost / 6.0))


def _even(rank):
    return float(np.clip((rank - 1) / 9, 0, 1))


def skin(b: Build, tone=4.0, seed=3, **over):
    """Кожа под стать рангу: чем он выше, тем ровнее тон и меньше следов. → look.Mat"""
    from .skinlight import Derm, monk, palette

    rank = b.form[2] if b.form else 5.0
    e, f = _even(rank), b.sex == "f"
    q = dict(melanin=monk(float(tone)), blood=0.0098, seed=seed, even=0.25 + 0.72 * e, moles=int(round(16 - 11 * e)), blemish=float(np.clip(0.75 - 0.95 * e, 0, 1)),
             hair=0.0 if f else float(np.clip(0.75 - 0.6 * e, 0, 1)), veins=0.5 if f else 0.55, oil=0.35 + 0.35 * e, tan=0.18 + 0.1 * e,
             cellulite=float(np.clip((0.9 - 1.1 * e) * (0.35 + 1.1 * b.fat), 0, 1)) if f else 0.0,
             striae=float(np.clip((b.fat - 0.35) * 1.5 * (1 - 0.8 * e), 0, 1)))  # fmt: skip
    # Мягкий терминатор: на большой гладкой форме жёсткая граница тени читается пятном.
    return replace(palette(tone, derm=Derm(**{**q, **over})), soft=0.20)


def person(sex, rank=7.0, frame="medium", tone=4.0, seed=3, **over):
    """Тело и кожа одного ранга: (Build, Mat) — можно сразу отдавать в body.Figure."""
    b = physique(sex, rank, frame, **over)
    return b, skin(b, tone, seed)
