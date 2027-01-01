"""Сборка библиотеки движений из записей живых людей (CMU Graphics Lab Motion Capture Database).

    git clone --filter=blob:none --no-checkout https://github.com/una-dinosauria/cmu-mocap
    python -m curio.tools.cmu_moves /путь/к/cmu-mocap

Пишет figure/data/gait.npz (усреднённые шаги по скоростям и характеры) и figure/data/moves.npz
(клипы). Условия CMU: данные можно свободно использовать, в том числе в коммерческих продуктах;
сбор базы оплачен грантом NSF EIA-0196217. BVH-версия — Брюс Хане (cgspeed.com), без ограничений.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

from ..figure import mocap as MC
from ..figure.geom import rz

HERE = Path(__file__).resolve().parent.parent / "figure" / "data"
N = 48  # кадров на один оборот шага


def names(*groups):
    out = []
    for g in groups:
        subj, takes = g.split(":")
        for part in takes.split(","):
            a, _, b = part.partition("-")
            out += [f"{subj}_{i:02d}" for i in range(int(a), int(b or a) + 1)]
    return out


WALKS = names("02:1-2", "05:1", "06:1", "07:1-12", "08:1-4", "08:6", "08:8-11", "10:4", "12:1-3", "16:15-16", "16:21-22",
              "16:31-32", "16:47", "16:58", "32:1-2", "35:1-16", "35:28-34", "37:1", "38:1-2", "39:1-10", "39:12-14",
              "43:1", "45:1", "46:1", "49:1", "55:4", "69:1-5")  # fmt: skip
RUNS = names("02:3", "09:1-11", "16:35-36", "16:45-46", "16:55-56", "35:17-26")


class Source:
    def __init__(self, root):
        self.root = Path(root)

    def path(self, name):
        p = self.root / "data" / name.split("_")[0].zfill(3) / f"{name}.bvh"
        if not p.exists():
            subprocess.run(["git", "-C", str(self.root), "checkout", "-q", "HEAD", "--", str(p.relative_to(self.root))], check=True, timeout=120)
        return p

    def clip(self, name, **k):
        return MC.load_bvh(self.path(name), **k)


# ------------------------------------------------------------------ шаг
def strikes(clip, i):
    """Моменты касания стопы i (кадры): начало каждой опоры."""
    return [a for a, b in MC._runs(clip.down[:, i]) if a > 2 and b - a > 0.08 * clip.fps]


def cycles(clip):
    """Обороты шага от касания правой до следующего касания правой, в осях движения.

    Каждый — словарь: v (длин ноги в секунду), T, R (N, 13, 3, 3), off (N, 3) — таз относительно
    равномерного хода, foot (N, 6) — правая стопа по фазе, lift — доля опоры, step — длина шага."""
    out = []
    r, left = strikes(clip, 0), strikes(clip, 1)
    for a, b in zip(r, r[1:]):
        T = (b - a) / clip.fps
        mid = [q for q in left if a < q < b]
        if not 0.45 < T < 2.2 or len(mid) != 1 or not 0.42 < (mid[0] - a) / (b - a) < 0.58:
            continue
        go = clip.foot[b, 0, :2] - clip.foot[a, 0, :2]
        L = float(np.linalg.norm(go))
        h = float(np.degrees(np.arctan2(-go[0], go[1])))
        body = np.linalg.norm(clip.root[b, :2] - clip.root[a, :2])
        if L < 0.35 or abs(body - L) > 0.12 * L:
            continue
        turn = [(clip.facing(q) - h + 180) % 360 - 180 for q in range(a, b, 4)]
        if np.ptp(turn) > 32 or abs(np.mean(turn)) > 14:
            continue
        M = rz(-h)
        # Начало отсчёта — лодыжка, когда стопа уже легла: у касания пяткой она на пару сантиметров сзади.
        o = np.array([*np.median(clip.foot[a + int(0.15 * (b - a)) : a + int(0.4 * (b - a)), 0, :2], axis=0), 0])
        ph = np.arange(N) / N
        got = [clip.sample((a + p * (b - a)) / clip.fps) for p in ph]
        root = np.array([g[0] for g in got]) - o
        root = root @ M.T
        root[:, 1] -= ph * L
        R = np.array([g[1] for g in got])
        R[:, 0] = M @ R[:, 0]
        foot = np.array([g[2][0][:6] for g in got])
        foot[:, :3] = (foot[:, :3] - o) @ M.T
        foot[:, 3] = (foot[:, 3] - h + 180) % 360 - 180
        # Середина между колеями правой и левой — ось пути.
        c = float((M @ (clip.foot[mid[0], 1, :3] - o))[0]) / 2
        root[:, 0] -= c
        foot[:, 0] -= c
        on = [q for q in range(a, b) if clip.down[q, 0]]
        lift = (MC._runs(clip.down[a:b, 0])[0][1]) / (b - a)
        out.append({"v": L / T, "T": T, "L": L, "R": R, "off": root, "foot": foot, "lift": lift, "n": len(on)})
    return out


def symmetric(cy, mcy):
    """Правая стопа берётся и из записи, и из её зеркала; тело — среднее записи и зеркала."""
    return cy + mcy


def average(cs, w):
    w = np.asarray(w, float) / np.sum(w)
    mix = lambda k: sum(a * c[k] for a, c in zip(w, cs))  # noqa: E731
    out = {k: mix(k) for k in ("v", "T", "L", "off", "foot", "lift")}
    out["R"] = MC.orthonormal(mix("R"))
    # Оборот замкнут: остаток между концом и началом разгоняется по фазе.
    return out


def closed(x, top=8):
    """Гладкая периодическая кривая: первые top гармоник (дальше в шаге человека — только шум)."""
    f = np.fft.rfft(x, axis=0)
    f[top + 1 :] = 0
    return np.fft.irfft(f, len(x), axis=0)


def finish(c):
    c["off"] = closed(c["off"])
    c["off"][:, 1] -= 0
    R = closed(c["R"].reshape(N, -1)).reshape(c["R"].shape)
    c["R"] = MC.orthonormal(R)
    return c


def collect(src, takes):
    cs = []
    for nm in takes:
        try:
            clip = src.clip(nm, fps=60.0, cut=8.0)
        except Exception as e:  # noqa: BLE001 — одна битая запись не повод бросать сборку
            print("пропуск", nm, e)
            continue
        got = cycles(clip) + cycles(clip.mirror())
        for g in got:
            g["who"] = nm.split("_")[0]
        cs += got
    return cs


# Норма походки: сгиб колена по обороту шага, 16 точек, градусы — Schwartz, Rozumalski, Trost 2008,
# «The effect of walking speed on the gait of typically developing children», J Biomech 41(8).
KNEE = {
    "slow": (5, 10, 13, 11, 10, 8, 8, 8, 11, 20, 36, 52, 54, 43, 24, 7),
    "walk": (6, 14, 19, 17, 13, 9, 7, 7, 12, 23, 42, 57, 58, 47, 27, 8),
    "brisk": (7, 18, 24, 20, 14, 8, 5, 5, 11, 24, 44, 59, 59, 47, 28, 9),
}

SPEEDS = {"slow": (0.95, 0.07), "walk": (1.2, 0.08), "brisk": (1.56, 0.09)}  # м/с: центр и ширина окна
JOGS = {"jog": (2.75, 0.18), "run": (3.45, 0.2)}
STYLES = {
    "sad": ["91_13", "91_14"], "old": ["142_07"], "heavy": ["17_08", "17_09"], "jaunty": ["17_06", "17_07"],
    "proud": ["91_33", "82_09"], "shy": ["91_20"], "cool": ["91_23"], "happy": ["82_12"], "lady": ["137_24"],
    "teen": ["137_20"], "aching": ["91_21"], "hurried": ["91_17"], "slack": ["91_27"],
}  # fmt: skip
LEG = 0.829  # м, нога эталонного скелета


def straighten(c, norm):
    """Вернуть колено к норме. Ноги скелетов CMU длиннее настоящих, поэтому люди в записях идут на
    полусогнутых, а пятка касается пола согнутой ногой. Поправляем только ход таза (вверх и
    вперёд-назад, долей ноги) — так, чтобы обе ноги, пока они у пола, гнулись как в норме."""
    from ..figure.rig import MAN, Rig

    rig = Rig(MAN)
    h = N // 2
    ph = np.arange(N) / N
    want = np.interp(ph * 16, np.arange(17), [*norm, norm[0]])
    left = np.roll(c["foot"], -h, axis=0) * (-1, 1, 1, -1, 1, 1)  # левая — зеркало правой через полоборота
    d = np.zeros((h, 2))

    def knees(i, dz, dy):
        fr, fl = c["foot"][i].copy(), left[i].copy()
        fr[1] -= ph[i] * c["L"]
        fl[1] += c["L"] / 2 - ((ph[i] + 0.5) % 1.0) * c["L"] - (0.0 if ph[i] < 0.5 else 0.0)
        fl[1] -= c["L"] / 2
        sk = rig.solve(MC.to_pose(rig, c["off"][i] + [0, dy, dz], c["R"][i], np.array([fr, fl])))
        return np.array([sk.angles("knee.r")["bend"], sk.angles("knee.l")["bend"]])

    near = lambda p: 1.0 if p < 0.58 or p > 0.93 else 0.05  # noqa: E731 — маховая нога таз не ведёт
    for i in range(h):
        w = np.array([near(ph[i]), near(ph[i] + 0.5)])
        goal = np.array([want[i], want[i + h]])
        x = np.zeros(2)
        for _ in range(12):
            k0 = knees(i, *x)
            J = np.stack([(knees(i, x[0] + 1e-3, x[1]) - k0) / 1e-3, (knees(i, x[0], x[1] + 1e-3) - k0) / 1e-3], 1)
            A = J.T @ (J * w[:, None]) + np.diag([2e4, 2e5])
            x = np.clip(x + 0.6 * np.linalg.solve(A, J.T @ (w * (goal - k0)) - np.array([2e4, 2e5]) * x), -0.05, 0.05)
        d[i] = x
    return closed(np.vstack([d, d]), 5)[:, ::-1]  # (вперёд, вверх); таз тяжёлый, рывков не бывает


def store(c):
    """Кривые одного шага в компактном виде. Стопа: тангаж, сгиб пальцев, доля пути переноса,
    подъём над прямой от отрыва к касанию, дуга в сторону."""
    f = c["foot"]
    k = int(round(c["lift"] * N))
    a, b = f[k], f[0] + [0, c["L"], 0, 0, 0, 0]
    e = np.zeros(N)
    e[k:] = (f[k:, 1] - a[1]) / (b[1] - a[1])
    up, side = np.zeros(N), np.zeros(N)
    up[k:] = f[k:, 2] - (a[2] + (b[2] - a[2]) * e[k:])
    side[k:] = f[k:, 0] - (a[0] + (b[0] - a[0]) * e[k:])
    off = c["off"].copy()
    lead = -float(off[:, 1].mean()) / (c["L"] / 2)
    off[:, 1] -= off[:, 1].mean()
    return {
        "v": c["v"], "T": c["T"], "step": c["L"] / 2, "lift": k / N, "lead": lead,
        "track": abs(float(np.median(f[int(0.1 * N) : int(0.4 * N), 0]))), "toe_out": float(np.median(f[int(0.15 * N) : int(0.4 * N), 3])),
        "R": np.round(c["R"][..., :2].reshape(N, -1) * 20000).astype(np.int16), "off": off.astype(np.float32),
        "pitch": f[:, 4].astype(np.float32), "toe": f[:, 5].astype(np.float32), "go": e.astype(np.float32),
        "up": up.astype(np.float32), "side": side.astype(np.float32),
    }  # fmt: skip


def balanced(rounds=3):
    """Довести покачивание таза в готовой таблице до равновесия. Ошибка в четыре миллиметра на частоте
    шага сдвигает точку давления на десять сантиметров — мимо стопы. Находим самую маленькую поправку,
    с которой вес ложится под подошвы, и вносим её в данные: дальше физике исправлять нечего."""
    from .. import _native
    from ..figure import dynamics as D
    from ..figure import gait as G
    from ..figure import stride as S
    from ..figure.rig import MAN, Rig

    rig, H = Rig(MAN), MAN.height
    leg = rig.thigh("r") + rig.shin("r")
    wave = lambda x: np.column_stack([np.ones(len(x))] + [f(2 * np.pi * h * x) for h in (1, 2, 3, 4) for f in (np.cos, np.sin)])  # noqa: E731
    for it in range(rounds):
        d = dict(np.load(HERE / "gait.npz"))
        S.table.cache_clear(), S.cycle.cache_clear()
        worst = {}
        for nm, c in S.table().items():
            if nm in S.RUNNING:
                continue
            g = G.Gait(stride=c.step * leg / H, cadence=2 / c.T, style="" if nm in S.WALKING else nm)
            w = G.Walk(rig, G.Straight((0, 0), 0, g.stride * H), g)
            m = D.Motion(rig, w.pose, 0, 8 * c.T, tone=D.Tone(alive=0), balance=False)
            m._bake()
            q, sup = m._press(m.P, m.L, m.poses), m._support(m.poses)
            x = np.asarray(_native.plan_mass(m.FPS, q["press"].tolist(), q["A"][:, :2].tolist(), q["arm"].tolist(), sup, *D.STRIDE, 300))
            k = (m.ts > 2 * c.T) & (m.ts < 6 * c.T)
            co = np.linalg.lstsq(wave((w.u(m.ts[k]) / 2) % 1), x[k], rcond=None)[0]
            fit = wave(np.arange(N) / N) @ co / leg
            d[f"{nm}.lead"] = d[f"{nm}.lead"] - fit[:, 1].mean() / c.step
            fit[:, 1] -= fit[:, 1].mean()
            d[f"{nm}.off"] = d[f"{nm}.off"] + np.column_stack([fit, np.zeros(N)]).astype(np.float32)
            worst[nm] = float(np.ptp(fit[:, 1]) * leg / 2)
        np.savez_compressed(HERE / "gait.npz", **d)
        print(f"равновесие, круг {it + 1}: поправка до ±{max(worst.values()):.2f} см ({max(worst, key=worst.get)})")
    S.table.cache_clear(), S.cycle.cache_clear()


def gait(src):
    walks, runs = collect(src, WALKS), collect(src, RUNS)
    print(len(walks), "оборотов ходьбы,", len(runs), "оборотов бега")
    out, fix = {}, None
    for table, cs in ((SPEEDS, walks), (JOGS, runs)):
        v = np.array([c["v"] for c in cs]) * LEG
        who = np.array([c["who"] for c in cs])
        per = {q: np.sum(who == q) for q in set(who)}
        for nm, (at, width) in table.items():
            # Каждый человек весит одинаково, сколько бы раз его ни записали.
            w = np.exp(-0.5 * ((v - at) / width) ** 2) / np.array([per[q] for q in who]) ** 0.7
            c = finish(average(cs, w))
            if nm in SPEEDS:
                d = straighten(c, KNEE[nm])
                c["off"][:, 1:] += d
                fix = d if nm == "walk" else fix
                print(f"{nm}: таз вперёд {np.ptp(d[:, 0]) * 83:.1f} см размах, вверх {d[:, 1].mean() * 83:+.1f} см")
            else:
                c["off"][:, 2] += fix[:, 1].mean()
            out[nm] = store(c)
    for nm, takes in STYLES.items():
        cs = collect(src, takes)
        c = finish(average(cs, np.ones(len(cs))))
        c["off"][:, 1:] += 0.8 * fix  # та же ошибка скелета CMU, что и у обычной ходьбы
        out[nm] = store(c)
    for nm, c in out.items():
        print(f"{nm:8} {c['v'] * LEG:.2f} м/с, шаг {c['step'] * 0.471:.2f} роста, {2 / c['T']:.2f} шаг/с, опора {c['lift']:.2f}, колея {c['track'] * 83:.1f} см, отставание {c['lead']:.2f}")
    flat = {f"{nm}.{k}": np.asarray(x) for nm, c in out.items() for k, x in c.items()}
    np.savez_compressed(HERE / "gait.npz", **flat)


# Клипы: имя → (запись, начало, конец, что делает). Секунды.
MOVES = {
    "wait": ("137_28", 13.0, 28.0, "ждёт: переминается, оглядывается"),
    "sit_down": ("14_31", 0.6, 4.6, "садится на табурет"),
    "stand_up": ("14_31", 6.0, 9.0, "встаёт с табурета"),
    "cold": ("79_68", 0.5, 9.4, "мёрзнет: обхватывает себя, растирает плечи"),
    "drink": ("13_09", 0.0, 9.2, "пьёт из бутылки"),
    "wave": ("13_26", 0.0, 3.2, "машет рукой"),
    "pick_box": ("115_01", 0.4, 3.4, "наклоняется и поднимает коробку"),
    "pick_up": ("69_70", 1.2, 5.6, "приседает и поднимает предмет с пола"),
    "put_down": ("69_70", 5.8, 8.7, "приседает и ставит предмет на пол"),
    "press": ("79_93", 0.8, 9.3, "жмёт штангу над головой"),
    "push": ("81_05", 0.7, 11.2, "толкает тяжёлое"),
    "pitch": ("124_01", 1.2, 5.2, "бросает мяч с замахом, как питчер"),
    "box": ("14_01", 1.5, 12.0, "боксирует"),
    "run_start": ("104_53", 0.5, 2.5, "срывается на бег с места"),
    "run_stop": ("104_56", 0.0, 2.8, "тормозит с бега"),
    "turn_left": ("16_17", 0.3, 4.2, "идёт и поворачивает налево"),
    "turn_right": ("16_19", 0.3, 4.0, "идёт и поворачивает направо"),
    "jump": ("13_11", 0.6, 3.3, "прыгает вперёд с места"),
    "squat": ("13_29", 31.6, 38.0, "приседает"),
    "limp": ("91_16", 1.8, 7.2, "хромает"),
    "sweep": ("13_23", 2.0, 11.0, "подметает"),
    "cheer": ("79_69", 0.7, 5.9, "радуется"),
    "yawn": ("56_04", 30.6, 36.6, "зевает и потягивается"),
    "sneak": ("17_03", 0.0, 6.0, "крадётся"),
    "suitcase": ("70_05", 0.4, 7.5, "поднимает и несёт тяжёлый чемодан (9 кг)"),
}


def moves(src):
    out = {}
    for nm, (take, a, b, what) in MOVES.items():
        c = src.clip(take, fps=30.0, cut=7.0)
        c = c.cut(a, min(b, c.dur)).home()
        R = c.R[..., :2]
        out |= {
            f"{nm}.root": np.round(c.root * 1e4).astype(np.int32), f"{nm}.R": np.round(R * 2e4).astype(np.int16),
            f"{nm}.foot": np.round(c.foot * [1e4, 1e4, 1e4, 50, 200, 200, 50]).astype(np.int32), f"{nm}.down": c.down,
            f"{nm}.note": np.array(f"{what} · CMU {take}"),
        }  # fmt: skip
        print(f"{nm:10} {c.dur:5.1f} с  {what}")
    np.savez_compressed(HERE / "moves.npz", **out)


def main(argv=None):
    src = Source((argv or sys.argv[1:])[0])
    HERE.mkdir(exist_ok=True)
    gait(src)
    balanced()
    moves(src)


if __name__ == "__main__":
    main()
