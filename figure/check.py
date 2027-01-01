"""Автопроверки постановки: типичные ошибки позы ловятся до рендера.

    chk = Checker()
    for t in кадры:
        chk.frame(t, {"baba": (fig, sk, geos)}, props, holds={"baba.r": bundle})
    print(chk.report())        # пусто — всё чисто
    assert not chk.errors()    # для тестов и рендера без надзора

Что ловится:
- ik — рука или нога не дотянулась (заметки Rig.solve), скрут предплечья за пределом;
- proportion — кисть к голове вне 0,68…0,95 у взрослых, 0,56…0,85 у детей (кисти-«лопаты» и «пуговицы»);
- penetration — фаланга внутри предмета глубже 0,6 см;
- air_grip — рука «держит» предмет, а ни один палец его не касается (зазор > 1,5 см);
- foot_slide — стопа на полу поехала между кадрами (> 0,6 см; предупреждение: шаг — это нормально);
- floor — стопа ушла под пол;
- balance — стоит, а центр масс вышел за стопы больше чем на 3 см (предупреждение: поза «падает»);
- jump — рывок: скорость сустава скачком меняется больше чем на 6000 см/с² (переброс локтя,
  перепутанная поза) или выше 15 м/с; для быстрых движений порог растёт со скоростью и agile.
"""

from dataclasses import dataclass, field

import numpy as np

from .physics import offset
from .rig import SIDES

WARN, ERROR = "warn", "error"


@dataclass
class Issue:
    t: float
    kind: str
    who: str
    msg: str
    level: str = ERROR


@dataclass
class Checker:
    fps: float = 24.0
    agile: float = 1.0  # во сколько раз резче обычного можно двигаться: бег, удар, прыжок — 3
    issues: list = field(default_factory=list)
    _prev: dict = field(default_factory=dict)
    _seen: set = field(default_factory=set)
    _still: dict = field(default_factory=dict)  # сколько секунд фигура стоит неподвижно

    def add(self, t, kind, who, msg, level=ERROR):
        self.issues.append(Issue(round(t, 3), kind, who, msg, level))

    def frame(self, t, figs, props=(), holds=None):
        """figs: имя → (Figure, Skel, geos — кисти из fig.last_geos или None); props — предметы
        с sdf; holds: 'имя.r' → предмет, который эта кисть держит."""
        holds = holds or {}
        for name, (fig, sk, geos) in figs.items():
            b = sk.build
            for note in sk.notes:
                # Взгляд за пределом поворота головы — поза живая, просто глаза доводят: предупреждение.
                soft = isinstance(note, tuple) and note and note[0] == "look_limit"
                if isinstance(note, tuple) and note and note[0] == "unreachable" and abs(note[2]) < 0.3:
                    if abs(note[2]) < 0.1:
                        continue  # меньше миллиметра до цели — нога просто выпрямлена
                    soft = True
                self.add(t, "ik", name, str(note), WARN if soft else ERROR)
            if name not in self._seen:
                self._seen.add(name)
                ratio = (fig.hand_len or b.hand * b.height) / b.head_h
                lo, hi = (0.68, 0.95) if b.heads >= 6.5 else (0.56, 0.85)  # у детей голова крупнее
                if not lo <= ratio <= hi:
                    self.add(t, "proportion", name, f"кисть/голова = {ratio:.2f}")
            for n in SIDES:
                a = sk.p[f"ankle.{n}"]
                if a[2] < 0.025 * b.height:
                    self.add(t, "floor", name, f"лодыжка {n} на высоте {a[2]:.1f} см")
            prev = self._prev.get(name)
            if prev is not None and t > prev[0]:
                # Равновесие спрашивается только со стоящего: на ходу тело и должно падать вперёд.
                still = max(float(np.linalg.norm(sk.p[j] - prev[1].p[j])) for j in ("pelvis", "ankle.r", "ankle.l")) / (t - prev[0])
                stands = sk.p["pelvis"][2] > 0.85 * fig.rig.rest["pelvis"][2]  # сидящего держит сиденье
                self._still[name] = self._still.get(name, 0.0) + t - prev[0] if still < 3 and stands else 0.0
                if self._still[name] > 0.25:
                    over = offset(sk)
                    if over is not None and over > 3:
                        self.add(t, "balance", name, f"центр масс за опорой на {over:.1f} см", WARN)
            if prev is not None:
                dt = t - prev[0]
                if dt > 0:
                    # Рывок — скачок скорости (ускорение), а не просто быстрое движение: нога в
                    # переносе законно идёт 4–5 м/с, а переброс локтя — это смена скорости за кадр.
                    for j, p in sk.p.items():
                        v = (p - prev[1].p[j]) / dt
                        speed = float(np.linalg.norm(v))
                        acc = float(np.linalg.norm(v - prev[2][j])) / dt if prev[2] is not None else 0.0
                        # Останавливаются так же резко, как двигались: мерой служит и прошлая скорость.
                        fast = max(speed, float(np.linalg.norm(prev[2][j]))) if prev[2] is not None else speed
                        if speed > 1500 or acc > 6000 * max(self.agile, 1 + (fast / 300) ** 2):
                            self.add(t, "jump", name, f"{j}: {speed:.0f} см/с, ускорение {acc:.0f} см/с²")
                            break
                    rest = fig.rig.rest
                    for n in SIDES:
                        # Скольжение — по точке, которая стоит на полу в обоих кадрах (пятка или носок):
                        # перекат через носок двигает лодыжку законно.
                        hb = 0.2 * b.foot * b.height
                        ah = rest[f"ankle.{n}"][2]
                        pts = []
                        for s_ in (prev[1], sk):
                            heel = s_.p[f"ankle.{n}"] + s_.R[f"ankle.{n}"] @ np.array([0.0, -hb, -ah])
                            # Подушечка стопы круглая: на перекате её центр едет вперёд на r·угол,
                            # а касание остаётся на месте. Это качение, не скольжение.
                            f = s_.R[f"ankle.{n}"] @ np.array([0.0, 1.0, 0.0])
                            roll = rest[f"toe.{n}"][2] * np.arcsin(np.clip(f[2], -1, 1)) * f / max(np.hypot(f[0], f[1]), 0.2)
                            pts.append({"пятка": heel, "носок": s_.p[f"toe.{n}"] + roll * (1, 1, 0)})
                        for j, h0 in (("пятка", 0.0), ("носок", rest[f"toe.{n}"][2])):
                            a0, a1 = pts[0][j], pts[1][j]
                            # На полу — это ближе трёх миллиметров: перед касанием стопа законно
                            # идёт полого, в полусантиметре над полом.
                            if a0[2] < h0 + 0.3 and a1[2] < h0 + 0.3:
                                dd = float(np.linalg.norm((a1 - a0)[:2]))
                                if dd > 0.6:
                                    self.add(t, "foot_slide", name, f"{j} {n} уехала на {dd:.1f} см", WARN)
                                    break
            vel = None
            if prev is not None and t > prev[0]:
                vel = {j: (p - prev[1].p[j]) / (t - prev[0]) for j, p in sk.p.items()}
            self._prev[name] = (t, sk, vel)
            if geos:
                for n, geo in geos.items():
                    if geo is None:
                        continue
                    pts, rad = finger_points(geo)
                    for pr in props:
                        if not hasattr(pr, "sdf"):
                            continue
                        d = pr.sdf(pts) - rad
                        if d.min() < -0.6 - getattr(pr, "soft", 0.0):
                            self.add(t, "penetration", f"{name}.{n}", f"палец в «{pr.name}» на {-d.min():.1f} см")
                    pr = holds.get(f"{name}.{n}")
                    if pr is not None:
                        d = pr.sdf(pts) - rad
                        if d.min() > 1.5:
                            self.add(t, "air_grip", f"{name}.{n}", f"до «{pr.name}» {d.min():.1f} см — хват воздуха")

    def cut(self):
        """Склейка планов: прошлый кадр — другой план, скорость и скольжение по нему не считаются."""
        self._prev.clear()
        self._still.clear()

    def errors(self):
        return [i for i in self.issues if i.level == ERROR]

    def report(self):
        if not self.issues:
            return ""
        by = {}
        for i in self.issues:
            by.setdefault((i.kind, i.who), []).append(i)
        lines = []
        for (k, w), its in sorted(by.items()):
            ts = [i.t for i in its]
            lines.append(f"{its[0].level:5} {k:12} {w:14} {len(its):4} кадр(ов), {min(ts):.2f}–{max(ts):.2f} с: {its[0].msg}")
        return "\n".join(lines)


def finger_points(geo):
    """Точки фаланг кисти (мир) и их радиусы — для проверки касаний."""
    pts, rad = [], []
    for ph in [q for f in geo.fingers.values() for q in f] + list(geo.thumb[1:]):
        for t in (0.5, 1.0):
            pts.append(ph.a + (ph.b - ph.a) * t)
            rad.append(ph.r0 + (ph.r1 - ph.r0) * t)
    return np.array(pts), np.array(rad)
