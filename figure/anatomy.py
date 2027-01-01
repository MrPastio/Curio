"""Анатомия: кости, мышцы и жир, прикреплённые к скелету, и кожа по ним.

Почему не кольца: труба на каждую часть тела даёт куклу — швы на суставах, плечи вешалкой, локоть
без локтя. Здесь мышца записана как в атласе: начало на одной кости, прикрепление на другой, между
ними брюшко. Точки едут со своими костями, поэтому сустав деформируется сам:
- согнул локоть — бицепс укоротился и вспух (объём сохраняется: толщина ~ 1/√длины);
- поднял руку — лопатка поворачивается вслед, дельта сжимается, широчайшая и грудная тянутся;
- сел — ягодицы растянулись, бедро смялось о голень.

Таблица MUSCLES снята с эталона REF (мужчина 176 см, стоит, руки вдоль тела, ладони к бёдрам) в
сантиметрах мира: x — вправо, y — вперёд, z — вверх. Записана правая сторона, левая — зеркало.
На другую фигуру точки и толщины переносятся по отношению костей, ширины плеч и таза.

Узел: (система, (x, y, z), полуширина, полутолщина[, ось ширины]). Системы (`Frames`):
  pelvis, spine, chest, neck, head, clav — суставы скелета как есть;
  scap     — верх лопатки (акромион, ость): ключица плюс доворот вслед за поднятой рукой;
  blade    — её нижний угол: скользит по рёбрам и доворачивается вдвое меньше;
  arm:t    — плечо, скрут набран на долю t; fore:t — предплечье, пронация на долю t;
  elb:w    — на локте, согнут на долю w (локтевой отросток, сухожилия через сустав);
  hip:w    — на бедренном суставе, между тазом (0) и бедром (1); thigh:t — бедро;
  kne:w    — на колене, согнут на долю w (надколенник, мыщелки); shin, foot, toe — как есть.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import degrees, radians

import numpy as np

from .. import _native
from .geom import X, Y, Z, ortho_part, rot, rx, rz, unit, v3
from .rig import MAN, SIDES, Build, Rig, Skel, angles_of, rest_positions

REF = Build()

# вид ткани: bone — кость и связки (не зависят от силы), flesh — мышца, soft — жир и кожа
BONE, FLESH, SOFT = "bone", "flesh", "soft"
XW, YW, ZW = (1, 0, 0), (0, 1, 0), (0, 0, 1)


@dataclass(frozen=True)
class Muscle:
    name: str
    zone: str  # trunk, arm, leg, foot
    nodes: tuple
    u: tuple = XW  # ось ширины (направление полуширины) в позе эталона
    k: float = 1.2  # радиус слияния с соседями, см
    kind: str = FLESH
    pair: bool = True  # есть и слева
    sex: str = ""  # только у этого пола
    carve: bool = False


def M(name, zone, nodes, u=XW, k=1.2, kind=FLESH, **kw):
    return Muscle(name, zone, tuple(nodes), u, k, kind, **kw)


MUSCLES = (
    # ── туловище: клетка, живот, таз ─────────────────────────────────────────────────────
    M("клетка", "trunk", [
        ("chest", (0, -2.6, 145.0), 6.4, 5.0), ("chest", (0, -2.2, 140.5), 10.0, 7.4),
        ("chest", (0, -1.7, 134.0), 12.3, 9.0), ("chest", (0, -0.8, 127.0), 13.4, 10.0),
        ("chest", (0, -0.3, 120.0), 13.3, 9.9), ("chest", (0, 0.1, 114.5), 12.3, 9.2),
    ], kind=BONE, k=2.0, pair=False),
    M("живот", "trunk", [
        ("chest", (0, 0.2, 116.0), 11.8, 8.8), ("spine", (0, 0.4, 106.0), 11.4, 8.0),
        ("pelvis", (0, 0.3, 98.0), 12.2, 8.3), ("pelvis", (0, 0.0, 91.5), 13.6, 8.6),
        ("pelvis", (0, -0.4, 86.0), 9.5, 7.6),
    ], kind=SOFT, k=3.0, pair=False),
    M("под лопаткой и грудной", "trunk", [
        ("chest", (6.0, -1.8, 139.5), 5.0, 5.4), ("scap", (11.5, -1.6, 138.5), 4.6, 4.6), ("arm:0", (17.0, -1.4, 137.0), 3.0, 3.2),
    ], u=ZW, k=2.0, kind=SOFT),
    # Подмышечная клетчатка: у поднятой руки между широчайшей и грудной — ямка, а не сквозная дыра.
    M("подмышечная клетчатка", "trunk", [
        ("chest", (11.0, -1.6, 122.0), 2.4, 3.2), ("chest", (12.4, -1.8, 129.0), 2.7, 3.6), ("clav", (15.4, -1.6, 136.0), 3.0, 3.6),
    ], k=2.4, kind=SOFT),
    # Между рёбрами и широчайшей: рука вверх — прядь отходит вслед за ней, а щели под ней не бывает.
    M("клетчатка лопатки", "trunk", [
        ("chest", (10.6, -2.6, 121.0), 2.0, 2.4), ("blade", (12.2, -3.0, 127.5), 2.7, 3.0), ("blade", (14.0, -2.6, 132.5), 2.9, 3.0), ("arm:0", (16.2, -1.6, 135.5), 1.8, 2.0),
    ], k=3.2, kind=SOFT),
    # Под ключицей у живого человека пологая ямка, а не провал между костью и грудной мышцей.
    M("подключичная клетчатка", "trunk", [
        ("chest", (3.0, 2.4, 141.6), 2.4, 2.2), ("chest", (8.4, 1.8, 141.6), 2.6, 2.6), ("scap", (13.4, 0.4, 141.2), 2.6, 2.6),
        ("arm:0", (17.0, -0.4, 140.0), 2.4, 2.4),
    ], u=ZW, k=1.6, kind=SOFT),
    M("гребень таза", "trunk", [
        ("pelvis", (9.6, 4.6, 97.0), 1.1, 1.1), ("pelvis", (12.4, 1.4, 99.4), 1.4, 1.3), ("pelvis", (9.6, -4.0, 99.6), 1.4, 1.2),
    ], kind=BONE, k=2.4),
    M("прямая живота", "trunk", [
        ("pelvis", (2.0, 6.4, 87.0), 2.0, 0.9), ("pelvis", (3.0, 6.8, 94.5), 2.9, 1.1),
        ("spine", (3.3, 6.9, 103.0), 3.0, 1.2), ("spine", (3.4, 7.3, 110.0), 3.1, 1.2),
        ("chest", (3.9, 7.9, 117.0), 3.1, 1.0), ("chest", (4.3, 8.0, 122.5), 2.6, 0.6),
    ], k=1.3),
    M("косая живота", "trunk", [
        ("chest", (11.2, 1.6, 116.0), 2.0, 3.4), ("spine", (10.2, 1.2, 105.0), 2.4, 3.9), ("pelvis", (11.4, 1.4, 98.0), 2.4, 3.4),
    ], k=1.8),
    M("разгибатель спины", "trunk", [
        ("pelvis", (2.7, -7.2, 94.0), 2.2, 1.5), ("spine", (3.1, -6.8, 104.5), 2.9, 2.1),
        ("chest", (3.5, -8.2, 116.0), 2.8, 1.9), ("chest", (3.0, -9.0, 128.0), 2.2, 1.4),
    ], k=1.3),
    M("большая ягодичная", "trunk", [
        ("pelvis", (4.2, -6.4, 96.5), 3.2, 2.6), ("hip:.25", (7.6, -7.0, 90.0), 6.0, 5.0),
        ("hip:.5", (8.6, -6.9, 85.0), 6.0, 5.2), ("thigh:0", (12.0, -3.6, 78.5), 3.0, 2.6),
    ], u=(0.85, 0, 0.5), k=1.6),
    M("средняя ягодичная", "trunk", [
        ("pelvis", (11.0, -1.8, 99.0), 3.4, 2.0), ("hip:.3", (13.2, -1.6, 93.0), 4.2, 2.6), ("thigh:0", (14.6, -1.0, 87.0), 2.6, 2.2),
    ], u=YW, k=2.0),
    # ── грудь и спина ────────────────────────────────────────────────────────────────────
    M("большая грудная, ключичная", "trunk", [
        ("chest", (3.6, 4.8, 141.2), 2.2, 1.3), ("chest", (9.2, 5.6, 137.8), 3.2, 2.0),
        ("scap", (14.4, 4.0, 136.0), 2.6, 1.9), ("arm:0", (18.4, 1.4, 134.6), 1.5, 1.3),
    ], u=ZW, k=1.6),
    M("большая грудная, грудинная", "trunk", [
        ("chest", (1.7, 6.6, 134.5), 3.4, 1.1), ("chest", (7.4, 7.2, 131.2), 4.2, 2.0),
        ("chest", (13.0, 4.9, 131.8), 3.4, 2.4), ("arm:0", (18.2, 1.3, 133.8), 1.6, 1.4),
    ], u=ZW, k=1.4),
    M("большая грудная, брюшная", "trunk", [
        ("chest", (2.4, 7.7, 126.6), 1.8, 0.9), ("chest", (7.4, 7.5, 126.6), 2.6, 1.3),
        ("chest", (12.4, 5.3, 128.8), 2.6, 1.8), ("arm:0", (17.8, 1.0, 133.2), 1.4, 1.2),
    ], u=ZW, k=1.7),
    M("зубчатая", "trunk", [
        ("chest", (12.4, 3.6, 121.5), 1.5, 1.2), ("chest", (12.8, 0.2, 125.5), 3.0, 1.6),
    ], u=ZW, k=1.4),
    M("широчайшая", "trunk", [
        ("pelvis", (3.6, -6.8, 100.0), 2.8, 0.9), ("chest", (8.4, -6.9, 113.0), 5.0, 1.3, (0.9, 0.45, 0)),
        ("chest", (12.6, -4.6, 122.5), 4.4, 1.8, (0.5, 0.85, 0)), ("blade", (14.6, -4.0, 130.0), 2.8, 2.0, (0.3, 0.95, 0)),
        ("arm:0", (17.0, -1.2, 134.0), 1.5, 1.3, (0, 1, 0)),
    ], k=1.8),
    M("трапеция верхняя", "trunk", [
        ("head", (2.4, -5.6, 158.6), 1.4, 1.2), ("neck", (3.5, -5.2, 151.6), 2.2, 1.7),
        ("chest", (7.4, -4.4, 146.9), 3.0, 1.9), ("scap", (12.6, -3.4, 145.0), 2.6, 1.6), ("scap", (16.6, -2.2, 144.0), 1.8, 1.3),
    ], u=YW, k=2.4),
    M("трапеция средняя", "trunk", [
        ("chest", (1.4, -9.0, 141.0), 3.4, 0.9), ("scap", (8.0, -8.8, 140.4), 3.0, 1.2), ("scap", (14.0, -5.6, 143.0), 1.5, 1.1),
    ], u=ZW, k=1.6),
    M("трапеция нижняя", "trunk", [
        ("chest", (1.0, -9.0, 121.0), 1.4, 0.8), ("chest", (4.0, -9.9, 130.0), 2.8, 1.0), ("scap", (8.4, -9.0, 138.0), 2.0, 1.0),
    ], u=(0.95, 0, -0.3), k=1.4),
    M("лопатка и подостная", "trunk", [
        ("blade", (8.4, -8.0, 127.5), 1.9, 1.0), ("blade", (10.0, -8.3, 133.0), 4.2, 1.7), ("scap", (12.4, -7.2, 138.4), 3.0, 1.7),
    ], u=(0.9, 0.4, 0), k=1.5),
    M("большая круглая", "trunk", [
        ("blade", (9.8, -7.0, 127.6), 1.5, 1.2), ("blade", (13.6, -5.4, 130.2), 2.1, 1.8), ("arm:0", (17.2, -2.4, 133.4), 1.4, 1.2),
    ], u=ZW, k=1.2),
    M("ключица", "trunk", [
        ("clav", (2.2, 5.1, 142.6), 1.1, 1.0), ("clav", (7.0, 4.9, 143.2), 0.85, 0.85),
        ("clav", (12.6, 1.8, 144.4), 0.8, 0.75), ("clav", (17.4, -0.8, 144.7), 1.3, 0.9),
    ], u=YW, k=0.9, kind=BONE),
    M("ярёмная ямка", "trunk", [("chest", (0, 6.6, 144.2), 1.3, 1.4), ("chest", (0, 5.8, 143.0), 1.0, 1.0)],
      k=1.2, kind=BONE, pair=False, carve=True),
    M("надключичная ямка", "trunk", [("clav", (6.4, 3.4, 147.2), 1.4, 0.9), ("clav", (9.6, 1.8, 147.7), 1.2, 0.8)],
      u=XW, k=1.8, kind=BONE, carve=True),
    M("борозда спины", "trunk", [
        ("pelvis", (0, -9.7, 96.0), 0.8, 0.8), ("spine", (0, -9.6, 105.0), 0.9, 0.9),
        ("chest", (0, -11.2, 118.0), 0.8, 0.8), ("chest", (0, -11.7, 134.0), 0.6, 0.7),
    ], k=1.6, kind=BONE, pair=False, carve=True),
    # ── шея ──────────────────────────────────────────────────────────────────────────────
    M("шея", "trunk", [
        ("chest", (0, -2.4, 142.0), 6.4, 5.8), ("neck", (0, -2.3, 147.8), 5.5, 5.5),
        ("neck", (0, -2.1, 152.6), 5.2, 5.5), ("head", (0, -1.8, 158.0), 5.2, 5.8), ("head", (0, -1.0, 162.0), 5.0, 5.6),
    ], k=2.0, kind=BONE, pair=False),
    M("грудино-ключично-сосцевидная", "trunk", [
        ("head", (5.0, -2.6, 159.5), 1.4, 1.1), ("neck", (4.2, 0.4, 153.4), 1.7, 1.1), ("neck", (2.9, 2.6, 148.0), 1.2, 0.9), ("clav", (1.8, 4.3, 144.0), 0.8, 0.8),
    ], u=(0.55, -0.83, 0), k=0.9),
    M("гортань", "trunk", [("neck", (0, 2.7, 153.0), 1.5, 1.3), ("neck", (0, 2.7, 148.6), 1.6, 1.0)],
      k=1.3, kind=BONE, pair=False, sex="m"),
    # ── рука ─────────────────────────────────────────────────────────────────────────────
    M("дельта средняя", "arm", [
        ("scap", (18.9, -1.6, 143.2), 2.0, 1.5), ("arm:0", (21.0, -1.5, 138.8), 3.0, 2.4),
        ("arm:.2", (21.7, -1.3, 132.8), 2.7, 2.1), ("arm:.5", (20.3, -0.8, 123.6), 1.1, 1.0),
    ], u=YW, k=1.5),
    M("дельта передняя", "arm", [
        ("clav", (15.0, 1.9, 143.5), 1.5, 1.3), ("arm:0", (18.9, 2.6, 138.6), 2.8, 2.3),
        ("arm:.2", (20.1, 2.0, 131.8), 2.4, 2.0), ("arm:.5", (20.3, -0.3, 123.8), 1.0, 1.0),
    ], u=(0.8, -0.6, 0), k=1.3),
    M("дельта задняя", "arm", [
        ("scap", (14.0, -5.6, 142.6), 1.5, 1.2), ("arm:0", (18.9, -5.2, 138.2), 2.6, 2.0),
        ("arm:.2", (20.2, -4.3, 131.4), 2.2, 1.8), ("arm:.5", (20.4, -1.5, 123.8), 1.0, 1.0),
    ], u=(0.8, 0.6, 0), k=1.3),
    M("плечевая кость", "arm", [
        ("arm:0", (18.4, -1.4, 140.6), 3.0, 3.0), ("arm:.5", (18.6, -1.2, 124.0), 2.6, 2.6), ("arm:1", (18.5, -1.4, 110.5), 2.7, 2.1),
    ], k=1.4, kind=BONE),
    M("бицепс", "arm", [
        ("arm:0", (17.9, 1.0, 136.5), 1.2, 1.1), ("arm:.6", (18.2, 2.2, 127.0), 2.9, 2.2), ("arm:1", (18.3, 2.3, 119.6), 3.0, 2.4),
        ("elb:.5", (18.4, 1.2, 111.8), 1.6, 1.2), ("fore:.2", (18.6, 0.6, 105.6), 0.9, 0.8),
    ], k=1.1),
    M("плечевая", "arm", [
        ("arm:.8", (20.0, 0.4, 121.0), 1.3, 1.6), ("arm:1", (19.9, 0.5, 114.4), 1.7, 1.6), ("elb:.5", (18.8, 0.5, 107.8), 1.2, 1.0),
    ], k=1.1),
    M("трицепс, длинная", "arm", [
        ("scap", (16.4, -3.6, 136.5), 1.4, 1.3), ("arm:.4", (16.9, -4.2, 128.0), 2.7, 2.3),
        ("arm:1", (17.3, -3.9, 120.0), 2.3, 1.8), ("elb:.5", (18.4, -3.4, 110.8), 1.4, 0.8),
    ], k=1.1),
    M("трицепс, латеральная", "arm", [
        ("arm:.2", (20.1, -3.5, 133.0), 1.5, 1.4), ("arm:.7", (20.3, -3.9, 125.0), 2.4, 2.0),
        ("arm:1", (19.6, -3.6, 118.0), 1.6, 1.3), ("elb:.5", (18.6, -3.4, 110.8), 1.3, 0.8),
    ], k=1.0),
    M("мыщелки плеча", "arm", [("elb:.35", (16.8, -1.5, 109.8), 1.7, 1.4), ("elb:.35", (20.4, -1.3, 109.8), 1.7, 1.4)],
      u=YW, k=1.2, kind=BONE),
    M("локтевой отросток", "arm", [("elb:.6", (18.5, -3.0, 109.6), 1.2, 1.0), ("elb:1", (18.5, -3.1, 106.6), 1.0, 0.9)],
      k=1.1, kind=BONE),
    M("лучевая и локтевая", "arm", [
        ("fore:.1", (18.5, -1.2, 106.0), 2.4, 2.2), ("fore:.5", (18.5, -1.3, 95.0), 2.5, 1.7),
        ("fore:1", (18.5, -1.4, 87.0), 2.5, 1.6), ("wrist", (18.5, -1.4, 82.0), 2.6, 1.65),
    ], u=YW, k=1.2, kind=BONE),
    M("плечелучевая", "arm", [
        ("arm:1", (20.5, 0.0, 115.5), 1.1, 1.1), ("elb:.5", (20.7, 1.1, 108.6), 1.8, 1.5),
        ("fore:.35", (20.0, 1.6, 101.5), 1.8, 1.5), ("fore:.8", (18.9, 1.0, 91.0), 1.0, 0.9),
    ], u=YW, k=1.1),
    M("сгибатели кисти", "arm", [
        ("elb:.4", (16.5, -1.4, 109.8), 1.2, 1.2), ("fore:.1", (16.4, -0.2, 103.5), 2.6, 1.9),
        ("fore:.45", (16.8, -0.2, 97.0), 2.3, 1.6), ("fore:.9", (17.4, -0.8, 87.5), 1.5, 1.0),
    ], u=YW, k=1.1),
    M("разгибатели кисти", "arm", [
        ("elb:.4", (20.7, -2.0, 109.0), 1.2, 1.2), ("fore:.1", (20.4, -2.4, 102.8), 2.2, 1.7),
        ("fore:.45", (19.9, -2.2, 96.0), 1.8, 1.4), ("fore:.9", (19.3, -1.6, 88.0), 1.4, 1.0),
    ], u=YW, k=1.1),
    M("локтевой край", "arm", [
        ("fore:.05", (18.1, -3.4, 105.5), 1.4, 1.3), ("fore:.5", (18.2, -3.4, 96.0), 1.2, 1.1), ("fore:1", (19.0, -3.4, 85.4), 1.1, 1.0),
    ], k=1.0, kind=BONE),
    # ── нога ─────────────────────────────────────────────────────────────────────────────
    M("бедренная кость", "leg", [
        ("hip:.5", (9.2, 0.0, 88.0), 5.0, 5.0), ("thigh:.4", (9.8, 0.5, 70.0), 3.6, 3.6), ("thigh:1", (9.2, 0.2, 53.0), 3.9, 3.4),
    ], k=2.0, kind=BONE),
    M("напрягатель фасции", "leg", [
        ("pelvis", (12.4, 2.6, 95.5), 1.8, 1.6), ("hip:.6", (14.0, 1.4, 87.5), 3.0, 2.3), ("thigh:.2", (14.3, 1.0, 78.0), 2.6, 1.6),
    ], u=YW, k=2.0),
    M("прямая бедра", "leg", [
        ("pelvis", (10.2, 4.4, 94.0), 1.6, 1.3), ("hip:.7", (10.0, 6.0, 84.5), 3.2, 2.4), ("thigh:.3", (9.9, 6.6, 73.5), 4.0, 2.7),
        ("thigh:.8", (9.6, 5.4, 61.5), 3.3, 2.1), ("kne:.5", (9.2, 4.4, 52.8), 1.8, 1.0),
    ], k=1.3),
    M("латеральная широкая", "leg", [
        ("thigh:.1", (13.4, 1.6, 83.0), 2.8, 2.4), ("thigh:.4", (14.3, 2.0, 71.5), 4.1, 3.2),
        ("thigh:.8", (12.9, 2.8, 60.0), 3.3, 2.6), ("kne:.5", (11.2, 3.0, 52.0), 1.4, 1.3),
    ], u=(-0.35, 0.94, 0), k=1.3),
    M("медиальная широкая", "leg", [
        ("thigh:.5", (6.8, 3.2, 70.0), 2.3, 2.1), ("thigh:.9", (6.0, 3.0, 59.5), 2.7, 2.4), ("kne:.4", (6.6, 2.7, 52.4), 2.0, 1.7),
    ], u=(0.4, 0.9, 0), k=1.1),
    M("приводящие", "leg", [
        ("pelvis", (2.8, 0.8, 85.0), 1.8, 2.2), ("hip:.7", (4.7, 0.1, 79.5), 3.8, 5.0), ("thigh:.3", (5.3, -0.3, 71.0), 3.7, 4.5),
        ("thigh:.7", (6.1, -0.5, 59.0), 2.4, 2.9),
    ], k=1.6),
    M("двуглавая бедра", "leg", [
        ("hip:.5", (7.2, -4.4, 82.0), 2.0, 2.0), ("thigh:.4", (11.0, -4.8, 70.0), 3.5, 2.6), ("thigh:.9", (12.0, -4.2, 58.0), 2.4, 1.9),
        ("kne:.6", (12.4, -2.4, 49.4), 1.1, 1.1), ("shin", (12.4, -1.0, 44.5), 0.9, 0.9),
    ], u=(0.9, 0.4, 0), k=1.2),
    M("полусухожильная", "leg", [
        ("hip:.5", (6.6, -4.4, 82.0), 2.0, 2.0), ("thigh:.4", (6.9, -5.3, 69.5), 3.4, 2.6), ("thigh:.9", (6.5, -4.5, 57.5), 2.4, 2.0),
        ("kne:.6", (6.0, -2.7, 49.4), 1.1, 1.2), ("shin", (6.5, 0.4, 43.0), 0.9, 1.0),
    ], u=(0.9, -0.4, 0), k=1.2),
    M("мыщелки бедра", "leg", [("kne:.35", (7.0, 0.3, 49.8), 3.1, 2.7), ("kne:.35", (11.3, 0.3, 49.8), 3.0, 2.7)], u=YW, k=1.4, kind=BONE),
    M("плато голени", "leg", [("shin", (7.0, 0.5, 45.4), 2.8, 2.1), ("shin", (11.2, 0.3, 45.4), 2.6, 2.1)], u=YW, k=1.4, kind=BONE),
    M("надколенник", "leg", [("kne:.5", (9.1, 3.5, 51.4), 1.9, 1.3), ("kne:.5", (9.1, 3.6, 48.6), 1.8, 1.3)], k=1.0, kind=BONE),
    M("капсула колена", "leg", [("kne:.5", (6.9, 1.6, 47.8), 2.4, 2.2), ("kne:.5", (11.3, 1.5, 47.8), 2.4, 2.2)], u=ZW, k=1.6, kind=SOFT),
    M("связка надколенника", "leg", [("kne:.7", (9.1, 3.4, 47.6), 1.0, 0.9), ("shin", (9.0, 3.0, 42.6), 1.2, 1.0)], k=0.9, kind=BONE),
    M("большеберцовая", "leg", [
        ("shin", (8.8, 1.4, 44.0), 2.7, 2.4), ("shin", (8.4, 1.7, 33.0), 2.1, 2.1), ("shin", (8.3, 1.0, 20.0), 1.7, 1.8), ("shin", (8.4, 0.3, 9.0), 2.1, 2.0),
    ], k=1.3, kind=BONE),
    M("передняя большеберцовая", "leg", [
        ("shin", (11.0, 1.6, 42.0), 1.4, 1.4), ("shin", (10.8, 1.9, 34.0), 1.9, 1.7), ("shin", (9.9, 1.9, 24.0), 1.3, 1.3), ("shin", (8.6, 2.0, 12.0), 0.8, 0.8),
    ], k=1.1),
    M("малоберцовые", "leg", [
        ("shin", (12.4, -0.7, 43.0), 1.4, 1.4), ("shin", (12.3, -0.7, 33.0), 1.6, 1.7), ("shin", (11.6, -0.9, 21.0), 1.2, 1.2), ("shin", (11.1, -1.2, 9.5), 0.9, 1.0),
    ], k=1.1),
    M("икра внутренняя", "leg", [
        ("kne:.3", (7.0, -2.6, 53.0), 1.3, 1.2), ("shin", (6.6, -3.3, 43.5), 2.6, 2.2), ("shin", (6.7, -3.9, 35.5), 2.9, 2.5),
        ("shin", (7.9, -3.5, 26.0), 1.7, 1.4), ("shin", (8.8, -3.7, 17.0), 1.0, 0.9),
    ], k=1.0),
    M("икра наружная", "leg", [
        ("kne:.3", (11.2, -2.6, 53.0), 1.3, 1.2), ("shin", (11.5, -3.2, 44.0), 2.4, 2.1), ("shin", (11.4, -3.6, 37.5), 2.5, 2.2),
        ("shin", (10.1, -3.4, 28.5), 1.6, 1.3), ("shin", (9.1, -3.7, 17.0), 1.0, 0.9),
    ], k=1.0),
    M("камбаловидная", "leg", [
        ("shin", (9.2, -1.4, 41.0), 2.8, 2.4), ("shin", (9.2, -1.7, 30.0), 3.4, 2.5), ("shin", (9.0, -2.1, 20.0), 2.5, 1.9), ("shin", (9.0, -3.0, 11.0), 1.3, 1.3),
    ], k=1.3),
    M("ахиллово сухожилие", "leg", [("shin", (9.0, -3.8, 16.0), 0.9, 0.8), ("shin", (9.0, -4.1, 9.0), 0.85, 0.8), ("foot", (9.0, -4.7, 4.0), 1.3, 1.0)],
      k=1.0, kind=BONE),
    M("лодыжка внутренняя", "leg", [("shin", (6.8, 0.3, 10.5), 1.0, 1.1), ("shin", (6.6, 0.4, 7.6), 1.2, 1.3)], k=0.9, kind=BONE),
    M("лодыжка наружная", "leg", [("shin", (11.3, -0.8, 10.0), 0.9, 1.0), ("shin", (11.6, -0.8, 6.6), 1.1, 1.2)], k=0.9, kind=BONE),
    # ── стопа ────────────────────────────────────────────────────────────────────────────
    M("голеностоп", "foot", [("shin", (9.1, 0.0, 12.0), 2.5, 2.7), ("shin", (9.1, 0.0, 7.0), 2.7, 3.0)], k=1.6, kind=BONE),
    M("пятка", "foot", [("foot", (9.0, -3.0, 3.3), 2.7, 2.9), ("foot", (9.2, 0.0, 3.4), 2.8, 2.8)], k=1.6, kind=BONE),
    M("подъём", "foot", [
        ("foot", (9.0, 0.6, 5.8), 2.6, 2.3), ("foot", (8.5, 4.6, 4.8), 3.0, 2.2), ("foot", (8.4, 9.0, 3.4), 3.4, 1.8), ("foot", (8.9, 12.4, 2.4), 3.9, 1.5),
    ], k=1.5, kind=BONE),
    M("наружный край стопы", "foot", [
        ("foot", (11.0, -1.0, 2.1), 1.7, 1.7), ("foot", (12.0, 4.0, 1.9), 1.7, 1.6), ("foot", (12.5, 9.4, 1.7), 1.7, 1.4), ("toe", (12.6, 12.0, 1.5), 1.3, 1.2),
    ], k=1.2, kind=SOFT),
    M("подушка большого пальца", "foot", [
        ("foot", (6.3, 8.4, 2.8), 1.7, 1.6), ("foot", (5.9, 12.4, 2.2), 1.9, 1.8), ("toe", (6.0, 14.6, 1.7), 1.5, 1.3),
    ], k=1.0, kind=SOFT),
    M("большой палец", "foot", [("toe", (6.0, 13.8, 1.8), 1.5, 1.35), ("toe", (6.2, 17.2, 1.6), 1.25, 1.1), ("toe", (6.35, 19.4, 1.4), 1.4, 1.1)],
      k=0.5, kind=BONE),
    M("второй палец", "foot", [("toe", (8.3, 13.8, 1.9), 1.05, 1.1), ("toe", (8.45, 17.4, 1.8), 0.85, 0.9), ("toe", (8.5, 19.5, 1.1), 0.9, 0.8)], k=0.4, kind=BONE),
    M("третий палец", "foot", [("toe", (9.9, 13.4, 1.8), 1.0, 1.05), ("toe", (10.15, 16.6, 1.7), 0.8, 0.85), ("toe", (10.25, 18.4, 1.05), 0.85, 0.75)], k=0.4, kind=BONE),
    M("четвёртый палец", "foot", [("toe", (11.3, 12.8, 1.7), 0.95, 1.0), ("toe", (11.65, 15.5, 1.55), 0.8, 0.8), ("toe", (11.75, 17.1, 1.0), 0.8, 0.7)], k=0.4, kind=BONE),
    M("мизинец стопы", "foot", [("toe", (12.6, 11.8, 1.5), 1.0, 1.0), ("toe", (13.05, 14.0, 1.3), 0.85, 0.8), ("toe", (13.1, 15.4, 0.95), 0.85, 0.7)], k=0.4, kind=BONE),
    # ── женская фигура и жир под кожей ───────────────────────────────────────────────────
    M("грудь", "trunk", [
        ("chest", (7.4, 5.0, 131.6), 4.4, 4.2), ("chest", (7.8, 8.2, 127.8), 5.2, 5.0), ("chest", (8.2, 10.4, 126.6), 4.0, 3.9),
    ], k=1.9, kind=SOFT, sex="f"),
    M("жир бедра", "leg", [("hip:.6", (13.4, -1.2, 86.0), 4.8, 3.9), ("thigh:.2", (12.8, -0.8, 77.0), 4.8, 3.8), ("thigh:.6", (11.6, -0.4, 66.0), 3.6, 2.8)],
      u=YW, k=2.6, kind=SOFT, sex="f"),
    M("внутренняя сторона бедра", "leg", [("hip:.7", (5.2, 0.0, 80.0), 4.4, 3.8), ("thigh:.4", (6.0, 0.0, 70.0), 3.9, 3.2)], u=YW, k=2.2, kind=SOFT, sex="f"),
)

ZONES = ("trunk", "arm.r", "arm.l", "leg.r", "leg.l", "foot.r", "foot.l")
# Шаг сетки кожи по зонам, см: пальцам ног нужен мелкий.
CELL = {"trunk": 1.2, "arm": 0.95, "leg": 1.1, "foot": 0.6}
OVERLAP = 0.7
BELLY = 0.6  # какую долю пути от начала до прикрепления занимает само брюшко, остальное — сухожилие
ROUND = 0.7
GRIP = ("сгибатели кисти", "разгибатели кисти", "плечелучевая")  # сжатый кулак твердит предплечье
# Стыки зон: (зона, зона, сустав, сдвиг от него в см эталона, радиус полного слияния, где кончается, k)
SEAMS = (
    ("trunk", "arm", "shoulder", (-1.0, 0, 0), 11.0, 17.0, 2.6),
    ("trunk", "leg", "hip", (0, 0, -2.0), 13.0, 19.0, 2.4),
    ("leg", "foot", "ankle", (0, 0, 1.5), 6.5, 10.0, 1.8),
)


# ------------------------------------------------------------------ системы узлов
def _blend_rot(A, B, w):
    """Поворот между A и B по кратчайшей дуге."""
    if w <= 0:
        return A
    if w >= 1:
        return B
    rel = A.T @ B
    c = np.clip((np.trace(rel) - 1) / 2, -1, 1)
    ang = float(np.arccos(c))
    if ang < 1e-9:
        return A
    axis = v3(rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1])
    if np.linalg.norm(axis) < 1e-9:
        axis = np.linalg.eigh((rel + rel.T) / 2)[1][:, -1]
    return A @ rot(axis, ang * w)


class Frames:
    """Системы, к которым крепятся узлы: имя → (начало, поворот). Имена — в начале файла."""

    def __init__(self, sk: Skel):
        self.sk = sk
        self._memo = {}

    def __call__(self, name, n):
        key = (name, n)
        if key not in self._memo:
            self._memo[key] = self._make(name, n)
        return self._memo[key]

    def _make(self, name, n):
        p, R = self.sk.p, self.sk.R
        base, _, w = name.partition(":")
        w = float(w) if w else 0.0
        s = SIDES[n]
        if base in ("pelvis", "spine", "chest", "neck", "head"):
            return p[base], R[base]
        if base == "clav":
            return p[f"clav.{n}"], R[f"clav.{n}"]
        if base in ("scap", "blade"):
            return p[f"shoulder.{n}"], self._scapula(n, 0.26 if base == "scap" else 0.11)
        if base == "arm":
            tw = angles_of(f"shoulder.{n}", self.sk.L[f"shoulder.{n}"])["twist"]
            return p[f"shoulder.{n}"], R[f"shoulder.{n}"] @ rz(-s * tw * (1 - w))
        if base in ("elb", "fore"):
            a = angles_of(f"elbow.{n}", self.sk.L[f"elbow.{n}"])
            U = R[f"shoulder.{n}"]
            if base == "elb":
                return p[f"elbow.{n}"], U @ rx(a["bend"] * w)
            return p[f"elbow.{n}"], U @ rx(a["bend"]) @ rz(s * a["twist"] * w)
        if base == "wrist":
            # Запястье кожи не гнётся вместе с кистью: предплечье кончается у сустава.
            return p[f"wrist.{n}"], R[f"elbow.{n}"]
        if base in ("hip", "thigh"):
            tw = angles_of(f"hip.{n}", self.sk.L[f"hip.{n}"])["twist"]
            if base == "thigh":
                return p[f"hip.{n}"], R[f"hip.{n}"] @ rz(-s * tw * (1 - w))
            return p[f"hip.{n}"], _blend_rot(R["pelvis"], R[f"hip.{n}"] @ rz(-s * tw), w)
        if base == "kne":
            bend = angles_of(f"knee.{n}", self.sk.L[f"knee.{n}"])["bend"]
            return p[f"knee.{n}"], R[f"hip.{n}"] @ rx(-bend * w)
        if base in ("shin", "foot", "toe"):
            j = {"shin": "knee", "foot": "ankle", "toe": "toe"}[base]
            return p[f"{j}.{n}"], R[f"{j}.{n}"]
        raise KeyError(name)

    def _scapula(self, n, share):
        """Плечелопаточный ритм: после 30° подъёма руки лопатка поворачивается вслед за ней."""
        C = self.sk.R[f"clav.{n}"]
        d = C.T @ self.sk.R[f"shoulder.{n}"] @ (-Z)
        up = degrees(np.arccos(np.clip(-d[2], -1, 1)))
        lift = share * max(0.0, up - 30.0)
        axis = np.cross(-Z, d)
        if lift < 1e-6 or np.linalg.norm(axis) < 1e-6:
            return C
        # Вперёд лопатка почти не наклоняется — скользит; поворачивается она в плоскости спины.
        axis = axis * np.array([0.35, 1.0, 1.0])
        return C @ rot(axis, radians(lift) * np.linalg.norm(axis) / np.linalg.norm(np.cross(-Z, d)))


# Сустав, от которого отсчитан узел (в позе покоя все повороты единичные).
_JOINT = {"scap": "shoulder", "blade": "shoulder", "arm": "shoulder", "elb": "elbow", "fore": "elbow", "kne": "knee", "thigh": "hip", "shin": "knee",
          "foot": "ankle"}
_AXIAL = ("pelvis", "spine", "chest", "neck", "head")


def _joint_of(frame, n):
    base = frame.partition(":")[0]
    if base in _AXIAL:
        return base
    return f"{_JOINT.get(base, base)}.{n}"


@dataclass(frozen=True)
class _Tube:
    """Объём, перенесённый на телосложение: системы узлов, смещения, радиусы, оси."""

    name: str
    side: str
    frames: tuple
    at: np.ndarray
    u: np.ndarray
    r: np.ndarray
    k: float
    flesh: bool
    rest: float  # длина в покое
    cross: tuple = ()  # суставы, через которые проходит мышца (life.crossed)


def muscles(b: Build):
    """Какие объёмы есть у этого человека."""
    return [m for m in MUSCLES if not (m.sex and m.sex != b.sex or (m.sex == "f" and b.grown == 0))]


class Anatomy:
    """Плоть одного телосложения. pose(sk) → Body: поле, кожа по зонам."""

    def __init__(self, build: Build):
        self.build = b = build
        self.rig = Rig(b)
        self.ref = rest_positions(REF)
        self.rest = rest_positions(b)
        self._scales()
        self.tubes = {z: [] for z in ZONES}
        shapes = {}
        if b.form:
            from .physique import tubes

            shapes = tubes(b)
        for m in muscles(b):
            for n in SIDES if m.pair else ("r",):
                zone = m.zone if m.zone == "trunk" else f"{m.zone}.{n}"
                t = self._fit(m, n)
                if m.name in shapes:
                    t = self._shaped(m, t, *shapes[m.name])
                self.tubes[zone].append(t)
        sk = self.rig.solve(_neutral())
        self._lengths(sk)

    def _scales(self):
        b, r, R = self.build, self.rest, self.ref
        g, H, H0 = b.girth, b.height, REF.height
        hh = b.head_h / REF.head_h
        fem = b.grown * (b.sex == "f")
        # Ребёнок тоньше взрослого: толщины не растут вслед за большой головой.
        lean = 0.8 + 0.2 * b.grown
        self.thick = hh * lean
        sw, hw = b.shoulders * H / (REF.shoulders * H0), b.hips * H / (REF.hips * H0)
        waist = {"m": 1.0, "f": 0.93}[b.sex]
        waist = 1 + (waist - 1) * b.grown

        def seg(a, c):
            return (r[a][2] - r[c][2]) / (R[a][2] - R[c][2])

        torso = seg("neck", "pelvis")
        y = self.thick * g
        self.scale = {
            "pelvis": v3(0.4 * self.thick * g + 0.6 * hw, y, torso),
            "spine": v3(waist * (0.5 * self.thick * g + 0.5 * min(sw, hw)), y * (0.5 + 0.5 * waist), torso),
            "chest": v3(0.4 * self.thick * g + 0.6 * sw, y, torso),
            "clav": v3(sw, y, hh),
            "neck": v3(hh, hh, seg("head", "neck")),
            "head": v3(hh, hh, hh),
        }
        limb = self.thick * (1 + (g - 1) * 0.8)
        slim = limb * (1 - 0.09 * fem)
        up = v3(slim, slim, seg("shoulder.r", "elbow.r"))
        fo = v3(slim, slim, seg("elbow.r", "wrist.r"))
        th = v3(limb, limb, seg("hip.r", "knee.r"))
        shin = v3(limb, limb, seg("knee.r", "ankle.r"))
        F = b.foot * H / (REF.foot * H0)
        foot = v3(F, F, H / H0)
        self.scale.update(scap=v3(sw, y, hh), blade=v3(sw, y, hh), arm=up, elb=v3(slim, slim, slim), fore=fo, wrist=v3(slim, slim, slim),
                          hip=v3(limb, limb, th[2]), thigh=th, kne=v3(limb, limb, limb), shin=shin, foot=foot, toe=foot)

    @property
    def skin(self):
        """Насколько кожа с жиром сглаживает рельеф: у сухого атлета ~1, у обычного человека ~2."""
        return self._skin(self.build)

    @staticmethod
    def _skin(b):
        return float(np.clip(3.2 - 1.0 * b.muscle * b.grown + 1.4 * b.fat, 1.3, 4.6))

    def _bulk(self, m, b=None):
        """Множитель толщины по виду ткани."""
        b = b or self.build
        if m.kind == FLESH:
            return (1 + 0.42 * (b.muscle - 1) if b.muscle > 1 else 0.80 + 0.20 * b.muscle) + 0.05 * b.fat
        if m.kind == SOFT:
            if m.name == "грудь":
                return b.grown * (0.86 + 0.3 * b.fat)
            if m.name == "живот":
                return 0.965 + 0.24 * b.fat
            return 0.95 + 0.2 * b.fat
        return 1.0

    def _fit(self, m, n):
        s = SIDES[n]
        flip = v3(s, 1, 1)
        at, u, r, frames = [], [], [], []
        for node in m.nodes:
            frame, q, ru, rv = node[:4]
            axis = v3(node[4] if len(node) > 4 else m.u)
            base = frame.partition(":")[0]
            sc = self.scale[base]
            j = _joint_of(frame, "r")
            d = (v3(q) - self.ref[j]) * sc
            # Толщина — по масштабу поперёк своей оси: ширина клетки за плечами, глубина за головой.
            du = float(np.linalg.norm(unit(axis) * sc))
            cross = v3(1, 1, 1) if abs(axis[2]) > 0.7 else (v3(0, 1, 0) if abs(axis[0]) > 0.7 else v3(1, 0, 0))
            dv = float(np.linalg.norm(cross * sc) / np.linalg.norm(cross))
            t = self._bulk(m)
            if base in ("head", "neck") and self.build.sex == "f":
                t *= 1 - 0.13 * self.build.grown
            at.append(d * flip)
            u.append(unit(axis) * flip)
            r.append((ru * du * t, rv * dv * t))
            frames.append(frame)
        k = m.k * self.skin * (0.6 + 0.4 * self.thick)
        return _Tube(m.name, n, tuple(frames), np.array(at), np.array(u), np.array(r), -k if m.carve else k, m.kind == FLESH, 0.0)

    def _shaped(self, m, t, at, r, k):
        """Объём готовой формы: узлы и толщины сняты с эталона, muscle и fat сдвигают их от нормы."""
        from .physique import base

        own = base(self.build)
        q = self._bulk(m) / self._bulk(m, own)
        g = 1 + (self.build.girth - 1) * (1.0 if m.zone == "trunk" else 0.8)
        soft = (self.skin / self._skin(own)) ** 0.35  # слияние само добавляет толщины: полный ход съел бы разницу в мышцах
        flip = v3(SIDES[t.side], 1, 1)
        return replace(t, at=at * flip * v3(g, g, 1), r=r * q * g, k=float(k * soft * (-1 if m.carve else 1)))

    @staticmethod
    def _nodes(t, F):
        P, U = np.empty_like(t.at), np.empty_like(t.u)
        for i, name in enumerate(t.frames):
            p, R = F(name, t.side)
            P[i], U[i] = p + R @ t.at[i], R @ t.u[i]
        return P, U

    def _lengths(self, sk):
        from .life import crossed

        F = Frames(sk)
        for z, ts in self.tubes.items():
            out = []
            for t in ts:
                P, _ = self._nodes(t, F)
                out.append(_Tube(t.name, t.side, t.frames, t.at, t.u, t.r, t.k, t.flesh, _span(P), crossed(t.frames, t.side) if t.flesh else ()))
            self.tubes[z] = out

    def activations(self, sk):
        """Напряжение каждой мышцы в позе, 0…1: {(имя, сторона): доля}."""
        if sk.life is None:
            return {}
        F = Frames(sk)
        return {(t.name, t.side): self._active(t, self._nodes(t, F)[0], sk) for z in ZONES for t in self.tubes[z] if t.flesh}

    def _active(self, t, P, sk):
        from .life import activation

        life = sk.life
        a = activation(life, t.cross, P, sk.p, (self.build.height / 176) ** 3 * (0.55 + 0.45 * self.build.muscle)) if life.torque else 0.0
        if t.name in GRIP:
            a = max(a, life.grip.get(t.side, 0.0))
        return float(1 - (1 - np.clip(a, 0, 1)) * (1 - life.tense))

    def row(self, t, F):
        """Объём в позе: строки (центр, ось ширины, полуоси) для ядра и радиус слияния."""
        life = F.sk.life
        P, U = self._nodes(t, F)
        r, k = t.r, t.k
        if t.flesh and len(P) > 2:
            # Сухожилие не тянется: всё укорочение забирает брюшко, а объём его постоянен.
            # Тянется мышца вдоль пути через сустав, а сокращается по прямой, как тетива.
            (path, chord), (path0, chord0) = _span(P), t.rest
            x = path / path0 if path > path0 else min(path / path0, chord / chord0)
            belly = max(1 - (1 - x) / BELLY, 0.3)
            q = float(np.clip(belly**-0.5, 0.8, 1.45))
            r = r.copy()
            r[1:-1] *= q
            if q > 1:  # напряжённое брюшко ещё круглее и подтягивается к началу
                r[1:-1, 1] *= 1 + ROUND * (q - 1)
                step = P[:-2] - P[1:-1]
                d = np.linalg.norm(step, axis=1, keepdims=True)
                P[1:-1] += step / np.maximum(d, 1e-6) * np.minimum((1 - x) * chord0 * 0.4, d * 0.4)
        if life is not None:
            P, r, k = self._alive(t, P, r, k, F.sk)
        return _curve(P, U, r), k

    def pose(self, sk: Skel):
        F = Frames(sk)
        zones = []
        for z in ZONES:
            rows, counts, ks = [], [], []
            for t in self.tubes[z]:
                row, k = self.row(t, F)
                rows.append(row)
                counts.append(len(row))
                ks.append(k)
            zones.append((np.vstack(rows), np.array(counts), np.array(ks), self._links(z, sk), self._cuts(z)))
        return Body(self, sk, _native.Flesh(zones))

    def _alive(self, t, P, r, k, sk):
        """Напряжённая мышца твёрже и выше, мягкое отстаёт от костей, грудная клетка дышит."""
        life, h = sk.life, self.thick
        P, r = P.copy(), r.copy()
        a = self._active(t, P, sk) if t.flesh else 0.0
        if a > 0 and len(P) > 2:
            fit = min(self.build.muscle, 1.4) * self.build.grown
            r[1:-1, 0] *= 1 + 0.06 * a * fit
            r[1:-1, 1] *= 1 + 0.20 * a * fit
            if k > 0:
                k = k * (1 - 0.34 * a)  # рельеф: борозды между твёрдыми мышцами глубже
        off = life.soft.get((t.name, t.side))
        if off is not None:
            w = np.ones(len(P)) if not t.flesh else np.sin(np.pi * np.linspace(0, 1, len(P)))
            if t.name == "живот":
                w = np.array([0.1, 1.0, 0.9, 0.4, 0.0])
            elif t.name == "грудь":  # основание приросло к рёбрам, дальше — всё свободнее
                w = np.array([0.12, 0.66, 1.0])
            rest = np.diff(P, axis=0)
            P += off * w[:, None] * (1 - 0.55 * a)
            if t.name == "грудь":  # объём постоянен: вытянулась — стала уже, сжалась — круглее
                q = np.linalg.norm(rest, axis=1).sum() / max(np.linalg.norm(np.diff(P, axis=0), axis=1).sum(), 1e-6)
                r[1:] *= float(np.clip(q, 0.7, 1.35)) ** 0.5
        b = life.breath * life.depth
        if b and t.side and t.frames[0].partition(":")[0] in ("chest", "spine", "pelvis", "clav"):
            for i, f in enumerate(t.frames):
                base = f.partition(":")[0]
                j = base if base in ("chest", "spine") else None
                if j is None:
                    continue
                q = t.at[i]
                front = float(np.clip(q[1] / (6 * h) + 0.35, 0, 1.4))
                # Рёбра идут вперёд-вверх и в стороны; живот — только вперёд, вслед за диафрагмой.
                rise = (0.10, 0.55, 0.42) if base == "chest" else (0.03, 0.62, 0.0)
                P[i] += sk.R[j] @ v3(np.sign(q[0]) * min(abs(q[0]) / (10 * h), 1) * rise[0], front * rise[1], front * rise[2]) * (b * h)
            if t.name in ("клетка", "живот"):
                r[1:] *= 1 + b * np.array([0.012, 0.03])
        return P, r, k

    def _links(self, zone, sk):
        kind, _, n = zone.partition(".")
        out = []
        for a, b, joint, off, r1, r2, k in SEAMS:
            if kind not in (a, b):
                continue
            for m in SIDES:
                if n and m != n:
                    continue
                other = b if kind == a else a
                other = other if other == "trunk" else f"{other}.{m}"
                J = f"{joint}.{m}"
                c = sk.p[J] + sk.R[_parent(J)] @ (v3(off) * v3(SIDES[m], 1, 1) * self.thick)
                q = self.thick * (1 + (self.build.girth - 1) * 0.8)
                if self.build.form and joint == "hip":  # у готовых форм таз полнее: стык нужен шире
                    r1, r2 = r1 + 3.5, r2 + 4.0
                out.append((ZONES.index(other), tuple(c), r1 * q, r2 * q, k * q))
        return out

    @staticmethod
    def _cuts(zone):
        kind, _, n = zone.partition(".")
        return [ZONES.index(f"leg.{'l' if n == 'r' else 'r'}")] if kind == "leg" else []


def _span(P):
    """Путь по узлам и прямая от начала до прикрепления."""
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()), float(np.linalg.norm(P[-1] - P[0]))


def _parent(j):
    from .rig import PARENT

    return PARENT[j]


def _neutral():
    from .rig import Pose

    return Pose()


def _curve(P, U, r, per=3):
    """Гладкая ось мышцы: Катмулл–Ром по узлам. Строки (центр, ось ширины, полуоси) для ядра."""
    C = np.hstack([P, U, r])
    n = len(C)
    if n < 3:
        return C
    E = np.vstack([2 * C[0] - C[1], C, 2 * C[-1] - C[-2]])
    t = np.arange(per)[:, None] / per
    a = [((2 * E[i]) + (E[i + 1] - E[i - 1]) * t + (2 * E[i - 1] - 5 * E[i] + 4 * E[i + 1] - E[i + 2]) * t**2
          + (3 * E[i] - E[i - 1] - 3 * E[i + 1] + E[i + 2]) * t**3) / 2 for i in range(1, n)]
    out = np.vstack([*a, C[-1:]])
    out[:, 6:] = np.maximum(out[:, 6:], 0.15)
    return out


@lru_cache(64)
def of(build: Build) -> Anatomy:
    return Anatomy(build)


def body_of(sk: Skel) -> "Body":
    """Плоть позы: считается один раз, дальше ею пользуются и кожа, и облегающая одежда."""
    got = sk.__dict__.get("_flesh")
    if got is None:
        got = sk.__dict__["_flesh"] = of(sk.build).pose(sk)
    return got


class Body:
    """Тело в позе: поле плоти и кожа зон (сетки считаются по требованию)."""

    def __init__(self, anatomy, sk, flesh):
        self.anatomy, self.sk, self.flesh = anatomy, sk, flesh
        self._skin = {}

    def skin(self, zone, detail=1.0):
        """Сетка кожи зоны: (вершины, нормали, вогнутость, треугольники). detail > 1 — мельче."""
        key = (zone, detail)
        if key not in self._skin:
            q = 0.5 + 0.5 * self.anatomy.thick
            h = CELL[zone.partition(".")[0]] * q / detail
            self._skin[key] = self.flesh.skin(ZONES.index(zone), h, OVERLAP)
        return self._skin[key]

    def field(self, zone, points):
        return self.flesh.field(ZONES.index(zone), np.atleast_2d(np.asarray(points, float)))

    def radius(self, zones, c, dirs, reach=40.0):
        """Полярный радиус тела из точки c по направлениям dirs: дальний выход по нескольким зонам
        (бёдра входят в обхват таза). Без стыков — рука в обхват груди не попадает."""
        o = np.tile(np.asarray(c, float), (len(dirs), 1))
        t = np.stack([self.flesh.exits(ZONES.index(z), o, np.asarray(dirs, float), reach, False) for z in zones])
        return np.max(np.where(np.isfinite(t), t, 0.0), axis=0)


# ------------------------------------------------------------------ мерки для одежды
_TH = np.linspace(0, 2 * np.pi, 32, endpoint=False)


def _ellipse(body, zones, c, u, v, share=1.0):
    """Обхват тела в плоскости (u, v): эллипс (центр, полуширина, полутолщина) по крайним точкам.
    share < 1 — ближе к средней линии выступов, чем к самому дальнему."""
    D = np.outer(np.cos(_TH), u) + np.outer(np.sin(_TH), v)
    r = body.radius(zones, c, D)
    if (r <= 0).mean() > 0.3:
        return None
    r = np.where(r > 0, r, np.median(r[r > 0]))
    x, y = r * np.cos(_TH), r * np.sin(_TH)
    cx, cy = (x.max() + x.min()) / 2, (y.max() + y.min()) / 2
    w, d = (x.max() - x.min()) / 2, (y.max() - y.min()) / 2
    # Площадь среза важнее крайних точек: эллипс по габариту раздувает угловатое сечение.
    area = 0.5 * float(np.sum(r * np.roll(r, -1)) * np.sin(_TH[1]))
    k = float(np.clip(np.sqrt(area / (np.pi * w * d)), 0.9, 1.04)) * share
    return np.asarray(c) + np.asarray(u) * cx + np.asarray(v) * cy, w * k, d * k


@lru_cache(64)
def measures(build: Build):
    """Мерки тела стоя: обхваты по высотам и долям костей, см. По ним body.rings строит сечения,
    на которых сидит одежда, — вещь облегает ту же плоть, что рисуется без неё.

    → {"torso": [(сустав, смещение центра, полуширина, полутолщина)…], "neck": […], "yoke": …,
       "arm.upper"/"arm.fore"/"leg.thigh"/"leg.shin": [(доля кости, (x, y) центра, полуширина, полутолщина)…]}"""
    from . import body as B

    A = of(build)
    sk = A.rig.solve(_neutral())
    body = A.pose(sk)
    hh, p = build.head_h, sk.p
    out = {}
    legs = ("leg.r", "leg.l")
    rows = []
    sx = p["shoulder.r"][0]
    for jn, z in B.TORSO_AT:
        c = p[jn] + v3(0, 0, z * hh)
        if (jn, z) == B.TORSO_AT[0]:  # промежность: среза торса тут уже нет, это низ брюк
            rows.append((jn, c - p[jn] + v3(0, -0.07 * hh, 0), 0.30 * hh * A.thick, 0.24 * hh * A.thick))
            continue
        zones = ("trunk", *legs) if jn == "pelvis" else ("trunk",)
        got = _ellipse(body, zones, c, X, Y)
        w = got[1]
        if jn == "chest" and z > 0.2:
            # Выше подмышек в срез попадает плечо, а стан кончается под рукой; скат держит кокетка.
            w = min(w, sx * np.interp(z, (0.36, 0.58, 0.74), (0.88, 0.80, 0.62)))
        rows.append((jn, got[0] - p[jn], w, got[2]))
    out["torso"] = rows
    rows = []
    for jn, z in B.NECK_AT:
        got = _ellipse(body, ("trunk",), p[jn] + v3(0, -0.02 * hh, z * hh), X, Y)
        w = min(got[1], 0.265 * hh)
        rows.append((jn, got[0] - p[jn], w, min(got[2], 0.28 * hh)))
    out["neck"] = rows
    for part, zone, tab, a, b in (("arm.upper", "arm.r", B.UPPER_AT, "shoulder.r", "elbow.r"), ("arm.fore", "arm.r", B.FORE_AT, "elbow.r", "wrist.r"),
                                  ("leg.thigh", "leg.r", B.THIGH_AT, "hip.r", "knee.r"), ("leg.shin", "leg.r", B.SHIN_AT, "knee.r", "ankle.r")):
        L = float(np.linalg.norm(p[b] - p[a]))
        rows = []
        for t, dome in tab:
            q = float(np.clip(t, 0.07 if part == "arm.upper" else 0.03, 0.985))
            c = p[a] + v3(0, 0, -q * L)
            u, v = X, Y
            if part == "arm.fore":  # ось ширины поворачивается от локтя (x) к запястью (ось большого пальца)
                w = q**1.5 * np.pi / 2
                u, v = v3(np.cos(w), np.sin(w), 0), v3(np.sin(w), -np.cos(w), 0)
            c0, ru, rv = _ellipse(body, (zone,), c, u, v)
            off = c0 - c
            rows.append((t, (float(off[0]), float(off[1])), ru * dome, rv * dome))
        out[part] = rows
    # Плечевой пояс: высота ската от шеи к плечу и глубина над ключицами.
    yoke = []
    for x in (0.0, 0.5, 1.0):
        q = v3(p["shoulder.r"][0] * x, p["shoulder.r"][1], p["shoulder.r"][2] - 0.10 * hh)
        up = body.radius(("trunk", "arm.r"), q, Z[None])[0]
        if x == 0:
            up = min(up, p["neck"][2] - 0.06 * hh - q[2])
        top = q[2] + up
        h = v3(q[0], q[1], top - 0.17 * hh)
        fb = body.radius(("trunk", "arm.r"), h, np.array([Y, -Y]))
        yoke.append((top, (fb[0] - fb[1]) / 2 + q[1], (fb[0] + fb[1]) / 2))
    out["yoke"] = yoke
    return out
