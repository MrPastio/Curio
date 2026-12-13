# Curio — движок рисованной анимации

Curio — движок 2D-анимации, которая выглядит нарисованной от руки: кисть и тушь с нажимом, свет как нарисованные тени, гравюра, объёмные персонажи с одеждой, синтез звука, рендер в несколько процессов и сборка фильма из сцен. Каждый кадр — функция времени `t → картинка`.

Сцены пишутся на Python. Ядро на Rust рассчитывает мазки, холст cairo, камеру, краску, свет, постобработку и проверку ролика. Для персонажей ядро рассчитывает позу скелета, положение локтей и коленей, сгибание пальцев и хват предметов. Оно строит промежуточные сечения, вычисляет нормали и растеризует поверхности. Для одежды оно определяет глубину контакта с телом, ограничивает растяжение ткани и рассчитывает трение. Выкройки, история поз и порядок взаимодействия слоёв задаются в Python. Для звука на Rust реализованы K-фильтр, расчёт энергии по блокам, ограничение пиков, свёртка и спектральный поток для поиска ударов.

## Устройство

```
crates/curio      ядро (Rust): rng, img, geometry, rig, hand, fabric, audio, raster, ink, leaf, warp, paint, post, qc
crates/curio-py   модуль curio._native для Python (PyO3, abi3 — один файл на Python 3.10+)
crates/curio-cli  команда curio
*.py, figure/     API для сцен: brush, paint, cel, engrave, post, render, film, audio, фигуры
```

Ядро повторяет вычисления NumPy и OpenCV, на которые опирались сцены, поэтому готовые кадры не меняются:
- генератор случайных чисел — тот же, что `numpy.random.default_rng` (PCG64, `random`, `uniform`, `integers`, `standard_normal`), до бита;
- `warpAffine`, `remap`, `resize`, Собель, линии, маски cairo — до бита с эталонными ядрами OpenCV;
- размытие по Гауссу — расхождение не больше 2·10⁻⁶ (меньше 1/1000 уровня яркости); с длинным ядром оно идёт через БПФ и в десятки раз быстрее;
- постобработка и бумага совпадают с вычислениями NumPy во float32, включая правила приведения типов.

Потоки: тяжёлые вызовы делятся на потоки внутри вызова, без постоянного пула, поэтому рендер через `fork` безопасен. Число потоков — `CURIO_THREADS` (по умолчанию по числу ядер); рендер в несколько процессов сам ставит по одному потоку на процесс.

## Установка

Нужны:
- Rust 1.88+ и системная библиотека cairo с заголовками (`libcairo2-dev` в Debian/Ubuntu, `cairo-devel` в Fedora);
- Python 3.10+, `numpy`, `cairocffi`, `Pillow`; для фигур — `shapely` 2 и `opencv-python`; для звука и сборки фильма — `opencv-python`;
- `ffmpeg` в `PATH` — для видео.

```sh
git clone https://github.com/MrPastio/Curio curio
pip install numpy cairocffi Pillow shapely opencv-python
cd curio && ./build.sh          # собирает curio._native (_native.abi3.so рядом с .py)
cargo build --release -p curio-cli   # команда curio: target/release/curio
```

`./build.sh` берёт 4 процесса компилятора (`CURIO_JOBS`, чтобы поменять). После изменений в `crates/` модуль надо пересобрать: рендер учитывает `_native*.so` в ключе кэша кадров и пересчитает их сам.

Папка, в которой лежит `curio`, должна быть в `sys.path` (или положи ссылку `curio` в корень своего проекта).

## Лицензия

Код — MIT (`LICENSE`). Шрифты в `fonts/` — SIL Open Font License 1.1, авторы и текст лицензии — в `fonts/OFL.txt`.

## Быстрый старт: холст Cairo

```python
from curio.brush import Leaf, grad
from curio.render import render

def frame(t):
    sheet = Leaf()
    sheet.shape("M0 0 H1920 V1080 H0Z", grad(0, 0, 0, 1080, "070d23", "7791b6"))
    with sheet.at(960 + t * 40, 540, 2, 0.1):
        sheet.glow(0, 0, 130, 130, "c5e8ff", 0.6)
        sheet.ink("M-60 12 Q0 -30 60 12", "dcefff", 4)
    return sheet.px[:, :, :3].copy()

render(frame, "render/проба.mp4", dur=4)
```

- `Leaf(w, h)` — прозрачный лист, `Leaf(base=...)` — копия готового. `px` — BGRA uint8 с предумноженной альфой.
- `at(x, y, z, r, sy)` — начало, масштаб и поворот (радианы); `clip(контур)` ограничивает область. Кисти принимают пути из `curio.ink` или списки точек. `grad` принимает цвета RRGGBB / RRGGBBAA и пары (позиция, цвет).
- `stamp(лист, x, y, a)` переносит кэшированный рисунок; `over(фон, передний_план)` соединяет два `px`; `pan(px, x, y, z, angle, size)` ставит камеру.

## Модули

**Рисунок**
- `ink` — кривые: `bez`, `svg` (M C S Q L H V Z), `stroke_poly` — линия с нажимом (`tin`/`tout`, `wmin`, `prof`), `boil` — линия, которая слегка «кипит» от рисунка к рисунку.
- `cel` — `Cel`: операции листа проигрываются дважды, «на свету» и «в темноте», и смешиваются по маске света — так свет ползёт по рисунку. Материал `Mat(lit, shade, dark, line, line_dark)`; операции `fill`, `shade`, `tone`, `glow`, `line`, `strokes`, `dots`, `stamp`. Фактура кисти — `Cel(anchor=…, shade_tex=('stroke', 0.35), line_tex=('dry', 0.4))`, виды в `paint.BRUSHES`.
- `paint` — `Painter(W, H, Cam(x, y, zoom), res)`: растеризация cairo → numpy, мировые координаты.
- `brush` — быстрый холст cairo со стеком `at()` (см. выше).
- `engrave` — гравюра (линогравюра / ксилография): тон → ширина резаной линии. `Tone`, `Plate.hatch(cover, tone, flow, pitch, at=…)` с полями штриха `lines`, `wave`, `rings`, `rays`, `bend`; `print_sheet` — оттиск с бумагой и цветными досками. Правила анимации без ряби — в начале файла.
- `core` — время и шум: `ramp`, `keys`, `wobble`, `fbm`, `tile_noise`; слои `layer`/`over`/`flatten`, `blur`.
- `fx` — `Snow`, `breath` (пар изо рта), `stars`.
- `post` — `grade`, `bloom`, `vignette`, `grain`, `finish` (бумага и водяной знак), `to_bgr8`, `text_mask`. Свои шрифты — папка `fonts` проекта или `CURIO_FONTS`.

**Движение**
- `walk` — плоская походка: `Walk(step=60).side(фаза, ±1)` даёт суставы ноги и руки, `print_at(i)` — след.
- `arm` — рука из двух звеньев: `wrist_at(…)` ставит точку кисти на предмет, `Arm.reach(плечо, запястье, l1, l2, bend)`, `axes()` — оси звеньев для `Leaf.at`.

**Фигуры (`curio.figure`)** — персонажи как объём: поворот, посадка, хват и одежда держатся с любого ракурса.

```python
from curio.figure import body as B, cloth as C, head as HD, hand as HN, look, rig as RG, scene
from curio.figure.geom import orbit

baba = B.Figure(RG.OLD_WOMAN, look.SKIN_OLD, "baba",
                head=HD.HeadStyle(look.SKIN_OLD, look.HAIR_GREY, "bun", age=0.9),
                garments=[C.Top("sweater", C.KNIT_GREEN, rib=True), C.Skirt("skirt", C.SKIRT_PLUM),
                          C.Kerchief("k", C.SCARF_RED), C.Shoes("v", C.FELT, kind="valenki")])
pose = RG.stand(baba.rig, at=(0, 0), heading=-90)
w, R = baba.hands["r"].palm_on(точка, нормаль, куда_пальцы)
pose.reach["r"] = RG.Reach(tuple(w), R, follow=1)
g = baba.hands["r"].grasp(HN.flat(), w, R, предмет.sdf)
sk = baba.solve(pose)
scene.draw(leaf, baba.surfaces(sk, {"r": g}) + предмет.surfaces(), orbit((0, 0, 100), 330, 15, 4), свет)
```

- `rig` — скелет и пропорции (`MAN`, `WOMAN`, `TEEN`, `GIRL`, `OLD_WOMAN`, `OLD_MAN`), FK с пределами суставов, IK: `Reach` (запястье в точку), `Plant` (стопа на пол), взгляд; `stand`, `sit`, `mix_pose`. Недостижимое не ломает позу, а пишет заметку в `sk.notes`.
- `body` — анатомия таблицами колец в системах суставов; одни и те же кольца у тела и одежды, поэтому рукав сидит по руке в любой позе.
- `hand` — кисть по фалангам; хваты `relaxed`, `fist`, `point`, `fan`, `cup`, `pinch`, `curl(c)`, `mix_grip`; `grasp(sdf)` сгибает каждый сустав до касания предмета.
- `head` — `HeadStyle`: череп, нос, уши, волосы (`short`, `bun`), черты лица по 3D-точкам, моргание, улыбка, возраст.
- `cloth` — `Top` (свитер, куртка, пуховик, кожух, жилет; воротники, молния, манжеты), `Pants`, `Skirt`, `Apron`, `Belt`, `Kerchief`, `Hat`, `Shoes`. Складки — из углов суставов, слои — `layer`.
- `props` — `Bundle`, `Bench`, `Cup`; у каждого `surfaces()` и `sdf(P)`.
- `gait` — походка 3D-фигуры: `walk(rig, t, start, heading, Gait())`, проход по пути `go(rig, точки, t0, g)`, разворот `turn(…)`; пресеты `BRISK`, `TIRED`, `OLD`.
- `check` — `Checker`: IK, пропорции, пальцы в предмете, стопа под полом, скольжение, рывки. Ошибки останавливают сборку до рендера.
- `volume`, `visible`, `raster`, `look`, `scene` — рисунок объёма: сечения → треугольники, видимость и терминатор по растру глубины, заливка, своя и контактная тень, контур тушью с нажимом, контровой свет.
- Демо: `python -m curio.figure.demo` (`--check` — только проверки поз, `--still t кадр.png` — один кадр); походка — `python -m curio.figure.walkreel`.

**Звук (`curio.audio`)** — синтез без записей и проверка без прослушивания.

```python
from curio import audio as A
tr = A.Track(20)
tr.bed(A.wind(20, level=[(0, .6), (5, 1), (20, .4)], seed=3))
for t in A.contacts(foot_height, 0, 6):
    tr.put(t, A.snow_step(seed=int(t * 100)), pan=-.3)
render(frame, "render/сцена.mp4", dur=20, audio=tr.master(-18))
```

Сигналы `band`, `noise`, `tone`, огибающие `env`/`hit`/`adsr`, `grains`; фильтры через FFT, `room` (реверберация), `saturate`; готовые `wind`, `snow_step`, `breath`. `master(-18)` — громкость по EBU R128 и ограничитель пиков. `contacts` — моменты касаний по анимации. Проверка: `python -m curio.audio check ролик.mp4 --events 0.58,1.16 --spec спектр.png`; заменить звук: `python -m curio.audio mux ролик.mp4 звук.wav выход.mp4`.

**Вывод**
- `render` — `render(frame, "путь.mp4", dur=…, audio=…)`: процессов столько, сколько влезает в память (не больше `CURIO_WORKERS`, по умолчанию 6, и `CURIO_MEM_GB`, по умолчанию 14); докачка готовых кадров, пока не поменялся код; атомарная запись. При сокращении сцены в MP4 попадает только запрошенный отрезок, остальные кадры остаются в кэше. Ещё `still`, `encode_mp4`.
- `film` — сборка фильма из сцен: `python -m curio.film фильм.mp4 a.mp4 b.mp4[:начало:конец] --fade 0.75` или `assemble([...], out)`. Общий размер, частота и громкость, наплывы, главы, лист кадров. `with_subtitles(…)` — дорожка субтитров.
- `qc` — проверка ролика на рябь: `curio qc ролик.mp4 --heat карта.png [--static x0,y0,x1,y1] [--max-static 0.01]` (или `python -m curio.qc` с теми же ключами). Меряет, какая доля кадра меняется, где пиксели дрожат «туда-обратно», что идёт на двойках; карта: синее — меняется, красное — дрожит. Видео декодирует `ffmpeg`, папки кадров PNG (8 и 16 бит) читаются без него. Для `--max-static` нужны минимум два кадра, предел от 0 до 1 и хотя бы одна рамка. Каждая рамка должна захватывать пиксели после масштабирования. Код выхода 1 — провал по `--max-static`, 2 — ошибка.

## Приёмы

- Рисунок на двойках: `sheet = int(t * 12)`, время рисунка `sheet / 12`; камера и эффекты — на 24 к/с. Гравюру и тонкие линии в движении держать на единицах.
- Шум в маске света — по мировым координатам, а не бесшовный тайл: у тайла видны швы.
- `tone(…, lit, dark)` и `glow` рисуют только на свету; свет, который есть и в тёмном проходе, задавать цветом для обоих проходов.
- После рендера прогонять `curio.qc`: неподвижное должно быть чёрным на карте, красного почти нет.

## Проверки

Ядро и привязки:

```sh
cargo test --release -p curio
```

Python API — из папки, где лежит `curio` (после `./build.sh`):

```sh
python -m unittest discover -s curio/tests -t .
```
