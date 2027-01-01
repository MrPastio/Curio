# Curio

Движок 2D-анимации, которая выглядит нарисованной от руки. Сцены пишутся на Python, тяжёлые вычисления делает ядро на Rust.

*A 2D animation engine with a hand-drawn look: ink and brush strokes, posed characters with clothing, synthesized sound. Scenes are written in Python, the core is in Rust. Documentation is in Russian.*

![Походка персонажей, отрендеренная в Curio](docs/walk.webp)

Каждый кадр в Curio — это функция времени: на входе секунда, на выходе картинка. Поэтому любой кадр можно пересчитать отдельно, а ролик рендерится в несколько процессов и продолжается с места остановки.

## Что умеет

- **Рисунок.** Тушь и кисть с нажимом, фактура мазка, свет как нарисованные тени, гравюра.
- **Персонажи.** Объёмные фигуры: скелет, мышцы, кожа, пальцы, одежда. Их можно повернуть, посадить, заставить идти, прыгнуть или взять предмет в руки. Ходьба и действия взяты из записей живых людей, поверх них считается физика: масса каждой части тела, перенос веса, мышцы и волокна, которые тянут соседние части. До рендера движок сам ищет ошибки позы: пальцы внутри предмета, стопу под полом, рывки.
- **Живая кожа.** В сцене задаётся температура: на морозе кожа бледнеет, нос краснеет, появляются мурашки, дрожь и пар изо рта, в жару — румянец и пот. Цвет считается по спектру меланина и крови.
- **Звук.** Ветер, шаги и дыхание синтезируются без записей и ставятся по движению в кадре.
- **Фильм.** Сборка из сцен с наплывами, главами и субтитрами, проверка готового ролика на рябь.

## Установка

Готовая сборка для Linux x86_64 лежит в [релизах](https://github.com/MrPastio/Curio/releases). Для сборки из исходников нужны:

- Rust 1.88 или новее и cairo с заголовками (`cairo-devel` в Fedora, `libcairo2-dev` в Debian и Ubuntu);
- Python 3.10 или новее;
- `ffmpeg` в `PATH`.

```sh
git clone https://github.com/MrPastio/Curio curio
pip install numpy cairocffi Pillow shapely opencv-python
cd curio && ./build.sh
```

`build.sh` собирает модуль `curio._native` и кладёт его рядом с файлами Python. После изменений в `crates/` его нужно запустить снова. Папка, в которой лежит `curio`, должна быть в `sys.path`.

Команда `curio` для проверки роликов собирается отдельно: `cargo build --release -p curio-cli`.

## Первый ролик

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

Готовую сцену с персонажами можно посмотреть так: `python -m curio.figure.walkreel`. Её начало показано вверху страницы. Физику, погоду и кожу показывает `python -m curio.figure.livereel`.

Все модули, параметры и приёмы описаны в [docs/API.md](docs/API.md).

## Устройство

```
crates/curio      ядро на Rust: рисунок, скелет, ткань, свет, звук, проверка ролика
crates/reflex     живое тело: физика, мышцы и рефлексы вместо ключевых поз (docs/REFLEX.md)
crates/reflex-web то же в браузере, через WebAssembly
crates/curio-py   модуль curio._native для Python (PyO3)
crates/curio-cli  команда curio
*.py, figure/     API для сцен
tools/            сборка библиотеки движений из записей
tests/            проверки Python API
```

## Проверки

```sh
cargo test --release -p curio -p reflex                # ядро и рефлексы
python -m unittest discover -s curio/tests -t .        # API, из папки, где лежит curio
```

## Лицензия

Код под лицензией MIT. Источники данных о движении, тепле и коже и их условия — в [docs/SOURCES.md](docs/SOURCES.md). Шрифты в `fonts/` под SIL Open Font License 1.1, авторы указаны в `fonts/OFL.txt`.
