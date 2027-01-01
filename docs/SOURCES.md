# Откуда взяты данные

Движение, вес, тепло и цвет кожи в Curio опираются на открытые измерения живых людей. Здесь — что откуда и на каких условиях.

## Движение

- **Походка и действия** (`figure/data/gait.npz`, `figure/data/moves.npz`) собраны из записей CMU Graphics Lab Motion Capture Database, mocap.cs.cmu.edu. The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217. Данные можно свободно использовать, в том числе в коммерческих продуктах. BVH-версия — Bruce Hahne, cgspeed.com. Сборка: `python -m curio.tools.cmu_moves папка`.
- **Норма походки**, по которой выправлены колено и толчок задней ногой: Schwartz M. H., Rozumalski A., Trost J. P. The effect of walking speed on the gait of typically developing children. Journal of Biomechanics, 2008, 41(8).
- **Массы частей тела**: de Leva P. Adjustments to Zatsiorsky-Seluyanov's segment inertia parameters. Journal of Biomechanics, 1996, 29(9).
- **Волокна через всё тело**: Wilke J. et al. What is evidence-based about myofascial chains, 2016; Krause F. et al. Intermuscular force transmission along myofascial chains, 2016. Задняя поверхностная и косые линии подтверждены хорошо, боковая и спиральная — умеренно; передняя поверхностная — нет, поэтому её здесь нет.

## Грудь и одежда

- **Ткань груди** (`figure/life.py`): жёсткость 73,5 Н/м вверх от места покоя и 658 Н/м вниз, вязкость 1,83–2,07 Н·с/м. Cai Y., Chen L., Yu W. et al. A piecewise mass-spring-damper model of the human breast. Journal of Biomechanics, 2018, doi:10.1016/j.jbiomech.2017.11.027.
- **Проверка хода**: Scurr J., White J., Hedger W. (University of Portsmouth), 2010–2011 — полный ход без опоры 4,2 ± 1,0 см при ходьбе и 15,2 ± 4,2 см на бегу, около половины по вертикали. Размах 18–28 мм при ходьбе 4–6 км/ч — из работы Vertical Breast Displacement in Asian Women During Exercise.
- **Опора одежды**: спортивный бюстгальтер на бегу 10 км/ч снижает вертикальный ход на 56% против голой груди и на 43% против обычного (PubMed 32891811); разброс по многим моделям — 36–74% (Ergonomics, 2020, doi:10.1080/00140139.2020.1829090).
- **Нейросети для мягких тканей** (SoftSMPL, DMPL) не взяты: они привязаны к сетке SMPL, а её лицензия запрещает и коммерческое использование, и распространение.

## Тепло

- **Регуляция тепла** (`figure/climate.py`): сигналы сосудов, пота и дрожи и доли по участкам — из модели JOS-3. Takahashi Y. et al. Thermoregulation model JOS-3 with new open source code. Energy and Buildings, 2021, 231, 110575. Код JOS-3 — © 2020 Yoshito Takahashi, лицензия MIT (текст ниже). Теплоотдача кожи — Ichihara et al., 1997, по той же модели.
- **Красный нос на морозе**: холодовая вазодилатация лица, European Journal of Applied Physiology, 2006, doi:10.1007/s00421-005-0115-3.

## Кожа и свет

- **Поглощение и рассеяние**: Jacques S. L. Skin Optics, omlc.org, 1998. Гемоглобин — Prahl S., omlc.org/spectra/hemoglobin.
- **Выход света из кожи**: Farrell T. J., Patterson M. S., Wilson B. A diffusion theory model of spatially resolved, steady-state diffuse reflectance. Medical Physics, 1992.
- **Рассеяние под поверхностью**: d'Eon E., Luebke D. Advanced Techniques for Realistic Real-Time Skin Rendering, GPU Gems 3, глава 14. Поправка на кривизну — Penner E., SIGGRAPH 2010.
- **Тона кожи**: Monk Skin Tone Scale, Ellis Monk и Google, лицензия CC BY 4.0, skintone.google.
- **Красная кромка тени при прямом свете**: Futschik D. et al. (Google Research) Controllable Light Diffusion for Portraits, CVPR 2023.
- **Кожа едет по кости**: Lahkar B. K. et al., 2021 (бедро — до 18 мм, голень — до 8 мм).
- **Функции сложения цветов**: Wyman C., Sloan P.-P., Shirley P. Simple Analytic Approximations to the CIE XYZ Color Matching Functions. JCGT, 2013.

## Форма тела и привлекательность

**Форма.** Сетка, морфы и веса костей [MakeHuman](https://github.com/makehumancommunity/makehuman) — CC0 (`LICENSE.ASSETS.md`), взяты только взрослые. Под них `tools/fit_bodies.py` подгоняет мышцы Curio; самой сетки в движке нет. Код MakeHuman под AGPL не используется. Эталон стоит с разведёнными руками и поднятыми ключицами, поэтому перед подгонкой плечи опускаются: верх плеча — около 0,82 роста (Drillis, Contini, 1966).

**Куда целимся.** Опыты, где люди оценивали тела или сами лепили идеал:

| Что | Значение | Источник |
| --- | --- | --- |
| Женщина: талия/бёдра, талия/грудь | 0,70–0,73 и 0,67–0,69 | [Crossley и др., 2012](https://doi.org/10.1371/journal.pone.0050601) |
| Женщина: ИМТ | среднее пиков прежних работ 20,15; линейно вниз до 19 | [Wang и др., 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4556148) |
| Мужчина: ИМТ, талия/грудь, талия/бёдра | 24,5–25,9; 0,74–0,77; 0,86–0,87 | Crossley и др., 2012 |
| Мужчина: жир, плечи/талия | 13–14 %; от 1,57, дальше почти не растёт | Xia и др., 2025, Personality and Individual Differences |
| Мужчина: видимая сила | объясняет больше 70 % оценки | [Sell и др., 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5745404) |
| Длина ног | на 0,3–0,5 σ больше средней | [Versluys и др., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5990728) |
| Поясничный прогиб | около 45° | [Lewis и др., 2015](https://www.sciencedirect.com/science/article/abs/pii/S1090513815000185) |
| Ровный тон кожи | r > 0,40 с привлекательностью | [Matts, Fink и др., 2007](https://pubmed.ncbi.nlm.nih.gov/17719127/) |

**Где источники спорят.** Sell: чем сильнее мужчина выглядит, тем лучше, потолка нет. Xia: решает жир, а ширина плеч после 1,57 почти ничего не даёт. Ранг 10 удовлетворяет обоим: сухой, плечи шире порога, руки и грудь развиты, но без культуристской массы. Singh считал главным отношение талии к бёдрам, Wang показал, что полнота объясняет в несколько раз больше.

**Чего эти работы не говорят.** Участники в основном молодые, часть выборок — студенты одного вуза. Это средний вкус, а не закон. В опытах женский идеал худее здоровой нормы (ИМТ 18,8); в Curio он сдвинут внутрь неё.

**Жир** на глаз не меряется: `physique.measures` считает его по обхватам формулой ВМС США (Hodgdon, Beckett, 1984), погрешность 3–4 %.

## Где модель, а где глаз художника

По данным посчитаны: ход суставов, массы и моменты, температура кожи, цвет от меланина и крови, ширина красной кромки, вес и ткань груди. Подобраны на глаз: масса груди по телосложению, туже ли она отходит вперёд, доли опоры у майки и футболки, сила натяжения волокон, частоты мышечных приводов, насколько круглее напряжённая мышца, пороги мурашек и дрожи, румянец щёк и пальцев, рисунок вен.
- Ранги тела: обхваты — из работ выше, а веса и «терпимость» в `physique.appeal` подобраны так, чтобы обычное тело получало около 4, идеал — около 10. Это наша сводка, а не опубликованная формула.
- Рельеф `relief.py` (перемычки пресса, складки, ямки, волоски): места — по анатомии, глубина — на глаз.

## Лицензия JOS-3

```
MIT License

Copyright (c) 2020 Yoshito Takahashi

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
