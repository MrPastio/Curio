"""Проверки движка curio. Запуск из папки, где лежит curio:

    python -m unittest curio.tests.test_curio
"""
import math
import os
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import cv2
import cairocffi as cairo

import wave

from curio import core, ink, qc, render, film
from curio import engrave as E


def full_raster(polys, res, W, H, soft=0.0, even_odd=False):
    """Прежний растр во весь кадр — эталон для быстрого растра по рамке."""
    surf = cairo.ImageSurface(cairo.FORMAT_A8, W, H)
    cr = cairo.Context(surf)
    cr.set_antialias(cairo.ANTIALIAS_GOOD)
    cr.set_fill_rule(cairo.FILL_RULE_EVEN_ODD if even_odd else cairo.FILL_RULE_WINDING)
    cr.scale(res, res)
    for p in polys:
        p = np.asarray(p, np.float64)
        if len(p) < 3:
            continue
        cr.move_to(*p[0])
        for q in p[1:]:
            cr.line_to(*q)
        cr.close_path()
    cr.fill()
    surf.flush()
    a = np.frombuffer(surf.get_data(), np.uint8).reshape(H, surf.get_stride())[:, :W].astype(np.float32) / 255.
    return core.blur(a, soft * res) if soft > 0 else a


class Core(unittest.TestCase):
    def test_keys_and_ramp(self):
        self.assertEqual(core.keys(-1, [(0, 2.0), (1, 4.0)]), 2.0)
        self.assertEqual(core.keys(5, [(0, 2.0), (1, 4.0)]), 4.0)
        self.assertAlmostEqual(core.keys(0.5, [(0, 2.0), (1, 4.0)]), 3.0)
        self.assertEqual(core.ramp(0.0, 1, 2), 0.0)
        self.assertEqual(core.ramp(3.0, 1, 2), 1.0)

    def test_svg(self):
        (p,) = ink.svg('M0 0 L10 0 L10 10 Z')
        self.assertTrue(np.allclose(p[0], (0, 0)))
        self.assertTrue(np.allclose(p[-1], (0, 0)))
        self.assertAlmostEqual(p[:, 0].max(), 10.0)
        q = ink.bez([(0, 0), (0, 10), (10, 10), (10, 0)])
        self.assertTrue(np.allclose(q[0], (0, 0)) and np.allclose(q[-1], (10, 0)))


class Engrave(unittest.TestCase):
    def test_raster_matches_full_frame(self):
        rs = np.random.default_rng(3)
        W, H, res = 480, 270, 0.25
        cases = [
            ([core.ellipse(960, 540, 300, 200)], 0.0, False),
            ([core.ellipse(960, 540, 300, 200)], 12.0, False),
            ([core.ellipse(30, 40, 200, 120)], 25.0, False),                    # упирается в край кадра
            ([core.ellipse(900, 500, 400, 300), core.ellipse(900, 500, 150, 100)], 3.0, True),   # дырка
            ([rs.uniform(-200, 2100, (7, 2))], 6.0, False),                     # больше кадра
            ([core.ellipse(5000, 5000, 10, 10)], 4.0, False),                   # за кадром
            ([], 0.0, False),
        ]
        for polys, soft, eo in cases:
            a = E.raster(polys, res, W, H, soft, eo)
            b = full_raster(polys, res, W, H, soft, eo) if polys else np.zeros((H, W), np.float32)
            np.testing.assert_array_equal(a, b)

    def test_hatch_is_glued_to_object(self):
        """Штрих приклеен к предмету: сдвиг at на целое число пикселей сдвигает нарезку ровно на столько же —
        линии, их разрывы и дрожь руки едут вместе с предметом, а не стоят в мире под ним."""
        res = 0.25
        P0 = E.Plate(res, seed=5)
        P1 = E.Plate(res, seed=5)
        T = np.full((P0.H, P0.W), 0.55, np.float32)
        cover = np.ones((P0.H, P0.W), np.float32)
        P0.hatch(cover, T, E.wave(0.2, 4, 90), 8.0, seed=3)
        P1.hatch(cover, T, E.wave(0.2, 4, 90), 8.0, seed=3, at=(40.0, 20.0))     # 10 и 5 пикселей
        np.testing.assert_allclose(P1.ink[20:-20, 20:-20], P0.ink[15:-25, 10:-30], atol=1e-5)

    def test_plate_is_deterministic(self):
        def cut():
            P = E.Plate(0.25, seed=2)
            T = np.linspace(0, 1, P.W, dtype=np.float32)[None].repeat(P.H, 0)
            P.hatch(np.ones_like(T), T, E.rings(960, 540), 9.0, seed=1)
            return E.print_sheet(P.ink, [(np.ones_like(T), '#D9A15A', (2, 1))], 0.25, seed=4)
        np.testing.assert_array_equal(cut(), cut())


class Ripple(unittest.TestCase):
    def test_png_matches_arrays(self):
        for dtype in (np.uint8, np.uint16):
            with tempfile.TemporaryDirectory() as d:
                rng = np.random.default_rng(42)
                frames = rng.integers(0, np.iinfo(dtype).max, (3, 32, 48, 4), dtype=dtype)
                for i, frame in enumerate(frames):
                    self.assertTrue(cv2.imwrite(os.path.join(d, f'{i}.png'), frame))
                with open(os.path.join(d, '3.part.png'), 'wb') as f:
                    f.write(b'partial')
                disk, memory = qc.ripple(d), qc.ripple(frames)
                self.assertEqual(disk.stat(), memory.stat())
                np.testing.assert_array_equal(disk.heat(), memory.heat())

    def test_stream_range(self):
        def frames():
            buf = np.zeros((16, 16), np.uint8)
            yield buf
            buf.fill(255)
            yield buf
            self.fail('лишний кадр')
        r = qc.ripple(frames(), stop=2 / 24, static=[(0, 0, 8, 8)])
        self.assertEqual(r.stat()['static'][0]['worst'], 1.0)

    def test_invalid_zones_and_frames(self):
        a = np.zeros((16, 16), np.uint8)
        for zone in ([(20, 20, 24, 24)], [(4, 4, 4, 6)], a, np.empty((0, 0))):
            with self.assertRaises(ValueError):
                qc.ripple([a, a], static=zone)
        for shape in ((0, 16), (16, 16, 0)):
            with self.assertRaises(ValueError):
                qc.ripple([np.empty(shape)])
        for scale in (0, -1, float('nan')):
            with self.assertRaises(ValueError):
                qc.ripple([a], scale=scale)


    @staticmethod
    def lines_img(shift=0.0, W=200, H=120):
        x = np.arange(W, dtype=np.float32)[None] + shift
        return np.repeat((0.5 + 0.5 * np.sin(x * 2 * math.pi / 5)), H, 0).astype(np.float32)

    def test_still_is_clean(self):
        r = qc.ripple([self.lines_img()] * 10, fps=24)
        s = r.stat()
        self.assertEqual(s['change_max'], 0.0)
        self.assertEqual(s['flicker_max'], 0.0)
        self.assertEqual(s['still_share'], 1.0)

    def test_jitter_is_flicker(self):
        seq = [self.lines_img(0.8 * (i % 2)) for i in range(10)]
        s = qc.ripple(seq).stat()
        self.assertEqual(s['cuts'], [])           # дрожь во весь кадр — не склейка
        self.assertGreater(s['flicker_mean'], 0.3)

    def test_motion_is_not_flicker(self):
        seq = []
        for i in range(12):
            a = np.zeros((120, 200), np.float32)
            a[40:80, 20 + 8 * i:60 + 8 * i] = 1.0
            seq.append(a)
        s = qc.ripple(seq).stat()
        self.assertGreater(s['change_mean'], 0.01)
        self.assertEqual(s['flicker_max'], 0.0)

    def test_static_zone_and_cuts(self):
        seq = [self.lines_img() for _ in range(6)]
        seq[3] = seq[3].copy()
        seq[3][:20, :50] = 0          # в зоне что-то мигнуло
        seq.append(np.linspace(0, 1, 200, dtype=np.float32)[None].repeat(120, 0))   # склейка: другой план
        r = qc.ripple(seq, static=[(0, 0, 100, 40)])
        s = r.stat()
        self.assertEqual(s['cuts'], [5])
        self.assertGreater(s['static'][0]['worst'], 0.1)
        self.assertEqual(r.heat().shape, (120, 200, 3))

    def test_twos(self):
        seq = [self.lines_img(3 * (i // 2)) for i in range(12)]
        self.assertGreater(qc.ripple(seq).held, 0.3)


def tiny(t):
    a = np.zeros((36, 64, 3), np.uint8)
    cv2.circle(a, (int(10 + 100 * t), 18), 6, (255, 255, 255), -1)
    return a


class Render(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='curio-test-')

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_frames_and_resume(self):
        out = os.path.join(self.d, 'clip.mp4')
        fd = render.render(tiny, out, dur=0.5, encode=False, workers=2, quiet=True, key='v1')
        names = sorted(f for f in os.listdir(fd) if f.endswith('.png'))
        self.assertEqual(len(names), 12)
        self.assertFalse(any('.part' in f for f in os.listdir(fd)))
        img = cv2.imread(os.path.join(fd, names[6]))
        np.testing.assert_array_equal(img, tiny(6 / 24))
        mt = {f: os.stat(os.path.join(fd, f)).st_mtime_ns for f in names}
        time.sleep(0.02)
        render.render(tiny, out, dur=0.5, encode=False, workers=2, quiet=True, key='v1')   # всё готово
        self.assertEqual(mt, {f: os.stat(os.path.join(fd, f)).st_mtime_ns for f in names})
        extra = os.path.join(fd, 'cover.png')
        shutil.copyfile(os.path.join(fd, names[0]), extra)
        render.render(tiny, out, dur=0.5, encode=False, workers=2, quiet=True, key='v2')
        self.assertTrue(os.path.isfile(extra))   # новая версия
        self.assertNotEqual(mt, {f: os.stat(os.path.join(fd, f)).st_mtime_ns for f in names})

    def test_old_shot_object(self):
        class Shot:                       # старый вид сцены: frame(t, res) → float RGB, поле dur
            dur = 0.25

            def frame(self, t, res):
                return np.full((int(20 * res), int(30 * res), 3), t, np.float32)
        fd = render.render(Shot(), os.path.join(self.d, 'old.mp4'), res=2.0, encode=False, workers=2, quiet=True)
        img = cv2.imread(os.path.join(fd, '00003.png'))
        self.assertEqual(img.shape, (40, 60, 3))
        self.assertLessEqual(abs(int(img[5, 5, 0]) - round(3 / 24 * 255)), 1)

    def test_float_frames(self):
        a = render.as_bgr8(np.ones((4, 5, 3), np.float32) * (1.0, 0.0, 0.0))
        self.assertEqual(a.dtype, np.uint8)
        self.assertTrue((a[..., 2] >= 254).all() and (a[..., 0] <= 1).all())    # RGB → BGR (с дизерингом)

    def test_workers_follow_memory(self):
        self.assertEqual(render.pick_workers(2 * 2 ** 30, budget=4 * 2 ** 30), 1)
        self.assertLessEqual(render.pick_workers(1 * 2 ** 30, budget=100 * 2 ** 30), 6)

    def test_code_key_changes_with_code(self):
        k = render.code_key(tiny)
        self.assertEqual(k, render.code_key(tiny))
        self.assertEqual(len(k), 16)

    def test_figure_invalidates_cache(self):
        os.mkdir(os.path.join(self.d, 'figure'))
        with patch.object(render, '_HERE', self.d):
            before = render.code_key(len)
            with open(os.path.join(self.d, 'figure', 'hand.py'), 'w') as f:
                f.write('size = 2')
            self.assertNotEqual(before, render.code_key(len))


def _wav(path, dur, dbfs, seed):
    rs = np.random.default_rng(seed)
    x = rs.normal(size=int(dur * 48000)).astype(np.float32)
    x = np.convolve(x, np.ones(8) / 8, 'same')                  # шум потеплее
    x *= 10 ** (dbfs / 20) / np.sqrt(np.mean(x ** 2))
    pcm = (np.clip(np.repeat(x[:, None], 2, 1), -1, 1) * 32767).astype('<i2')
    with wave.open(path, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(pcm.tobytes())


@unittest.skipUnless(shutil.which('ffmpeg'), 'нет ffmpeg')
class Film(unittest.TestCase):
    """Сборка фильма. ffmpeg может работать в песочнице flatpak — временная папка в домашней, не в /tmp."""

    def setUp(self):
        base = os.path.expanduser('~/.cache/curio-test')
        os.makedirs(base, exist_ok=True)
        self.d = tempfile.mkdtemp(dir=base)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def scene(self, name, dur, dbfs, size=(320, 180)):
        def fr(t):
            a = np.full((size[1], size[0], 3), 40, np.uint8)
            cv2.circle(a, (int(20 + 200 * t / dur), size[1] // 2), 12, (255, 255, 255), -1)
            return a
        wav = None
        if dbfs is not None:
            wav = os.path.join(self.d, name + '.wav')
            _wav(wav, dur, dbfs, len(name))
        return render.render(fr, os.path.join(self.d, name + '.mp4'), dur=dur, audio=wav, workers=2, quiet=True,
                             key=name)

    def test_resume_shorter(self):
        for name, db in [('silent', None), ('sound', -20)]:
            self.scene(name, 0.5, db)
            path = self.scene(name, 0.25, db)
            self.assertEqual(qc.ripple(path).stat()['frames'], 6)
            self.assertAlmostEqual(film.probe(path)['dur'], 0.25, delta=0.05)
            self.assertTrue(os.path.exists(os.path.join(self.d, '.' + name, '00011.png')))

    def test_assemble(self):
        a = self.scene('тихая', 3.0, -34)
        b = self.scene('громкая', 3.0, -14, size=(480, 270))    # другой размер — приводится к общему
        c = self.scene('немая', 2.0, None)                        # без звука — тишина
        out = os.path.join(self.d, 'фильм.mp4')
        r = film.assemble([a, dict(path=b, title='Вторая'), c], out, size=(320, 180), fade=0.5, fade_in=0.25,
                          quiet=True)
        self.assertAlmostEqual(r['dur'], 8.0 - 2 * 0.5)
        info = film.probe(out)
        self.assertEqual((info['w'], info['h']), (320, 180))
        self.assertTrue(info['audio'])
        self.assertAlmostEqual(info['dur'], 7.0, delta=0.1)
        self.assertEqual([p['title'] for p in r['parts']], ['тихая', 'Вторая', 'немая'])
        self.assertGreater(r['parts'][0]['gain'], 10)
        self.assertLess(r['parts'][1]['gain'], 0)
        la, lb = film.loudness(out, 0.5, 2.4), film.loudness(out, 3.1, 4.9)
        self.assertLess(abs(la[0] - lb[0]), 1.5)                  # было 20 LU разницы
        self.assertLess(abs(la[0] + 18), 1.5)
        self.assertIsNone(film.loudness(out, 6.0, 7.0))           # немая сцена — тишина
        txt = film._ff(['ffmpeg', '-hide_banner', '-i', out])
        self.assertEqual(txt.count('Chapter #'), 3)
        self.assertTrue(os.path.isfile(r['sheet']))
        self.assertFalse(any('.part' in f for f in os.listdir(self.d)))

    def test_trim_and_concat(self):
        a = self.scene('один', 2.0, -20)
        out = os.path.join(self.d, 'кусок.mp4')
        r = film.assemble([dict(path=a, start=0.5, end=1.5), a], out, size=(320, 180), sheet=False, quiet=True)
        self.assertAlmostEqual(r['dur'], 3.0)
        self.assertAlmostEqual(film.probe(out)['dur'], 3.0, delta=0.1)


if __name__ == '__main__':
    unittest.main()
