"""Проверки curio.audio: python -m unittest curio.tests.test_audio (из папки, где лежит curio)."""
import math
import os
import shutil
import tempfile
import unittest

import numpy as np

from curio import audio as A, film, render

SR = A.SR


def sine(f, d, db):
    """Синус с пиком db dBFS."""
    return 10 ** (db / 20) * np.sin(2 * math.pi * f * A.clock(d))


class Loudness(unittest.TestCase):
    def test_reference_sine(self):
        # BS.1770 / EBU Tech 3341: синус 1 кГц −20 dBFS в обоих каналах — −20 LUFS (±0,1)
        x = sine(1000, 5, -20)
        self.assertAlmostEqual(A.loudness(np.stack([x, x], 1)), -20.0, delta=0.1)
        # один канал вдвое тише по мощности — −23 LUFS
        self.assertAlmostEqual(A.loudness(np.stack([x, 0 * x], 1)), -23.0, delta=0.1)

    def test_gating(self):
        # 10 с громко + 10 с почти тишины: относительный порог отсекает тишину, итог ≈ громкой части
        loud = sine(1000, 10, -20)
        quiet = sine(1000, 10, -70)
        x = np.concatenate([loud, quiet])
        self.assertAlmostEqual(A.loudness(np.stack([x, x], 1)), -20.0, delta=0.2)
        self.assertIsNone(A.loudness(np.zeros((SR, 2))))

    def test_kweight_low_freq(self):
        # K-фильтр глушит низ: 30 Гц той же амплитуды заметно тише 1 кГц
        a, b = sine(1000, 3, -20), sine(30, 3, -20)
        self.assertLess(A.loudness(np.stack([b, b], 1)), A.loudness(np.stack([a, a], 1)) - 3)

    def test_master_and_limit(self):
        tr = A.Track(6)
        tr.bed(A.wind(6, seed=1))
        tr.put(2.0, A.snow_step(level=30, seed=2))         # заведомо перегруженный удар
        tr.master(-18, ceiling=-1.5)
        self.assertAlmostEqual(tr.loudness(), -18, delta=0.5)
        self.assertLessEqual(A.peak_db(tr.x), -1.5 + 1e-6)

    def test_limit_never_overshoots(self):
        rs = np.random.default_rng(0)
        x = rs.normal(size=(SR, 2)) * 0.1          # шум без своих пиков выше потолка
        x[1000] = 3.0
        y = A.limit(x, -1.0)
        self.assertLessEqual(np.abs(y).max(), 10 ** (-1 / 20) + 1e-9)
        self.assertEqual(np.abs(y[20000:21000] - x[20000:21000]).max(), 0)      # вдали от пика не тронуто


class Signals(unittest.TestCase):
    def test_band_rms_and_band(self):
        x = A.band(SR * 2, 800, 1600, seed=3)
        self.assertAlmostEqual(x.std(), 1.0, places=3)
        S = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / SR)
        inside = S[(f > 800) & (f < 1600)].sum()
        self.assertGreater(inside / S.sum(), 0.6)

    def test_determinism(self):
        a, b = A.snow_step(seed=7), A.snow_step(seed=7)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, A.snow_step(seed=8)))

    def test_put_pan_and_edges(self):
        tr = A.Track(1)
        tr.put(-0.1, np.ones(SR // 5), pan=-1)          # начало до 0 обрезано, всё в левом канале
        self.assertEqual(tr.x[:, 1].max(), 0)
        self.assertAlmostEqual(tr.x[0, 0], math.sqrt(2))
        self.assertEqual(int((tr.x[:, 0] > 0).sum()), SR // 5 - SR // 10)
        tr.put(0.95, np.ones(SR))                       # хвост за дорожкой обрезан
        self.assertEqual(len(tr.x), SR)

    def test_room_tail(self):
        x = np.zeros(SR // 2)
        x[0] = 1
        y = A.room(x, rt60=1.0, mix=1.0, seed=1)
        self.assertEqual(y.shape[1], 2)
        self.assertGreater(len(y), len(x))
        self.assertFalse(np.allclose(y[:, 0], y[:, 1]))  # каналы разные — стерео-ширина

    def test_filters(self):
        x = sine(100, 1, -6) + sine(5000, 1, -6)
        lo = A.lowpass(x, 500, order=4)
        S = np.abs(np.fft.rfft(lo))
        f = np.fft.rfftfreq(len(lo), 1 / SR)
        self.assertGreater(S[np.argmin(abs(f - 100))], 50 * S[np.argmin(abs(f - 5000))])


class Events(unittest.TestCase):
    def test_contacts(self):
        h = lambda t: abs(math.sin(math.pi * t * 2))      # noqa: E731 — нога касается земли каждые 0,5 с
        c = A.contacts(h, 0.1, 2.05, ground=0.05)
        self.assertEqual(len(c), 4)
        for got, want in zip(c, [0.5, 1.0, 1.5, 2.0]):
            self.assertAlmostEqual(got, want - 0.05 / (2 * math.pi), delta=0.003)

    def test_contacts_from_walk(self):
        # звук по анимации: касания пятки походки curio.walk приходятся на целые шаги (левая — чётные)
        from curio.walk import Walk
        w = Walk()
        for side, first in ((-1, 2), (1, 1)):
            c = A.contacts(lambda u: w.side(u, side).sole(-7)[2], 0.3, 6.3, ground=0.05, rate=400)
            self.assertEqual([round(u) for u in c], list(range(first, 7, 2)))
            self.assertTrue(all(abs(u - round(u)) < 0.02 for u in c), c)

    def test_crossings_direction(self):
        f = lambda t: math.sin(2 * math.pi * t)            # noqa: E731
        self.assertEqual(len(A.crossings(f, 0.1, 2.0, 0, direction='down')), 2)
        self.assertEqual(len(A.crossings(f, 0.1, 2.0, 0, direction='both')), 3)

    def test_sync_finds_steps(self):
        tr = A.Track(6)
        tr.bed(A.wind(6, level=0.5, seed=4))
        ev = [0.4 + 0.61 * i for i in range(9)]
        for i, t in enumerate(ev):
            tr.put(t, A.snow_step(seed=i), pan=0.3 * (-1) ** i)
        tr.master(-18)
        r = A.sync(tr.x, ev)
        self.assertEqual(r['missing'], [])
        self.assertLess(abs(r['median']), 0.015)
        r = A.sync(tr.x, [t + 0.2 for t in ev])            # сдвинутые на 200 мс события — все мимо
        self.assertEqual(len(r['missing']), len(ev))

    def test_check_summary(self):
        tr = A.Track(4)
        tr.bed(A.wind(4, seed=5))
        tr.put(1, A.breath(seed=1))
        rep = A.check(tr.master(-18).x, events=[1.0])
        s = A.summary(rep)
        self.assertIn('LUFS', s)
        self.assertEqual(rep['clipped'], 0)


class Files(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='curio-audio-')

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_wav_roundtrip(self):
        tr = A.Track(1)
        tr.put(0, A.tone(440, 1) * 0.5, pan=0.5)
        for bits, tol in ((16, 2e-4), (24, 1e-6)):
            p = tr.write(os.path.join(self.d, f'a{bits}.wav'), bits=bits)
            y = A.load(p)
            self.assertEqual(y.shape, tr.x.shape)
            self.assertLess(np.abs(y - tr.x).max(), tol)

    def test_spectrogram(self):
        tr = A.Track(3)
        tr.bed(A.wind(3, seed=6))
        p = A.spectrogram(tr.x, os.path.join(self.d, 's.png'), marks=[(1.0, 'шаг')])
        import cv2
        img = cv2.imread(p)
        self.assertEqual(img.shape[1], 1600)


@unittest.skipUnless(shutil.which('ffmpeg'), 'нет ffmpeg')
class WithVideo(unittest.TestCase):
    """Звук в ролике: рендер с Track, замена звука, громкость против ffmpeg. Папка — в домашней (ffmpeg на хосте)."""

    def setUp(self):
        base = os.path.expanduser('~/.cache/curio-test')
        os.makedirs(base, exist_ok=True)
        self.d = tempfile.mkdtemp(dir=base)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_render_with_track_and_mux(self):
        tr = A.Track(1.5)
        tr.bed(A.wind(1.5, seed=7))
        tr.master(-20)

        def fr(t):
            return np.full((36, 64, 3), int(100 * t), np.uint8)
        out = render.render(fr, os.path.join(self.d, 'клип.mp4'), dur=2.0, audio=tr, workers=2, quiet=True, key='a')
        info = film.probe(out)
        self.assertTrue(info['audio'])
        self.assertAlmostEqual(info['dur'], 2.0, delta=0.06)     # звук короче — картинка не обрезана
        ff = film.loudness(out, 0, 1.5)[0]
        ours = A.loudness(A.load(out)[:int(1.5 * SR)])
        self.assertAlmostEqual(ff, ours, delta=0.3)
        self.assertAlmostEqual(ours, -20, delta=0.7)
        tr2 = A.Track(2.0)
        tr2.put(0.5, A.snow_step(seed=1))
        tr2.master(-18)
        out2 = A.mux(out, tr2, os.path.join(self.d, 'клип2.mp4'))
        y = A.load(out2)
        on = A.onsets(y)
        self.assertTrue(any(abs(t - 0.5) < 0.04 for t in on), on)
        self.assertFalse(any('.part' in f for f in os.listdir(self.d)))


if __name__ == '__main__':
    unittest.main()
