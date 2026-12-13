"""Сравнение звуковых ядер с прямыми расчётами на коротких сигналах."""
import unittest

import numpy as np

from curio import _native, audio


class AudioNative(unittest.TestCase):
    def test_limit_replicates_boundaries(self):
        rng = np.random.default_rng(42)
        for n in (1, 5, 37, 128):
            x = rng.normal(size=(2, n)).T
            x[0, 0], x[-1, 1] = 4., -3.
            gain = np.minimum(1., 1 / np.abs(x).max(axis=1))
            for radius in (1, 4, 50):
                def windows(v):
                    return np.lib.stride_tricks.sliding_window_view(np.pad(v, radius, mode='edge'), 2 * radius + 1)
                expected = x * windows(windows(gain).min(axis=1)).mean(axis=1)[:, None]
                y = audio.limit(x, ceiling_db=0, window=2 * radius, sr=1)
                np.testing.assert_allclose(y, expected, atol=1e-14)
                self.assertLessEqual(np.abs(y).max(), 1.)

    def test_convolution_channels(self):
        rng = np.random.default_rng(17)
        for a, b in ((1, 1), (2, 1), (1, 2), (2, 2)):
            x = rng.normal(size=(a, 79)).T
            ir = rng.normal(size=(b, 24)).T
            y = audio.convolve(x[:, 0] if a == 1 else x, ir[:, 0] if b == 1 else ir)
            expected = np.stack([np.convolve(x[:, i % a], ir[:, i % b]) for i in range(max(a, b))], axis=1)
            np.testing.assert_allclose(y, expected[:, 0] if a == b == 1 else expected, atol=1e-12)

    def test_spectral_flux(self):
        for n in (0, 31, 1024, 5743):
            x = np.random.default_rng(45).normal(size=n)
            spectra = np.log1p(audio._stft(x, 1024, 173) * 100)
            expected = np.r_[0., np.maximum(np.diff(spectra, axis=0), 0).sum(axis=1)]
            np.testing.assert_allclose(_native.audio_flux(x, 173), expected, atol=1e-10)

    def test_silent_and_short(self):
        self.assertIsNone(audio.loudness([]))
        self.assertEqual(audio.limit([]).shape, (0, 1))
        self.assertTrue(np.isfinite(audio.loudness([1.])))
        with self.assertRaises(ValueError):
            audio.loudness_curve(np.ones(5000), hop=0)
