"""Independent synthetic-signal checks for 4-mic planar waves."""

import unittest
from dataclasses import FrozenInstanceError

import numpy as np

from src.audio.synthetic import simulate_plane_wave


POSITIONS = np.array([[0.023, 0.023], [-0.023, 0.023], [-0.023, -0.023], [0.023, -0.023]])


class SyntheticAudioTests(unittest.TestCase):
    def test_shape_dtype_reproducibility_and_arbitrary_scale(self):
        first = simulate_plane_wave(POSITIONS, 30.0, n_samples=1024, seed=17)
        second = simulate_plane_wave(POSITIONS, 30.0, n_samples=1024, seed=17)
        different = simulate_plane_wave(POSITIONS, 30.0, n_samples=1024, seed=18)
        self.assertEqual(first.samples.shape, (1024, 4))
        self.assertEqual(first.samples.dtype, np.float32)
        self.assertTrue(np.isfinite(first.samples).all())
        np.testing.assert_array_equal(first.samples, second.samples)
        self.assertFalse(np.array_equal(first.samples, different.samples))
        self.assertAlmostEqual(float(np.sqrt(np.mean(first.samples ** 2))), 0.1, places=6)
        self.assertIsNone(first.measured_snr_db)
        with self.assertRaises(FrozenInstanceError):
            first.samples = second.samples

    def test_exact_finite_segment_snr_and_independent_channel_noise(self):
        clean = simulate_plane_wave(POSITIONS, -60.0, n_samples=4096, seed=27)
        for requested in (-15.0, 0.0, 20.0, 50.0):
            with self.subTest(snr=requested):
                result = simulate_plane_wave(POSITIONS, -60.0, n_samples=4096, seed=27, snr_db=requested)
                noise = result.samples.astype(float) - clean.samples.astype(float)
                measured = 10 * np.log10(np.mean(clean.samples.astype(float) ** 2, axis=0)
                                         / np.mean(noise ** 2, axis=0))
                np.testing.assert_allclose(measured, requested, atol=2e-5)
                np.testing.assert_allclose(result.measured_snr_db, measured, atol=1e-12)
                self.assertLess(abs(np.corrcoef(noise[:, 0], noise[:, 1])[0, 1]), 0.15)

    def test_forward_source_reaches_forward_mic_earlier_without_circular_wrap(self):
        distance = 4 * 343.0 / 16000
        positions = np.zeros((4, 2))
        positions[0, 0] = distance
        result = simulate_plane_wave(positions, 0.0, n_samples=1024, sample_rate=16000, seed=4)
        self.assertAlmostEqual(result.arrival_times_seconds[0], -4 / 16000)
        np.testing.assert_allclose(result.samples[:-4, 0], result.samples[4:, 1], atol=1e-7)
        self.assertGreater(np.max(abs(result.samples[-4:, 0] - result.samples[:4, 1])), 1e-3)

    def test_right_positive_sign_and_elevation_projection(self):
        right = simulate_plane_wave(POSITIONS, 90.0, n_samples=256)
        self.assertLess(right.arrival_times_seconds[0], 0.0)
        self.assertGreater(right.arrival_times_seconds[2], 0.0)
        elevated = simulate_plane_wave(POSITIONS, 90.0, n_samples=256, elevation_deg=60.0)
        np.testing.assert_allclose(elevated.arrival_times_seconds,
                                   np.array(right.arrival_times_seconds) * 0.5, atol=1e-15)
        vertical = simulate_plane_wave(POSITIONS, 90.0, n_samples=256, elevation_deg=90.0)
        np.testing.assert_array_equal(vertical.arrival_times_seconds, np.zeros(4))

    def test_invalid_inputs_are_rejected(self):
        for positions in (np.zeros((2, 2)), np.zeros((4, 3)), np.full((4, 2), np.nan), "geometry"):
            with self.subTest(positions=positions), self.assertRaises(ValueError):
                simulate_plane_wave(positions, 0.0, n_samples=256)
        for name, value in (("n_samples", 0), ("sample_rate", -1), ("sound_speed", 0),
                            ("band_hz", (2500, 300)), ("snr_db", np.nan), ("seed", -1), ("elevation_deg", 91)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                simulate_plane_wave(POSITIONS, 0.0, **{"n_samples": 256, name: value})


if __name__ == "__main__":
    unittest.main()
