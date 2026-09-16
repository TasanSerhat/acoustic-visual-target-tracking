"""Independent synthetic-signal checks; no acoustic estimator is imported."""

import unittest
from dataclasses import FrozenInstanceError

import numpy as np

from src.audio.synthetic import simulate_plane_wave


# Arbitrary synthetic geometry, deliberately not claimed to be UMA-8 dimensions.
POSITIONS = np.array([[0.031, 0.0], [0.017, 0.026], [-0.016, 0.027],
                      [-0.030, 0.0], [-0.017, -0.026], [0.016, -0.027]])


class SyntheticAudioTests(unittest.TestCase):
    def test_shape_dtype_reproducibility_and_arbitrary_scale(self):
        first = simulate_plane_wave(POSITIONS, 30.0, n_samples=2048, seed=17)
        second = simulate_plane_wave(POSITIONS, 30.0, n_samples=2048, seed=17)
        different = simulate_plane_wave(POSITIONS, 30.0, n_samples=2048, seed=18)
        self.assertEqual(first.samples.shape, (2048, 6))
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
                result = simulate_plane_wave(POSITIONS, -60.0, n_samples=4096,
                                             seed=27, snr_db=requested)
                noise = result.samples.astype(float) - clean.samples.astype(float)
                measured = 10 * np.log10(np.mean(clean.samples.astype(float) ** 2, axis=0)
                                         / np.mean(noise ** 2, axis=0))
                np.testing.assert_allclose(measured, requested, atol=2e-5)
                np.testing.assert_allclose(result.measured_snr_db, measured, atol=1e-12)
                self.assertLess(abs(np.corrcoef(noise[:, 0], noise[:, 1])[0, 1]), 0.15)

    def test_forward_source_reaches_forward_mic_earlier_without_circular_wrap(self):
        # Independently choose positions that imply exactly +7 samples of delay
        # at the rear mic. Compare the interior waveforms directly, not GCC code.
        distance = 7 * 343.0 / 48000
        positions = np.zeros((6, 2))
        positions[0, 0] = distance
        result = simulate_plane_wave(positions, 0.0, n_samples=2048, seed=4)
        self.assertAlmostEqual(result.arrival_times_seconds[0], -7 / 48000)
        np.testing.assert_allclose(result.samples[:-7, 0], result.samples[7:, 1], atol=1e-7)
        # Returning a circularly shifted output frame would incorrectly equate
        # these boundary segments; the long guarded source has fresh samples.
        self.assertGreater(np.max(abs(result.samples[-7:, 0] - result.samples[:7, 1])), 1e-3)

    def test_fractional_delay_is_not_rounded(self):
        # In a narrow low-frequency band, a half-sample shift is approximated by
        # the average of its two integer neighbours, unlike either neighbour.
        positions = np.zeros((6, 2))
        positions[0, 0] = 0.5 * 343.0 / 48000
        result = simulate_plane_wave(positions, 0.0, n_samples=4096,
                                     band_hz=(800.0, 1200.0), seed=3)
        expected_midpoint = (result.samples[:-1, 1] + result.samples[1:, 1]) / 2
        shifted = result.samples[:-1, 0]
        midpoint_error = np.sqrt(np.mean((shifted - expected_midpoint) ** 2))
        rounded_error = np.sqrt(np.mean((shifted - result.samples[:-1, 1]) ** 2))
        self.assertLess(midpoint_error, rounded_error * 0.1)
        self.assertGreater(rounded_error, 0.001)
        self.assertAlmostEqual(result.arrival_times_seconds[0], -0.5 / 48000)

    def test_right_positive_sign_and_elevation_projection(self):
        right = simulate_plane_wave(POSITIONS, 90.0, n_samples=256)
        self.assertLess(right.arrival_times_seconds[1], 0.0)
        self.assertGreater(right.arrival_times_seconds[4], 0.0)
        elevated = simulate_plane_wave(POSITIONS, 90.0, n_samples=256, elevation_deg=60.0)
        np.testing.assert_allclose(elevated.arrival_times_seconds,
                                   np.array(right.arrival_times_seconds) * 0.5, atol=1e-15)
        vertical = simulate_plane_wave(POSITIONS, 90.0, n_samples=256, elevation_deg=90.0)
        np.testing.assert_array_equal(vertical.arrival_times_seconds, np.zeros(6))
        for index in range(1, 6):
            np.testing.assert_array_equal(vertical.samples[:, index], vertical.samples[:, 0])

    def test_invalid_inputs_are_rejected(self):
        for positions in (np.zeros((5, 2)), np.zeros((6, 3)), [[0, 0]] * 5,
                          np.full((6, 2), np.nan), "geometry"):
            with self.subTest(positions=positions):
                with self.assertRaises(ValueError):
                    simulate_plane_wave(positions, 0.0, n_samples=256)
        invalid = {
            "n_samples": (0, -1, 1.5, True),
            "sample_rate": (0, -1, 48000.5, True),
            "sound_speed": (0, -1, np.inf, np.nan, True),
            "band_hz": ((3000, 300), (-1, 3000), (0, 25000), (300,), None,
                        (300, np.nan), (True, 3000), (1.0, 1.00001)),
            "snr_db": (np.inf, np.nan, True, 1000.0, -1000.0),
            "seed": (-1, 0.1, True),
            "elevation_deg": (91, -91, np.nan, True),
        }
        for name, values in invalid.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    kwargs = {"n_samples": 256, name: value}
                    with self.assertRaises(ValueError):
                        simulate_plane_wave(POSITIONS, 0.0, **kwargs)
        for azimuth in (np.inf, np.nan, True, None):
            with self.subTest(azimuth=azimuth):
                with self.assertRaises(ValueError):
                    simulate_plane_wave(POSITIONS, azimuth, n_samples=256)


if __name__ == "__main__":
    unittest.main()
