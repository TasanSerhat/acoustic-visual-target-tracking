"""Acoustic correctness checks, separate from robustness experiment sweeps."""

from dataclasses import replace
from itertools import combinations
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.audio.config import AudioConfig, SYNTHETIC_CONFIG, load_config
from src.audio.gcc_phat import PairDelay, gcc_phat
from src.audio.processor import AudioProcessor, DirectionEstimate, angular_error_deg
from src.audio.synthetic import simulate_plane_wave


# Hypothetical asymmetric geometry, not measured UMA-8 capsule positions.
POSITIONS = ((0.031, 0.0), (0.017, 0.026), (-0.016, 0.027),
             (-0.030, 0.0), (-0.017, -0.026), (0.016, -0.027))


def config(**changes):
    return replace(AudioConfig(POSITIONS, tuple(range(6))), **changes)


def valid_estimate(angle=30.0):
    return DirectionEstimate(angle, True, "ok", (), 15, 0.0, 1.0, 1.0, 1.0, 1.0, (0.1,) * 6)


class AudioConfigTests(unittest.TestCase):
    def test_geometry_and_channel_order_are_required_and_preserved(self):
        with self.assertRaises(TypeError):
            AudioConfig()
        channels = (6, 0, 4, 2, 5, 1)
        settings = AudioConfig(list(map(list, POSITIONS)), list(channels))
        self.assertEqual(settings.positions_m, POSITIONS)
        self.assertEqual(settings.channel_indices, channels)
        self.assertIn("Synthetic", load_config(SYNTHETIC_CONFIG).geometry_label)

    def test_invalid_geometry_and_mapping_are_rejected(self):
        for geometry in (POSITIONS[:5], [(0.0, 0.0)] * 6,
                         [(float(i), 0.0) for i in range(6)],
                         np.full((6, 2), np.nan), np.zeros((6, 3))):
            with self.subTest(geometry=geometry):
                with self.assertRaises(ValueError):
                    config(positions_m=geometry)
        for channels in ((0, 1, 2, 3, 4), (0, 0, 1, 2, 3, 4),
                         (-1, 0, 1, 2, 3, 4), (False, 1, 2, 3, 4, 5), None):
            with self.subTest(channels=channels):
                with self.assertRaises(ValueError):
                    config(channel_indices=channels)

    def test_invalid_processing_settings_are_rejected(self):
        settings = {"sample_rate": 0, "window_size": 16, "hop_size": 4096,
                    "interpolation": True, "min_pairs": 5, "sound_speed": np.inf,
                    "min_peak_separation": np.nan, "residual_threshold_samples": 0,
                    "min_horizontal_norm": 2, "max_geometry_condition": 0.5,
                    "max_output_hz": 11, "band_hz": (3000, 300), "geometry_label": ""}
        for name, value in settings.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    config(**{name: value})

    def test_ill_conditioned_geometry_rejected_before_processing(self):
        positions = ((-0.03, 0.000001), (-0.02, -0.000001), (-0.01, 0.000001),
                     (0.01, -0.000001), (0.02, 0.000001), (0.03, -0.000001))
        with self.assertRaisesRegex(ValueError, "ill-conditioned"):
            AudioProcessor(config(positions_m=positions))

    def test_config_file_does_not_silently_supply_hardware_facts(self):
        for text in ("[]", "sample_rate: 48000", "unexpected: true"):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "config.yaml"
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load_config(path)


class GccPhatTests(unittest.TestCase):
    def test_independent_impulses_fix_positive_and_negative_delay_sign(self):
        for delay_samples in (-7, 0, 7):
            with self.subTest(delay_samples=delay_samples):
                first, second = np.zeros(128), np.zeros(128)
                first[64 + delay_samples] = 1.0
                second[64] = 1.0
                result = gcc_phat(first, second, sample_rate=48000, max_delay_seconds=10 / 48000)
                self.assertAlmostEqual(result.delay_seconds * 48000, delay_samples)
                reverse = gcc_phat(second, first, sample_rate=48000, max_delay_seconds=10 / 48000)
                self.assertAlmostEqual(reverse.delay_seconds, -result.delay_seconds)

    def test_independent_fractional_sinc_sign_and_legal_bound_endpoint(self):
        index = np.arange(512) - 256
        for delay_samples in (-3.375, 3.375, 6.125):
            with self.subTest(delay_samples=delay_samples):
                # sinc interpolation provides an independent analytic fractional
                # fixture; it does not use the multichannel generator.
                first, second = np.sinc(index - delay_samples), np.sinc(index)
                result = gcc_phat(first, second, sample_rate=48000,
                                  max_delay_seconds=abs(delay_samples) / 48000)
                self.assertAlmostEqual(result.delay_seconds * 48000, delay_samples, places=10)
                self.assertLessEqual(abs(result.delay_seconds), abs(delay_samples) / 48000 + 1e-15)

    def test_non_grid_physical_bound_is_not_rounded_outward(self):
        first, second = np.zeros(128), np.zeros(128)
        first[69], second[64] = 1.0, 1.0
        bound = 2.34 / 48000
        result = gcc_phat(first, second, sample_rate=48000, max_delay_seconds=bound)
        self.assertLessEqual(abs(result.delay_seconds), bound)

    def test_silence_and_invalid_samples(self):
        self.assertIsNone(gcc_phat(np.zeros(128), np.zeros(128),
                                  sample_rate=48000, max_delay_seconds=0.001).delay_seconds)
        for first, second in ((np.zeros(31), np.zeros(31)), (np.zeros(128), np.zeros(127)),
                              (np.full(128, np.nan), np.zeros(128)),
                              (np.ones(128, dtype=complex), np.zeros(128))):
            with self.subTest(first_shape=first.shape, second_shape=second.shape):
                with self.assertRaises(ValueError):
                    gcc_phat(first, second, sample_rate=48000, max_delay_seconds=0.001)
        for band in ((300,), (300, 3000, 4000), (3000, 300), (300, np.nan)):
            with self.subTest(band=band), self.assertRaises(ValueError):
                gcc_phat(np.zeros(128), np.zeros(128), sample_rate=48000,
                         max_delay_seconds=0.001, band_hz=band)


class DirectionEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.processor = AudioProcessor(config())

    def recording(self, angle=30.0, **kwargs):
        return simulate_plane_wave(POSITIONS, angle, n_samples=2048, seed=12, **kwargs).samples

    def test_clean_full_circle_asymmetric_geometry(self):
        for angle in range(-180, 180, 30):
            with self.subTest(angle=angle):
                estimate = self.processor.estimate_window(self.recording(angle))
                self.assertTrue(estimate.valid, estimate.reason)
                self.assertLess(angular_error_deg(estimate.azimuth_deg, angle), 2.0)
                self.assertGreaterEqual(estimate.accepted_pairs, 6)
                self.assertAlmostEqual(estimate.consistency, estimate.accepted_pairs / 15)
                self.assertLess(estimate.residual_rms_samples, 0.2)
                self.assertGreaterEqual(estimate.peak_separation, 0.0)
                self.assertLessEqual(estimate.peak_separation, 1.0)

    def test_geometry_translation_and_channel_permutation_preserve_azimuth(self):
        samples = self.recording(43.0)
        original = self.processor.estimate_window(samples)
        translated = np.array(POSITIONS) + [1.0, -2.0]
        translated_result = AudioProcessor(config(positions_m=translated)).estimate_window(samples)
        self.assertAlmostEqual(translated_result.azimuth_deg, original.azimuth_deg, places=10)
        permutation = np.array([4, 0, 5, 2, 1, 3])
        permuted = AudioProcessor(config(positions_m=np.array(POSITIONS)[permutation]))
        permuted_result = permuted.estimate_window(samples[:, permutation])
        self.assertAlmostEqual(permuted_result.azimuth_deg, original.azimuth_deg, places=10)

    def test_explicit_eight_channel_mapping_ignores_unselected_columns(self):
        samples = self.recording(-43.0)
        channel_map = (6, 0, 4, 2, 5, 1)
        raw = np.full((2048, 8), np.nan, dtype=np.float32)
        raw[:, channel_map] = samples
        estimate = AudioProcessor(config(channel_indices=channel_map)).estimate_window(raw)
        self.assertTrue(estimate.valid, estimate.reason)
        self.assertLess(angular_error_deg(estimate.azimuth_deg, -43.0), 2.0)
        self.assertEqual(estimate.pairs[0].first_channel, 6)
        self.assertEqual(estimate.pairs[0].second_channel, 0)

    def test_dc_and_silence_do_not_produce_direction(self):
        for samples in (np.zeros((2048, 6)), np.full((2048, 6), 0.25),
                        np.tile(np.arange(6, dtype=float), (2048, 1))):
            with self.subTest(offsets=samples[0]):
                result = self.processor.estimate_window(samples)
                self.assertFalse(result.valid)
                self.assertIsNone(result.azimuth_deg)
                self.assertEqual(result.accepted_pairs, 0)

    def test_dropped_channel_excludes_its_pairs_and_can_use_remaining_geometry(self):
        samples = self.recording()
        samples[:, 0] = 0.0
        result = self.processor.estimate_window(samples)
        self.assertTrue(result.valid, result.reason)
        self.assertEqual(result.accepted_pairs, 10)
        for pair in result.pairs:
            if 0 in (pair.first_channel, pair.second_channel):
                self.assertFalse(pair.accepted)
                self.assertIsNone(pair.delay_seconds)
                self.assertIsNone(pair.residual_samples)
        samples[:, 1:3] = 0.0
        result = self.processor.estimate_window(samples)
        self.assertFalse(result.valid)
        self.assertLess(result.accepted_pairs, 6)

    def test_nonfinite_and_malformed_selected_samples_rejected(self):
        for samples in (np.zeros((2047, 6)), np.zeros((2048, 5)), np.zeros(2048),
                        np.zeros((2048, 6), dtype=np.int16), np.full((2048, 6), np.nan),
                        np.full((2048, 6), np.inf), np.zeros((2048, 6), dtype=complex)):
            with self.subTest(shape=samples.shape, dtype=samples.dtype):
                with self.assertRaises(ValueError):
                    self.processor.estimate_window(samples)

    def test_elevation_keeps_azimuth_but_vertical_source_is_invalid(self):
        result = self.processor.estimate_window(self.recording(35.0, elevation_deg=60.0))
        self.assertTrue(result.valid, result.reason)
        self.assertLess(angular_error_deg(result.azimuth_deg, 35.0), 2.0)
        self.assertAlmostEqual(result.horizontal_norm, 0.5, delta=0.02)
        vertical = self.processor.estimate_window(self.recording(35.0, elevation_deg=90.0))
        self.assertFalse(vertical.valid)
        self.assertEqual(vertical.reason, "horizontal_projection_out_of_range")

    def test_single_corrupted_pair_rejected_and_one_refit_recovers_direction(self):
        angle = 20.0
        direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        positions = np.array(POSITIONS)
        delays = [-(positions[i] - positions[j]) @ direction / 343.0
                  for i, j in combinations(range(6), 2)]
        delays[0] += 3 / 48000
        pair_estimates = [PairDelay(float(delay), 1.0, 1.0, 0.0) for delay in delays]
        processor = AudioProcessor(config(residual_threshold_samples=0.75))
        with patch("src.audio.processor._from_spectra", side_effect=pair_estimates) as mocked:
            result = processor.estimate_window(self.recording(angle))
        self.assertEqual(mocked.call_count, 15)
        self.assertTrue(result.valid, result.reason)
        self.assertFalse(result.pairs[0].accepted)
        self.assertEqual(result.accepted_pairs, 14)
        self.assertLess(angular_error_deg(result.azimuth_deg, angle), 1e-10)
        self.assertLess(result.residual_rms_samples, 1e-10)
        self.assertAlmostEqual(result.pairs[0].residual_samples, 3.0, places=10)

    def test_six_parallel_accepted_pairs_cannot_define_azimuth(self):
        positions = ((-0.02, -0.01), (0.0, -0.01), (0.02, -0.01),
                     (-0.02, 0.01), (0.0, 0.01), (0.02, 0.01))
        pairs = [PairDelay(0.0, float((i < 3) == (j < 3)), 1.0, 0.0)
                 for i, j in combinations(range(6), 2)]
        processor = AudioProcessor(config(positions_m=positions))
        with patch("src.audio.processor._from_spectra", side_effect=pairs):
            result = processor.estimate_window(self.recording())
        self.assertEqual(result.accepted_pairs, 6)
        self.assertFalse(result.valid)
        self.assertEqual(result.reason, "insufficient_pairs_or_geometry")


class AcousticCueTests(unittest.TestCase):
    def setUp(self):
        self.processor = AudioProcessor(config())
        self.samples = np.zeros((2048, 6))

    def process(self, timestamp, estimate=None):
        with patch.object(self.processor, "estimate_window", return_value=estimate or valid_estimate()):
            return self.processor.process_window(self.samples, t_end=timestamp)

    def test_history_wraps_at_180_and_uncertainty_is_unavailable(self):
        first = self.process(0.0, valid_estimate(179.0))
        self.assertFalse(first.cue.valid)
        self.assertIsNone(first.cue.quality)
        self.assertIsNone(self.process(0.05, valid_estimate(-179.0)).cue)
        result = self.process(0.1, valid_estimate(180.0))
        self.assertTrue(result.cue.valid)
        self.assertLess(angular_error_deg(result.cue.azimuth_deg, 180.0), 1e-10)
        self.assertIsNone(result.cue.uncertainty_deg)
        self.assertAlmostEqual(result.cue.t, 0.1)
        self.assertGreater(result.cue.quality, 0.99)
        self.assertLessEqual(result.cue.quality, 1.0)

    def test_cue_publications_never_exceed_ten_hz(self):
        emitted = []
        for index in range(31):
            result = self.process(index / 100)
            if result.cue is not None:
                emitted.append(result.cue)
        np.testing.assert_allclose([cue.t for cue in emitted], [0.0, 0.1, 0.2, 0.3])
        self.assertFalse(emitted[0].valid)
        self.assertTrue(all(cue.valid for cue in emitted[1:]))
        self.assertTrue(all(cue.uncertainty_deg is None for cue in emitted))

    def test_quality_is_the_documented_uncalibrated_component_average(self):
        estimate = replace(valid_estimate(), peak_separation=0.2,
                           consistency=0.6, residual_score=0.8)
        for timestamp in (0.0, 0.05, 0.1):
            result = self.process(timestamp, estimate)
        self.assertTrue(result.cue.valid)
        self.assertAlmostEqual(result.cue.quality, (0.2 + 0.6 + 0.8 + 1.0) / 4)
        self.assertIsNone(result.cue.uncertainty_deg)

    def test_exact_history_gap_limit_does_not_reset_due_to_float_roundoff(self):
        for timestamp in (0.0, 0.1):
            self.assertFalse(self.process(timestamp).cue.valid)
        for index in range(2, 11):
            with self.subTest(timestamp=index / 10):
                self.assertTrue(self.process(index / 10).cue.valid)

    def test_long_gap_and_reset_require_fresh_history(self):
        for timestamp in (0.0, 0.05, 0.1):
            result = self.process(timestamp)
        self.assertTrue(result.cue.valid)
        self.assertFalse(self.process(0.31).cue.valid)
        self.assertIsNone(self.process(0.36).cue)
        self.assertTrue(self.process(0.41).cue.valid)
        self.processor.reset()
        self.assertFalse(self.process(0.0).cue.valid)

    def test_invalid_estimate_clears_history(self):
        for timestamp in (0.0, 0.05, 0.1):
            self.process(timestamp)
        invalid = replace(valid_estimate(), azimuth_deg=None, valid=False, reason="test_invalid")
        self.process(0.15, invalid)
        self.assertFalse(self.process(0.2).cue.valid)
        self.process(0.25)
        self.assertTrue(self.process(0.3).cue.valid)

    def test_invalid_samples_clear_history(self):
        for timestamp in (0.0, 0.05, 0.1):
            self.process(timestamp)
        with self.assertRaises(ValueError):
            self.processor.process_window(np.full((2048, 6), np.nan), t_end=0.15)
        self.assertFalse(self.process(0.2).cue.valid)

    def test_invalid_timestamp_clears_history_and_is_rejected(self):
        for invalid_timestamp in (0.1, 0.09, -1, np.inf, np.nan, True):
            with self.subTest(timestamp=invalid_timestamp):
                self.processor.reset()
                for timestamp in (0.0, 0.05, 0.1):
                    self.process(timestamp)
                with self.assertRaises(ValueError):
                    self.process(invalid_timestamp)
                self.assertFalse(self.process(0.2).cue.valid)

    def test_cancelling_circular_history_has_no_valid_direction(self):
        self.process(0.0, valid_estimate(0.0))
        self.process(0.05, valid_estimate(120.0))
        cue = self.process(0.1, valid_estimate(-120.0)).cue
        self.assertFalse(cue.valid)
        self.assertIsNone(cue.azimuth_deg)

    def test_stateless_estimation_does_not_acquire_history(self):
        for _ in range(3):
            self.processor.estimate_window(self.samples)
        self.assertFalse(self.process(0.0).cue.valid)

    def test_circular_error_uses_shortest_distance(self):
        self.assertEqual(angular_error_deg(-179.0, 179.0), 2.0)
        self.assertEqual(angular_error_deg(180.0, -180.0), 0.0)
        self.assertEqual(angular_error_deg(720.0, 0.0), 0.0)


if __name__ == "__main__":
    unittest.main()
