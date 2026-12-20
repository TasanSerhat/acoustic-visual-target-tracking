"""Acoustic correctness checks (4-mic GCC-PHAT DOA, motion suppression, Log-Mel CNN classifier)."""

from dataclasses import replace
from itertools import combinations
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.audio.capture import AudioBlock, AudioWindowBuffer, ReSpeakerCapture, resolve_audio_device_id
from src.audio.classifier import (
    AudioClassification,
    AudioClassifier,
    DroneAudioCNN,
    LogMelExtractor,
    fuse_cue_with_classification,
)
from src.audio.config import AudioConfig, SYNTHETIC_CONFIG, load_config
from src.audio.gcc_phat import PairDelay, gcc_phat
from src.audio.processor import AcousticCue, AudioProcessor, DirectionEstimate, angular_error_deg
from src.audio.synthetic import simulate_plane_wave


# Hypothetical 4-mic asymmetric planar geometry (NOT measured ReSpeaker v2.0 positions).
POSITIONS = ((0.025, 0.020), (-0.021, 0.024), (-0.024, -0.022), (0.022, -0.023))


def config(**changes):
    return replace(AudioConfig(POSITIONS, (0, 1, 2, 3)), **changes)


def valid_estimate(angle=30.0):
    return DirectionEstimate(angle, True, "ok", (), 6, 2, 1.4, 0.02, 1.0, (0.1,) * 4)


class AudioConfigTests(unittest.TestCase):
    def test_four_mic_geometry_and_channel_order_preserved(self):
        with self.assertRaises(TypeError):
            AudioConfig()
        channels = (1, 2, 3, 4)
        settings = AudioConfig(list(map(list, POSITIONS)), list(channels))
        self.assertEqual(settings.positions_m, POSITIONS)
        self.assertEqual(settings.channel_indices, channels)
        self.assertEqual(settings.classifier_channel, 1)
        self.assertGreater(settings.aliasing_frequency_hz, settings.band_hz[1])
        self.assertIn("Synthetic", load_config(SYNTHETIC_CONFIG).geometry_label)

    def test_invalid_geometry_and_mapping_are_rejected(self):
        for geometry in (POSITIONS[:3], [(0.0, 0.0)] * 4,
                         [(float(i) * 0.01, 0.0) for i in range(4)],
                         np.full((4, 2), np.nan), np.zeros((4, 3))):
            with self.subTest(geometry=geometry):
                with self.assertRaises(ValueError):
                    config(positions_m=geometry)
        for channels in ((0, 1, 2), (0, 0, 1, 2), (-1, 0, 1, 2), (False, 1, 2, 3), None):
            with self.subTest(channels=channels):
                with self.assertRaises(ValueError):
                    config(channel_indices=channels)

    def test_invalid_processing_settings_are_rejected(self):
        settings = {
            "sample_rate": 0, "window_size": 16, "hop_size": 4096,
            "interpolation": True, "min_valid_pairs": 2, "sound_speed": np.inf,
            "min_peak_separation": np.nan, "residual_threshold_samples": 0,
            "min_horizontal_norm": 2, "max_geometry_condition": 0.5,
            "max_output_hz": 11, "band_hz": (2500, 300), "geometry_label": "",
            "drone_prob_threshold": 1.5,
        }
        for name, value in settings.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    config(**{name: value})

    def test_ill_conditioned_geometry_rejected_before_processing(self):
        positions = ((-0.02, 0.000001), (-0.01, -0.000001), (0.01, 0.000001), (0.02, -0.000001))
        with self.assertRaisesRegex(ValueError, "ill-conditioned"):
            AudioProcessor(config(positions_m=positions))

    def test_config_file_does_not_silently_supply_hardware_facts(self):
        for text in ("[]", "sample_rate: 16000", "unexpected: true"):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "config.yaml"
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load_config(path)


class GccPhatTests(unittest.TestCase):
    def test_independent_impulses_fix_positive_and_negative_delay_sign(self):
        for delay_samples in (-5, 0, 5):
            with self.subTest(delay_samples=delay_samples):
                first, second = np.zeros(128), np.zeros(128)
                first[64 + delay_samples] = 1.0
                second[64] = 1.0
                result = gcc_phat(first, second, sample_rate=16000, max_delay_seconds=10 / 16000)
                self.assertAlmostEqual(result.delay_seconds * 16000, delay_samples)
                reverse = gcc_phat(second, first, sample_rate=16000, max_delay_seconds=10 / 16000)
                self.assertAlmostEqual(reverse.delay_seconds, -result.delay_seconds)

    def test_independent_fractional_sinc_sign_and_legal_bound_endpoint(self):
        index = np.arange(512) - 256
        for delay_samples in (-2.375, 2.375, 3.125):
            with self.subTest(delay_samples=delay_samples):
                first, second = np.sinc(index - delay_samples), np.sinc(index)
                result = gcc_phat(first, second, sample_rate=16000,
                                  max_delay_seconds=abs(delay_samples) / 16000, interpolation=16)
                self.assertAlmostEqual(result.delay_seconds * 16000, delay_samples, places=10)
                self.assertLessEqual(abs(result.delay_seconds), abs(delay_samples) / 16000 + 1e-15)

    def test_non_grid_physical_bound_is_not_rounded_outward(self):
        first, second = np.zeros(128), np.zeros(128)
        first[69], second[64] = 1.0, 1.0
        bound = 2.34 / 16000
        result = gcc_phat(first, second, sample_rate=16000, max_delay_seconds=bound)
        self.assertLessEqual(abs(result.delay_seconds), bound)

    def test_silence_and_invalid_samples(self):
        self.assertIsNone(gcc_phat(np.zeros(128), np.zeros(128),
                                   sample_rate=16000, max_delay_seconds=0.001).delay_seconds)
        for first, second in ((np.zeros(31), np.zeros(31)), (np.zeros(128), np.zeros(127)),
                              (np.full(128, np.nan), np.zeros(128)),
                              (np.ones(128, dtype=complex), np.zeros(128))):
            with self.subTest(first_shape=first.shape, second_shape=second.shape):
                with self.assertRaises(ValueError):
                    gcc_phat(first, second, sample_rate=16000, max_delay_seconds=0.001)


class DirectionEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.processor = AudioProcessor(config())

    def recording(self, angle=30.0, **kwargs):
        return simulate_plane_wave(POSITIONS, angle, n_samples=1024, sample_rate=16000,
                                   band_hz=(300.0, 2500.0), seed=12, **kwargs).samples

    def test_clean_full_circle_four_mic_geometry(self):
        for angle in range(-180, 180, 30):
            with self.subTest(angle=angle):
                estimate = self.processor.estimate_window(self.recording(angle))
                self.assertTrue(estimate.valid, estimate.reason)
                self.assertLess(angular_error_deg(estimate.azimuth_deg, angle), 3.0)
                self.assertEqual(estimate.valid_pairs, 6)
                self.assertEqual(estimate.rank, 2)
                self.assertIsNotNone(estimate.condition)
                self.assertLess(estimate.residual_samples, 0.2)

    def test_geometry_translation_and_channel_permutation_preserve_azimuth(self):
        samples = self.recording(43.0)
        original = self.processor.estimate_window(samples)
        translated = np.array(POSITIONS) + [1.0, -2.0]
        translated_result = AudioProcessor(config(positions_m=translated)).estimate_window(samples)
        self.assertAlmostEqual(translated_result.azimuth_deg, original.azimuth_deg, places=10)
        permutation = np.array([2, 0, 3, 1])
        permuted = AudioProcessor(config(positions_m=np.array(POSITIONS)[permutation]))
        permuted_result = permuted.estimate_window(samples[:, permutation])
        self.assertAlmostEqual(permuted_result.azimuth_deg, original.azimuth_deg, places=10)

    def test_respeaker_six_channel_mapping_ignores_asr_and_playback_channels(self):
        samples = self.recording(-43.0)
        channel_map = (1, 2, 3, 4)  # ReSpeaker raw ch 1-4; ch 0 (ASR) and ch 5 (playback) ignored
        raw = np.full((1024, 6), np.nan, dtype=np.float32)
        raw[:, channel_map] = samples
        estimate = AudioProcessor(config(channel_indices=channel_map, classifier_channel=1)).estimate_window(raw)
        self.assertTrue(estimate.valid, estimate.reason)
        self.assertLess(angular_error_deg(estimate.azimuth_deg, -43.0), 3.0)
        self.assertEqual(estimate.pairs[0].first_channel, 1)
        self.assertEqual(estimate.pairs[0].second_channel, 2)

    def test_dc_and_silence_do_not_produce_direction(self):
        for samples in (np.zeros((1024, 4)), np.full((1024, 4), 0.25)):
            result = self.processor.estimate_window(samples)
            self.assertFalse(result.valid)
            self.assertIsNone(result.azimuth_deg)
            self.assertEqual(result.valid_pairs, 0)

    def test_dropped_channel_leaves_only_three_pairs_below_min_valid_pairs_four(self):
        samples = self.recording()
        samples[:, 0] = 0.0  # Dropping 1 of 4 mics leaves C(3,2)=3 pairs (< default min_valid_pairs=4)
        result = self.processor.estimate_window(samples)
        self.assertFalse(result.valid)
        self.assertEqual(result.valid_pairs, 3)

    def test_single_corrupted_pair_rejected_and_one_refit_recovers_direction(self):
        angle = 20.0
        direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        positions = np.array(POSITIONS)
        delays = [-(positions[i] - positions[j]) @ direction / 343.0
                  for i, j in combinations(range(4), 2)]
        delays[0] += 3.0 / 16000.0
        pair_estimates = [PairDelay(float(delay), 1.0, 1.0, 0.0) for delay in delays]
        processor = AudioProcessor(config(residual_threshold_samples=0.5))
        with patch("src.audio.processor._from_spectra", side_effect=pair_estimates) as mocked:
            result = processor.estimate_window(self.recording(angle))
        self.assertEqual(mocked.call_count, 6)
        self.assertTrue(result.valid, result.reason)
        self.assertFalse(result.pairs[0].accepted)
        self.assertEqual(result.valid_pairs, 5)
        self.assertEqual(result.rank, 2)
        self.assertLess(angular_error_deg(result.azimuth_deg, angle), 1e-9)
        self.assertLess(result.residual_samples, 1e-9)

    def test_elevation_keeps_azimuth_but_vertical_source_is_invalid(self):
        result = self.processor.estimate_window(self.recording(35.0, elevation_deg=60.0))
        self.assertTrue(result.valid, result.reason)
        self.assertAlmostEqual(result.horizontal_norm, 0.5, delta=0.05)
        vertical = self.processor.estimate_window(self.recording(35.0, elevation_deg=90.0))
        self.assertFalse(vertical.valid)
        self.assertEqual(vertical.reason, "horizontal_projection_out_of_range")


class AcousticCueAndClassifierTests(unittest.TestCase):
    def setUp(self):
        self.processor = AudioProcessor(config())
        self.samples = np.zeros((1024, 4), dtype=np.float32)

    def process(self, t_end, estimate=None, **kwargs):
        with patch.object(self.processor, "estimate_window", return_value=estimate or valid_estimate()):
            return self.processor.process_window(self.samples, t_end=t_end, **kwargs)

    def test_cue_contract_has_v143_fields_and_no_legacy_quality_or_uncertainty(self):
        self.process(0.1, valid_estimate(179.0), drone_prob=0.85)
        self.process(0.15, valid_estimate(-179.0), drone_prob=0.85)
        result = self.process(0.2, valid_estimate(180.0), drone_prob=0.85)
        cue = result.cue
        self.assertTrue(cue.valid)
        self.assertLess(angular_error_deg(cue.azimuth_deg, 180.0), 1e-10)
        self.assertEqual(cue.drone_prob, 0.85)
        self.assertEqual(cue.valid_pairs, 6)
        self.assertEqual(cue.rank, 2)
        self.assertFalse(hasattr(cue, "quality"))
        self.assertFalse(hasattr(cue, "uncertainty_deg"))

    def test_pan_tilt_motion_suppresses_doa_and_clears_history(self):
        self.process(0.1, valid_estimate(30.0))
        self.process(0.15, valid_estimate(30.0))
        suppressed = self.processor.process_window(self.samples, t_end=0.2, motion_active=True)
        self.assertFalse(suppressed.estimate.valid)
        self.assertEqual(suppressed.estimate.reason, "pan_tilt_moving")
        self.assertFalse(suppressed.cue.valid)
        # History was cleared so the very next stationary window is not immediately ready.
        after = self.process(0.3, valid_estimate(30.0))
        self.assertFalse(after.cue.valid)

    def test_cue_publications_never_exceed_ten_hz(self):
        emitted = []
        for index in range(1, 32):
            result = self.process(index / 100.0 + 0.1)
            if result.cue is not None:
                emitted.append(result.cue)
        self.assertTrue(all(b.t_end - a.t_end >= 0.1 - 1e-9 for a, b in zip(emitted, emitted[1:])))

    def test_log_mel_cnn_and_temporal_overlap_fusion(self):
        extractor = LogMelExtractor(sample_rate=16000, use_torchaudio=False)
        model = DroneAudioCNN()
        clf = AudioClassifier(model=model, sample_rate=16000, window_seconds=0.5, threshold=0.70, smoothing_windows=2)
        waveform = np.sin(2 * np.pi * 400.0 * np.arange(8000) / 16000.0).astype(np.float32)
        out = clf.predict_window(waveform, t_start=0.5, t_end=1.0)
        self.assertTrue(0.0 <= out.drone_prob <= 1.0)
        feat = extractor(torch.from_numpy(waveform))
        self.assertEqual(feat.ndim, 4)
        self.assertEqual(feat.shape[1], 1)
        self.assertEqual(feat.shape[2], 64)

        doa_cue = AcousticCue(0.90, 0.964, None, 25.0, 6, 2, 1.4, 0.05, True)
        fused_ok = fuse_cue_with_classification(doa_cue, out)
        self.assertTrue(fused_ok.valid)
        self.assertEqual(fused_ok.drone_prob, out.drone_prob)
        self.assertAlmostEqual(fused_ok.t_start, 0.90)
        self.assertAlmostEqual(fused_ok.t_end, 0.964)

        non_overlap = AudioClassification(0.0, 0.5, 0.9, 0.9, True)
        fused_bad = fuse_cue_with_classification(doa_cue, non_overlap)
        self.assertFalse(fused_bad.valid)
        self.assertIsNone(fused_bad.drone_prob)

    def test_audio_window_buffer_and_explicit_device_id_guard(self):
        with self.assertRaises(ValueError):
            ReSpeakerCapture(device_id=None)  # type: ignore[arg-type]
        hostapis = [{"name": "MME"}, {"name": "Windows DirectSound"}, {"name": "Windows WASAPI"}]
        fake_devs = [
            {"name": "ReSpeaker 4 Mic Array (UAC1.0)", "hostapi": 0, "max_input_channels": 2},
            {"name": "Mikrofon (A4tech FHD 1080P PC Camera)", "hostapi": 2, "max_input_channels": 6},
            {"name": "ReSpeaker 4 Mic Array (UAC1.0)", "hostapi": 2, "max_input_channels": 6},
        ]
        self.assertEqual(
            resolve_audio_device_id("ReSpeaker 4 Mic Array", min_channels=6, devices=fake_devs, hostapis=hostapis),
            2,
        )
        with self.assertRaises(ValueError):
            resolve_audio_device_id(None, devices=fake_devs, hostapis=hostapis)
        with self.assertRaises(ValueError):
            resolve_audio_device_id("A4tech", min_channels=6, devices=fake_devs, hostapis=hostapis)
        buf = AudioWindowBuffer(window_size=1024, hop_size=512, channels=6, sample_rate=16000)
        b1 = AudioBlock(np.zeros((512, 6), dtype=np.float32), 0.0, 512 / 16000)
        b2 = AudioBlock(np.zeros((512, 6), dtype=np.float32), 512 / 16000, 1024 / 16000)
        self.assertEqual(buf.push(b1), [])
        ready = buf.push(b2)
        self.assertEqual(len(ready), 1)
        self.assertEqual(ready[0][0].shape, (1024, 6))
        self.assertAlmostEqual(ready[0][2], 1024 / 16000)
        # Simulate Windows WASAPI burst callback delivering two blocks with the exact same monotonic tick.
        b3 = AudioBlock(np.zeros((512, 6), dtype=np.float32), 512 / 16000, 1024 / 16000)
        ready_burst = buf.push(b3)
        self.assertEqual(len(ready_burst), 1)
        self.assertGreater(ready_burst[0][2], ready[0][2])
        self.assertLess(ready_burst[0][1], ready_burst[0][2])

    def test_circular_error_uses_shortest_distance(self):
        self.assertEqual(angular_error_deg(-179.0, 179.0), 2.0)
        self.assertEqual(angular_error_deg(180.0, -180.0), 0.0)


if __name__ == "__main__":
    unittest.main()
