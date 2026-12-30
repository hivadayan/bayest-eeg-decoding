"""Synthetic and metadata checks that run without downloading EEG archives."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import control_analyses as controls
import decode_incorrect
import decode_stimulus as decoder
import infer_decoding
import temporal_generalization
from fit_neural_behavior_random_slopes import pool_slopes
from preprocess_eeg import EOG_CHANNELS, ORIGINAL_HZ, WARMUP, WINDOWS


class AnalysisTests(unittest.TestCase):
    def test_matched_auc(self):
        decoder.check_scoring()

    def test_error_auc(self):
        decode_incorrect.check_scoring()

    def test_temporal_generalization(self):
        temporal_generalization.check_methods()

    def test_permutation_and_cluster_methods(self):
        infer_decoding.check_methods()

    def test_random_slope_interval_does_not_shrink_at_zero_heterogeneity(self):
        slopes = pd.DataFrame({"recording_id": ["s01", "s02", "s03"], "outcome": ["log_rt"] * 3,
                               "term": ["stim_objective_z"] * 3, "estimate": [-.1, 0, .1],
                               "standard_error": [1.] * 3})
        fit = pool_slopes(slopes, 3).iloc[0]
        self.assertEqual(fit.between_participant_sd, 0)
        margin = t.ppf(.975, 2) / np.sqrt(3)
        np.testing.assert_allclose([fit.estimate, fit.ci_low, fit.ci_high], [0, -margin, margin])

    def test_frozen_labels_and_block_folds(self):
        config = json.loads((ROOT / "ANALYSIS_CONFIG.json").read_text())
        config["fold_manifest"] = ROOT / config["fold_manifest"]
        manifest = decoder.load_manifest(config)
        self.assertEqual(len(manifest), 50389)
        self.assertEqual(manifest.recording_id.nunique(), 33)
        self.assertEqual(manifest.error.sum(), 5446)
        self.assertEqual(set(manifest.diffOri), {-30, -15, 15, 30})

    def test_checkpoint_signature_uses_content_not_checkout_time(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "epochs.npz"
            path.write_bytes(b"original")
            expected = decoder.input_signature(b"config", [path])
            os.utime(path, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
            self.assertEqual(expected, decoder.input_signature(b"config", [path]))
            path.write_bytes(b"modified")
            os.utime(path, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
            self.assertNotEqual(expected, decoder.input_signature(b"config", [path]))

    def test_forward_pattern_tracks_score_direction_and_units(self):
        raw = np.array([[-2., 2.], [0., -4.], [2., 2.]])
        score = 3 + 7 * raw[:, 0]
        expected = [np.sqrt(8/3), 0]
        np.testing.assert_allclose(controls.activation_pattern(raw, score), expected)
        np.testing.assert_allclose(controls.activation_pattern(raw, -score), -np.asarray(expected))
        with self.assertRaisesRegex(ValueError, "Degenerate choice score"):
            controls.activation_pattern(raw, np.ones(3))

    def test_eog_extraction_filters_spans_independently(self):
        span_size = WARMUP + 2048
        raw_data = np.zeros((4, 2 * span_size))
        raw_data[0, :span_size] = 4e-6 * np.sin(2 * np.pi * 9 * np.arange(span_size) / ORIGINAL_HZ)
        raw_data[3, :span_size] = -2 * raw_data[0, :span_size]

        class FakeRaw:
            info = {"sfreq": ORIGINAL_HZ}
            ch_names = EOG_CHANNELS
            n_times = 2 * span_size

            def get_data(self, picks, start, stop):
                np.testing.assert_array_equal(picks, EOG_CHANNELS)
                return raw_data[:, start:stop]

        spans = pd.DataFrame({"eeg_segment_id": [0, 1], "start_sample": [0, span_size],
                              "stop_sample_exclusive": [span_size, 2 * span_size]})
        anchors = np.array([WARMUP + 512, span_size + WARMUP + 512])
        # Reverse the manifest row order to check that each epoch returns to its trial.
        rows = pd.DataFrame({"eeg_segment_id": [1, 0], "onset_sample": anchors[::-1],
                             "estimated_response_sample": anchors[::-1] + 576})
        epochs = controls.extract_eog(FakeRaw(), spans, rows)
        for alignment, data in epochs.items():
            self.assertEqual(data.shape, (2, 2, len(WINDOWS[alignment])))
            np.testing.assert_array_equal(data[0], 0)
            self.assertGreater(np.abs(data[1, 0]).max(), .1)
            np.testing.assert_allclose(data[1, 1], -2 * data[1, 0], atol=1e-6)
        rows.loc[0, "onset_sample"] = span_size
        with self.assertRaisesRegex(ValueError, "crosses a boundary or warmup"):
            controls.extract_eog(FakeRaw(), spans, rows)


if __name__ == "__main__":
    unittest.main()
