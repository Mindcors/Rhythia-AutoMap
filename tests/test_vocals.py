import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

import rhythia_automap as automap
from vocals import vocal_events


SR, HOP = 22050, 128
T = np.arange(2 * SR) / SR


def vowel(f0, starts, duration):
    phase = 2 * np.pi * np.cumsum(np.broadcast_to(f0, T.shape)) / SR
    weights = (.32, .24, .18, .12, .08, .06)
    wave = sum(w * np.sin(k * phase) for k, w in enumerate(weights, 1))
    envelope = np.zeros_like(T)
    for start in starts:
        edge = np.minimum(T - start, start + duration - T)
        envelope += .5 - .5 * np.cos(np.pi * np.clip(edge / .005, 0, 1))
    return (wave * envelope).astype(np.float32)


class VocalTests(unittest.TestCase):
    def test_fast_syllables_at_the_same_pitch(self):
        starts = .22 + .17 * np.arange(10)
        times, confidence, changes = vocal_events(vowel(155, starts, .11), SR, HOP)
        self.assertEqual(times.ndim, 1)
        self.assertEqual(times.shape, confidence.shape)
        self.assertEqual(times.shape, changes.shape)
        self.assertTrue(np.all((confidence >= 0) & (confidence <= 1)))
        matches = np.abs(starts[:, None] - times) < .045
        self.assertGreaterEqual(matches.any(axis=1).sum(), 8)
        self.assertLessEqual(len(times), len(starts) + 1)

    def test_connected_notes_track_pitch_in_both_directions(self):
        pitch = np.where(T < .7, 180, np.where(T < 1.2, 240, 200))
        times, _, changes = vocal_events(vowel(pitch, [.2], 1.5), SR, HOP)
        self.assertTrue(np.any((np.abs(times - .7) < .07) & (changes > 2)))
        self.assertTrue(np.any((np.abs(times - 1.2) < .07) & (changes < -1)))

    def test_shallow_vibrato_does_not_retrigger_the_vowel(self):
        pitch = 190 * (1 + .015 * np.sin(2 * np.pi * 5 * T))
        times, _, _ = vocal_events(vowel(pitch, [.2], 1.5), SR, HOP)
        self.assertFalse(np.any((times > .35) & (times < 1.6)))

    def test_percussive_noise_has_no_vocal_events(self):
        noise = np.random.default_rng(42).normal(0, .18, len(T))
        signal = noise * np.exp(-80 * (T % .25))
        times, _, _ = vocal_events(signal.astype(np.float32), SR, HOP)
        self.assertEqual(len(times), 0)

    def test_syllables_with_a_louder_backing_track(self):
        starts = .22 + .17 * np.arange(10)
        backing = .55 * np.sin(2 * np.pi * 95 * T) * np.exp(-30 * (T % .25))
        backing += .18 * np.sin(2 * np.pi * 330 * T) + .12 * np.sin(2 * np.pi * 520 * T)
        mixed = backing + .4 * vowel(380, starts, .11)
        hits, _, _ = vocal_events(mixed.astype(np.float32), SR, HOP)
        self.assertGreaterEqual((abs(hits - starts[:, None]) < .04).any(axis=1).sum(), 8)

    def test_stem_adds_accents_without_doubling_hits_or_moving_beats(self):
        starts = [.25, .58, 1.25, 1.58]
        stem = vowel(170, starts, .13)
        mix = (.4 * np.sin(2 * np.pi * 95 * T)).astype(np.float32)
        plain = automap.analyze(mix, 120, 250, detect_vocals=False)
        analysis = automap.analyze(mix, 120, 250, vocal_stem=stem)
        np.testing.assert_array_equal(analysis['beats'], plain['beats'])
        easy = automap.settings(2, 1, None)
        self.assertEqual(automap.select_times(analysis, easy, 0), automap.select_times(plain, easy, 0))
        cfg = automap.settings(8, 1, None)
        times = automap.select_times(analysis, cfg, 0)
        self.assertGreater(len(times), len(automap.select_times(plain, cfg, 0)))
        for start in starts:
            self.assertEqual(sum(abs(ms - start * 1000) < 60 for ms in times), 1)
        self.assertGreaterEqual(np.diff(times).min(), 42)

    def test_cli_uses_stem_for_analysis_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'chart'
            song = Path(tmp) / 'mix.wav'
            stem = Path(tmp) / 'voice.wav'
            sf.write(song, .4 * np.sin(2 * np.pi * 95 * T), SR)
            sf.write(stem, vowel(210, [.3, .6, 1.4], .15), SR)
            argv = ['rhythia_automap.py', str(song), '--out', str(out), '--bpm', '120',
                    '--vocal-stem', str(stem)]
            with patch.object(sys, 'argv', argv):
                self.assertEqual(automap.main(), 0)
            report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['vocal_analysis'], 'stem')
            self.assertEqual(report['vocal_stem'], stem.name)
            self.assertEqual(report['vocal_events'], 3)
            audio, sr = automap.read_audio_blocks(str(out / 'audio.ogg'))
            peak = np.argmax(abs(np.fft.rfft(audio[:, 0]))) * sr / len(audio)
            self.assertAlmostEqual(peak, 95, delta=1)

    def test_pitch_direction_steers_the_path_without_changing_times(self):
        cfg = automap.settings(5, 1, None)
        times = list(range(200, 10000, 200))
        steps = np.tile([4., -4.], 25)[:len(times)]
        analysis = dict(vocal_times=np.array(times) / 1000,
                        vocal_scores=np.ones(len(times)), pitch_changes=steps)
        notes = automap.place_notes(times, cfg, 42, analysis)
        self.assertEqual([n['Time'] for n in notes], times)
        dy = np.diff([n['Y'] for n in notes])
        self.assertLess(np.mean(np.sign(steps[1:]) * dy), -.25)
