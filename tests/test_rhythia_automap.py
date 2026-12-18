import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import imageio_ffmpeg
import numpy as np
import soundfile as sf

import rhythia_automap as automap


class GenerationTests(unittest.TestCase):
    @staticmethod
    def pulses(times, duration, frequencies=(110, 850)):
        sr = automap.SR
        signal = np.zeros(round(duration * sr), dtype=np.float32)
        t = np.arange(round(.08 * sr)) / sr
        for i, time in enumerate(times):
            start = round(time * sr)
            freq = frequencies[i % len(frequencies)]
            signal[start:start + len(t)] += np.sin(2 * np.pi * freq * t) * np.exp(-40 * t)
        return signal

    def test_normal_plus_captures_fast_accents_with_or_without_a_manual_grid(self):
        hits = np.arange(.137, 9.6, .125)
        signal = self.pulses(hits, 10)
        for bpm, offset in [(120, 137), (None, None)]:
            with self.subTest(bpm=bpm):
                analysis = automap.analyze(signal, bpm, offset)
                cfg = automap.settings(5, 1, None)
                times = np.array(automap.select_times(analysis, cfg, 0))
                errors = np.abs(times[:, None] - hits * 1000)
                self.assertGreaterEqual(np.mean(errors.min(axis=0) < 16), .95)
                self.assertLess(errors.min(axis=1).max(), 16)
                self.assertGreaterEqual(np.diff(times).min(), math.ceil(1000 / cfg['max_nps']))

    def test_streams_follow_attacks_and_rest_during_silence(self):
        hits = np.r_[np.arange(.2, 3, .25), np.arange(5.2, 8, .25)]
        signal = self.pulses(hits, 8.5)
        analysis = automap.analyze(signal, 120, 200)
        times = automap.select_times(analysis, automap.settings(8, 1, None), 0)
        self.assertEqual(times, np.rint(hits * 1000).astype(int).tolist())

    def test_syncopation_is_not_dragged_to_a_nearby_empty_grid_slot(self):
        hits = np.array([.5, .787, 1, 1.287, 1.5, 1.787, 2, 2.287])
        signal = self.pulses(hits, 3)
        analysis = automap.analyze(signal, 120, 0)
        times = automap.select_times(analysis, automap.settings(5, 1, None), 0)
        np.testing.assert_allclose(times, hits * 1000, atol=16)

    def test_one_attack_near_a_beat_does_not_become_two_notes(self):
        hits = np.arange(.28, 8, .5)
        analysis = automap.analyze(self.pulses(hits, 8), 120, 250)
        times = automap.select_times(analysis, automap.settings(10, 1, None), 0)
        np.testing.assert_allclose(times, hits * 1000, atol=12)

    def test_low_density_skips_even_strong_beats(self):
        hits = np.arange(.25, 8, .5)
        analysis = automap.analyze(self.pulses(hits, 8), 120, 250)
        times = automap.select_times(analysis, automap.settings(5, .25, None), 0)
        self.assertEqual(times, list(range(250, 8000, 2000)))

    def test_gap_limit_keeps_two_strong_hits_around_a_peak(self):
        self.assertEqual(automap.spaced_notes({100: 2., 170: 3., 240: 2.}, 100), [100, 240])

    def test_beginner_moves_one_cell_when_there_is_time(self):
        times = list(range(0, 8000, 1000))
        cfg = automap.settings(1, 1, None)
        notes = automap.place_notes(times, cfg, 42)

        for first, second in zip(notes, notes[1:]):
            self.assertEqual(math.hypot(first['X'] - second['X'], first['Y'] - second['Y']), 1)

    def test_equal_tempo_does_not_imply_equal_paths_or_repeated_loops(self):
        hits = np.arange(.2, 16, .5)
        times = np.rint(hits * 1000).astype(int).tolist()

        def path(freq, difficulty, seed):
            analysis = automap.analyze(self.pulses(hits, 16, (freq,)), 120, 200)
            notes = automap.place_notes(times, automap.settings(difficulty, 1, None), seed, analysis)
            return [(n['X'], n['Y']) for n in notes]

        first = path(110, 3, 42)
        self.assertEqual(first, path(110, 3, 42))
        for other in (path(880, 3, 42), path(110, 4, 42), path(110, 3, 43)):
            self.assertGreater(sum(a != b for a, b in zip(first, other)), len(hits) // 2)
        self.assertFalse(any(first[i:i+4] == first[i+4:i+8] == first[i+8:i+12]
                             for i in range(len(first) - 11)))

    def test_stream_bursts_follow_accents_and_avoid_quiet_sections(self):
        frame_times = np.arange(0, 10, automap.HOP / automap.SR)
        onsets = np.array([1.53125, 1.59375])
        onset_frames = np.rint(onsets * automap.SR / automap.HOP).astype(int)
        env = np.zeros_like(frame_times)
        env[onset_frames] = 2
        analysis = dict(frame_times=frame_times, env=env,
                        rms=np.where(frame_times < 6, 1., .1),
                        beats=np.arange(0, 10, .5), onsets=onsets, duration=10)

        times = automap.select_times(analysis, automap.settings(10, 1, None), 0)

        self.assertIn(1531, times)
        self.assertIn(1594, times)
        self.assertNotIn(2031, times)
        self.assertEqual([t for t in times if 7000 <= t < 8000], [7000, 7500])
        self.assertGreaterEqual(min(np.diff(times)), math.ceil(1000 / 48))

    def test_easy_profiles_keep_their_beat_spacing(self):
        frame_times = np.arange(0, 4, automap.HOP / automap.SR)
        beats = np.arange(0, 4, .5)
        analysis = dict(frame_times=frame_times, env=np.ones_like(frame_times),
                        rms=np.ones_like(frame_times), beats=beats, onsets=beats, duration=4)

        self.assertEqual(automap.select_times(analysis, automap.settings(1, 1, None), 0),
                         list(range(0, 4000, 1000)))
        self.assertEqual(automap.select_times(analysis, automap.settings(2, 1, None), 0),
                         list(range(0, 4000, 500)))

    def test_note_offset_preserves_accent_driven_positions(self):
        times = list(range(0, 2000, 80))
        frames = np.arange(0, 3, automap.HOP / automap.SR)
        analysis = dict(frame_times=frames, beats=np.arange(0, 3, .5),
                        rms=np.ones_like(frames), env=np.sin(frames * 10) ** 2)
        cfg = automap.settings(8, 1, None)
        before = automap.place_notes(times, cfg, 42, analysis)
        shift = 180

        after = automap.place_notes([t + shift for t in times], cfg, 42, analysis, shift)

        self.assertEqual(after, [dict(n, Time=n['Time'] + shift) for n in before])

    def test_styles_keep_tight_streams_within_cursor_limits(self):
        times = list(range(0, 1500, 65))
        for style in automap.STYLES:
            with self.subTest(style=style):
                cfg = automap.settings(7, 1, None, style)
                notes = automap.place_notes(times, cfg, 42)

                self.assertEqual(notes, automap.place_notes(times, cfg, 42))
                self.assertEqual([n['Time'] for n in notes], times)
                self.assertTrue(all((n['X'], n['Y']) in automap.KEYS.values() for n in notes))
                limit = min(cfg['max_jump'], cfg['speed'] * .065)
                for a, b in zip(notes, notes[1:]):
                    self.assertLessEqual(math.hypot(b['X'] - a['X'], b['Y'] - a['Y']), limit)

    def test_mp4_audio_named_mp3_without_system_ffmpeg(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'трек long-name.mp3'
            subprocess.run([
                imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-nostdin',
                '-f', 'lavfi', '-i', 'sine=duration=2', '-c:a', 'aac',
                '-movflags', '+dash', '-f', 'mp4', str(source),
            ], check=True, timeout=30)
            with patch.object(automap.shutil, 'which', return_value=None):
                samples, audio = automap.load_audio(source)

            self.assertTrue(audio.startswith(b'OggS'))
            self.assertAlmostEqual(len(samples) / automap.SR, 2, delta=.05)

    def test_fresh_runs_and_replay_from_the_exported_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'source.wav'
            sf.write(source, self.pulses(np.arange(.2, 8, .125), 8.1), automap.SR)

            def generate(name, audio, *options):
                out = root / name
                args = ['automap', str(audio), '-o', str(out), '--bpm', '120',
                        '--beat-offset-ms', '200', '--no-vocals', *options]
                with patch.object(sys, 'argv', args):
                    self.assertEqual(automap.main(), 0)
                report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
                with zipfile.ZipFile(out / 'map.rhm') as archive:
                    return report['seed'], json.loads(archive.read('map'))['Notes']

            with patch.object(automap.secrets, 'randbits', side_effect=[13, 22]):
                first = generate('a', source)
                other = generate('b', source)
                saved = root / 'a' / 'audio.ogg'
                replay = generate('replay', saved, '--seed', str(first[0]))
            self.assertEqual((first[0], other[0]), (13, 22))
            self.assertNotEqual(first[1], other[1])
            self.assertEqual(first, replay)
            self.assertEqual(saved.read_bytes(), (root / 'replay' / 'audio.ogg').read_bytes())

    def test_cli_exports_map_and_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / 'test audio.wav'
            out = Path(folder) / 'test map'
            sr = automap.SR
            signal = np.zeros(sr * 4)
            t = np.arange(sr // 10) / sr
            pulse = np.sin(2 * np.pi * 110 * t) * np.exp(-t * 30)
            for start in range(0, len(signal), sr // 2):
                signal[start:start + len(pulse)] = pulse
            sf.write(audio, signal, sr)

            result = subprocess.run(
                [sys.executable, str(Path(automap.__file__)), str(audio), '--out', str(out),
                 '--bpm', '120', '--style', 'flow', '--preview'],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual({p.name for p in out.iterdir()}, {
                'map.rhm', 'map.sspm', 'ssqe_raw.txt', 'audio.ogg', 'report.json', 'preview.ogg',
            })
            report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
            with zipfile.ZipFile(out / 'map.rhm') as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(archive.read('audio'), (out / 'audio.ogg').read_bytes())
                notes = json.loads(archive.read('map'))['Notes']
            self.assertGreater(len(notes), 0)
            self.assertEqual(report['notes'], len(notes))
            self.assertEqual(report['estimated_bpm'], 120)
            self.assertTrue((out / 'map.sspm').read_bytes().startswith(b'SS+m'))
            self.assertAlmostEqual(sf.info(out / 'preview.ogg').duration, 4)


if __name__ == '__main__':
    unittest.main()
