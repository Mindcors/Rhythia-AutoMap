import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import soundfile as sf

import rhythia_automap as automap


class GenerationTests(unittest.TestCase):
    def test_beginner_moves_one_cell_when_there_is_time(self):
        times = list(range(0, 8000, 1000))
        cfg = automap.settings(1, 1, None)
        notes = automap.place_notes(times, cfg, 42)

        for first, second in zip(notes, notes[1:]):
            self.assertEqual(math.hypot(first['X'] - second['X'], first['Y'] - second['Y']), 1)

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
