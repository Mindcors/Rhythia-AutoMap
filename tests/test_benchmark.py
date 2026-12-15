import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile

import numpy as np
import soundfile as sf

import benchmark
import rhythia_automap as am
from chart_metrics import chart_metrics, density_sections, timing_f1


def rhm(points, audio=b'ogg', slot=3):
    meta = dict(Difficulty=slot, AudioFileName='external.ogg',
                Notes=[dict(Time=t, X=x, Y=y) for t, x, y in points])
    result = io.BytesIO()
    with zipfile.ZipFile(result, 'w') as archive:
        archive.writestr('map', json.dumps(meta))
        archive.writestr('audio', audio)
    return result.getvalue()


class BenchmarkTests(unittest.TestCase):
    def test_sspm_roundtrip(self):
        meta = dict(LegacyId='auto', Title='test', SongName='track', Mappers=['Auto'],
                    Duration=3000, Difficulty=3, CustomDifficultyName='test chart',
                    Notes=[dict(Time=100, X=2, Y=0), dict(Time=200, X=1, Y=0)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.sspm'
            am.write_sspm(path, meta, b'audio content')
            slot, points, audio = benchmark.read_chart(path.read_bytes())
        self.assertEqual(slot, 3)
        self.assertEqual(audio, b'audio content')
        np.testing.assert_array_equal(points, [[100, 2, 0], [200, 1, 0]])

    def test_sspm_float_note_and_non_note_marker(self):
        header = bytearray(128)
        header[:6] = b'SS+m\x02\x00'
        struct.pack_into('<IIB', header, 34, 2, 3, 3)
        definitions = b'\x02\x08\x00ssp_note\x01\x07\x00\x07\x00ssp_bpm\x01\x01\x00'
        markers = (struct.pack('<IBBff', 100, 0, 1, .5, -.5)
                   + struct.pack('<IBB', 0, 1, 1)
                   + struct.pack('<IBBBB', 450, 0, 0, 1, 1))
        struct.pack_into('<QQ', header, 64, 128, 3)
        struct.pack_into('<4Q', header, 96, 131, len(definitions),
                         131 + len(definitions), len(markers))
        data = bytes(header) + b'ogg' + definitions + markers
        slot, points, audio = benchmark.read_chart(data)
        self.assertEqual((slot, audio), (3, b'ogg'))
        np.testing.assert_array_equal(points, [[100, .5, -.5], [450, 1, 1]])
        with self.assertRaises(ValueError):
            benchmark.read_chart(data[:-1])

    def test_split_is_deterministic_by_density_not_extension_or_archive_order(self):
        samples = io.BytesIO()
        sf.write(samples, np.zeros(8000), 8000, format='WAV')
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive:
            for n in range(10, 0, -1):
                points = [(80*i, 1, 1) for i in range(n)]
                archive.writestr(f'{n}.sspm', rhm(points, samples.getvalue()))
            archive.writestr('other.rhm', rhm([(0, 1, 1)], slot=4))
        with zipfile.ZipFile(buffer) as archive:
            split = benchmark.split_collection(archive)
        self.assertEqual(split['control'], ['3.sspm', '8.sspm'])
        self.assertEqual(len(split['tune']), 8)
        self.assertTrue(set(split['tune']).isdisjoint(split['control']))

    def test_unique_times_one_to_one_without_offset_fit(self):
        self.assertEqual(timing_f1([0, 0, 100], [40, 60]), 1.)
        self.assertAlmostEqual(timing_f1([15, 60], [40]), 2/3)
        self.assertEqual(timing_f1([0, 100], [41, 141]), 0.)

    def test_metrics_ignore_fractional_steps_and_count_silence(self):
        points = np.array([[0, 0, 0], [90, 1, 0], [180, 2, 0], [180, 2, 1],
                           [470, .5, -.5], [720, 1, 1], [8000, 1, 1]])
        m = chart_metrics(points, 10)
        self.assertEqual(m['events'], 6)
        self.assertEqual(m['fast_unit_step_share'], 1.)
        self.assertEqual(m['wide_step_share'], 0.)
        self.assertEqual(m['longest_fast_run'], 3)
        self.assertEqual(m['peak_one_second_nps'], 5)
        sections = density_sections(np.unique(points[:, 0]), 10)
        self.assertEqual([s['notes'] for s in sections], [5, 0, 1])
        self.assertEqual(sections[-1]['nps'], .5)
        self.assertIsNone(chart_metrics(points[:1], 10)['fast_unit_step_share'])

    def test_check_does_not_pass_without_any_bursts(self):
        points = np.array([[0, 0, 0], [250, 1, 0], [500, 2, 0]])
        result = benchmark.summarize([benchmark.compare(points, points, 1.)])
        self.assertFalse(result['passed']['fast_unit_step_share'])
        self.assertFalse(result['passed']['all_fast_steps'])
