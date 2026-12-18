import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

import rhythia_automap as am
import movement
from chart_metrics import chart_metrics, note_array, timing_f1
from movement import SYMMETRIES
from rhythm import attack_lead_ms, pulse_grid, song_sections


def track(hits, duration, bpm=120., offset=.2):
    frames = np.arange(0., duration, am.HOP / am.SR)
    env = np.zeros_like(frames)
    indices = np.rint(np.asarray(hits) * am.SR / am.HOP).astype(int)
    env[indices] = 2.
    analysis = dict(env=env, frame_times=frames, onsets=frames[indices],
                    rms=np.ones_like(frames), beats=np.arange(offset, duration, 60 / bpm),
                    bpm=bpm, manual_grid=True, duration=duration)
    analysis['pulses'], analysis['tempo_regions'] = pulse_grid(analysis)
    return analysis


class AutoTimingTests(unittest.TestCase):
    def test_sustained_audio_uses_manual_beat_and_keeps_vocal_entries(self):
        a = track([.005, 3.99], 4)
        cfg = am.settings(5, 1., None)
        beats = list(range(200, 4000, 500))
        self.assertEqual(am.select_times(a, cfg, 0), beats)
        a.update(vocal_times=np.array([.205, .53, 1.195, 1.53]),
                 vocal_scores=np.ones(4), pitch_changes=np.zeros(4))
        self.assertEqual(am.select_times(a, cfg, 0), sorted(beats + [530, 1530]))

    def test_quiet_phrase_keeps_local_accents_without_filling_every_pulse(self):
        a = track(np.arange(.2, 8, .25), 8)
        a['env'] *= .15
        a['rms'][:len(a['rms'])//2] = .25
        j = np.searchsorted(a['frame_times'], 1.2)
        a['env'][j] = .57
        times = am.select_times(a, am.settings(5, 1., None), 0)
        self.assertIn(1200, times)
        self.assertNotIn(950, times)
        self.assertNotIn(1450, times)

    def test_swing_triplets_and_independent_offbeats(self):
        for hits in (np.arange(.2, 8, 1/6),
                     np.sort(np.r_[np.arange(.2, 8, .5), np.arange(.2 + 1/3, 8, .5)]),
                     np.arange(.325, 8, .25)):
            with self.subTest(first=hits[:3]):
                a = track(hits, 8.1)
                times = am.select_times(a, am.settings(5, 1., None), 0)
                np.testing.assert_allclose(times, hits * 1000, atol=8)

    def test_recurring_soft_triplets_win_over_a_weaker_straight_backing(self):
        hits = np.arange(.2, 8, .125)
        backing = np.arange(.2 + .1875, 8, .375)
        a = track(np.sort(np.r_[hits, backing]), 8.1, 160)
        for times, level in [(hits[1::3], .71), (hits[2::3], .77), (backing, .38)]:
            a['env'][np.rint(times * am.SR / am.HOP).astype(int)] = level
        times = am.select_times(a, am.settings(5, 1., None), 0, seed=42)
        self.assertGreater(timing_f1(hits * 1000, times, 6), .95)

    def test_automatic_clock_follows_a_tempo_change(self):
        hits = np.r_[np.arange(.2, 12, .25), np.arange(12.2, 24, .175)]
        audio = np.zeros(25 * am.SR, dtype=np.float32)
        t = np.arange(round(.07 * am.SR)) / am.SR
        click = np.sin(2 * np.pi * 440 * t) * np.exp(-50 * t)
        for hit in hits:
            i = round(hit * am.SR)
            audio[i:i+len(t)] += click
        a = am.analyze(audio, None, None, detect_vocals=False)
        periods = [region['pulse_ms'] for region in a['tempo_regions']]
        self.assertAlmostEqual(periods[0], 250, delta=2)
        self.assertAlmostEqual(periods[-1], 175, delta=2)
        times = am.select_times(a, am.settings(5, 1., None), 0)
        self.assertGreater(timing_f1(hits * 1000, times, 16), .96)

    def test_bursts_need_both_accents_and_energy(self):
        base = np.arange(.2, 12, .18)
        accents = base[(base > 2) & (base < 10)] + .09
        a = track(np.sort(np.r_[base, accents]), 12.2, 60 / .36)
        a['rms'][a['frame_times'] > 6] = .08
        cfg = am.settings(5, 1., None)
        t = np.array(am.select_times(a, cfg, 0))
        fast = np.diff(t) < 100
        self.assertGreater(fast.sum(), 4)
        self.assertTrue(np.all((t[:-1][fast] > 2000) & (t[:-1][fast] < 6500)))
        self.assertTrue(all(len(run) <= 7 for run in np.split(t, np.where(~fast)[0]+1)))
        self.assertTrue(np.all(np.diff(t)[fast] == 90))
        capped = am.select_times(a, am.settings(5, 1., 10.), 0)
        self.assertGreaterEqual(min(np.diff(capped)), 100)

    def test_dense_auto_keeps_even_streams_through_weaker_hits(self):
        hits = np.arange(.2, 8.2, .05)
        a = track(hits, 8.25, 150)
        a['env'][np.searchsorted(a['frame_times'], a['onsets'][7::16])] = .08
        between = np.arange(.226, 8, .4)
        a['onsets'] = np.sort(np.r_[a['onsets'], between])
        a['env'][np.searchsorted(a['frame_times'], between)] = .58
        expected = np.rint(hits * 1000)
        for d in (8, 8.5, 9, 10):
            with self.subTest(level=d):
                times = am.select_times(a, am.settings(d, 1, None), 0)
                self.assertGreater(timing_f1(expected, times, 3), .96)
                self.assertGreater(np.mean(np.diff(times) == 50), .95)

    def test_adaptive_subdivisions_respect_breaks_and_user_limits(self):
        hits = np.arange(.2, 12.2, .05)
        a = track(hits, 12.25, 150)
        ft = a['frame_times']
        a['rms'][(ft > 4) & (ft < 8)] = .09
        a['rms'][(ft > 5) & (ft < 7)] = 0
        for d in (5, 6, 7, 8, 9, 10):
            with self.subTest(level=d):
                cfg = am.settings(d, 1., None)
                t = np.array(am.select_times(a, cfg, 0))
                self.assertFalse(np.any((t >= 5050) & (t < 6960)))
                if d >= 8:
                    self.assertLess(np.sum((t >= 4100) & (t < 5000)),
                                    np.sum((t >= 2100) & (t < 3000)))
                for cap in (4, 9.5, 14, 23.8):
                    shifted = am.select_times(a, am.settings(d, 1, cap), -35)
                    self.assertGreaterEqual(min(np.diff(shifted)), math.ceil(1000 / cap))
                    self.assertGreaterEqual(shifted[0], 0)
                    self.assertLess(shifted[-1], 12250)

    def test_high_difficulty_sparse_attacks_do_not_create_streams(self):
        hits = np.arange(.2, 8, .4)
        a = track(hits, 8.1, 150)
        for d in (7, 8, 9, 10):
            self.assertEqual(am.select_times(a, am.settings(d, 1., None), 0),
                             np.rint(hits * 1000).astype(int).tolist())

    def test_constant_backing_does_not_turn_into_a_fast_run(self):
        hits = np.arange(.2, 8, .2)
        a = track(hits, 8.1, 150)
        a['env'] = np.maximum(.7, a['env'])
        for d in (5, 7, 8, 9, 10):
            self.assertEqual(am.select_times(a, am.settings(d, 1., None), 0, seed=3),
                             np.rint(hits * 1000).astype(int).tolist())

    def test_triplet_and_sung_midpoint_do_not_collide_with_a_fast_stream(self):
        hits = np.sort(np.r_[np.arange(.2, 4, .05), np.arange(.2 + .2/3, 4, .2)])
        a = track(hits, 4.1, 150)
        a.update(onsets=hits, vocal_times=np.arange(.3, 4, .2), vocal_scores=np.ones(19))
        for d in (8, 9, 10):
            cfg = am.settings(d, 1, None)
            times = am.select_times(a, cfg, 0)
            self.assertGreaterEqual(min(np.diff(times)), math.ceil(1000 / cfg['max_nps']))

    def test_fast_regular_hits_choose_the_matching_subdivision(self):
        for division in (3, 4, 6, 8):
            with self.subTest(division=division):
                hits = np.arange(.2, 8, .2 / division)
                a = track(hits, 8.2, 150)
                for seed in (0, 42):
                    times = am.select_times(a, am.settings(10, 1, None), 0, seed=seed)
                    self.assertGreater(timing_f1(hits * 1000, times, 5), .97)
                    self.assertGreater(np.mean(abs(np.diff(times) - 200 / division) < 1), .95)

    def test_dynamic_sections_and_silence(self):
        base = np.arange(.2, 24, .25)
        a = track(base, 24.2)
        ft = a['frame_times']
        a['env'][(ft < 8) | (ft >= 20)] *= .32
        a['rms'][(ft < 8) | (ft >= 20)] *= .2
        a['rms'][(ft > 8) & (ft < 12)] = 0
        a['env'][(ft > 8) & (ft < 12)] = 0
        a['sections'] = song_sections(a)
        roles = [s['role'] for s in a['sections']]
        self.assertIn('intro', roles)
        self.assertIn('drop', roles)
        self.assertIn('fade', roles)
        t = np.array(am.select_times(a, am.settings(5, 1., None), 0))
        self.assertFalse(np.any((t >= 8000) & (t < 12000)))
        self.assertGreater(np.sum((t >= 12000) & (t < 20000)), np.sum(t < 8000))

    def test_manual_offsets_are_applied_once(self):
        hits = np.arange(.2, 10, .25)
        a = track(hits, 10.1)
        cfg = am.settings(5, 1., None)
        self.assertEqual(am.select_times(a, cfg, 72), list(range(272, 10100, 250)))
        self.assertEqual(am.select_times(a, cfg, -250), list(range(200, 9900, 250)))

    def test_attack_lead_measures_the_rise_and_leaves_manual_grids_alone(self):
        a = track(np.arange(.2, 8, .25), 8)
        a['manual_grid'] = False
        self.assertEqual(attack_lead_ms(a), 0)
        hits = np.where(a['env'] > 0)[0]
        a['env'][hits - 1] = 1.
        a['env'][hits - 2] = .5
        self.assertEqual(attack_lead_ms(a), 12)
        a['env'][hits - 3] = .4
        self.assertEqual(attack_lead_ms(a), 15)
        a['manual_grid'] = True
        self.assertEqual(attack_lead_ms(a), 0)

    def test_auto_corrects_small_beat_errors_and_applies_the_lead_once(self):
        a = track(np.arange(.2, 8, .25), 8)
        a.update(manual_grid=False, attack_lead_ms=12)
        a['beats'][::2] += .017
        a['beats'][1::2] -= .009
        for difficulty, gap in ((1, 1000), (2, 500), (5, 250)):
            cfg = am.settings(difficulty, 1., None)
            self.assertEqual(am.select_times(a, cfg, 32, seed=3), list(range(220, 8000, gap)))
        a['beats'][2] = 1.28
        self.assertIn(1268, am.select_times(a, am.settings(2, 1., None), 0, seed=3))

    def test_seed_varies_optional_accents_but_preserves_the_pulse(self):
        hits = np.arange(.2, 32, .1)
        a = track(hits, 32.1, 150)
        a['env'][np.searchsorted(a['frame_times'], a['onsets'][1::2])] = .8
        cfg = am.settings(5, 1., None)
        versions = [am.select_times(a, cfg, 0, seed=i) for i in range(8)]
        self.assertEqual(versions[0], am.select_times(a, cfg, 0, seed=0))
        self.assertEqual(len(set(map(tuple, versions))), len(versions))
        for times in versions:
            self.assertTrue(set(range(200, 32000, 200)).issubset(times))
            self.assertTrue(all(t % 100 == 0 for t in times))

    def test_ogg_preview_marks_note_times(self):
        y = np.zeros(2 * am.SR, dtype=np.float32)
        times = [100, 190, 280, 1000, 1500]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'preview.ogg'
            am.preview_audio(y, [dict(Time=t) for t in times], path)
            preview, rate = sf.read(path)
        self.assertEqual(rate, am.SR)
        self.assertEqual(len(preview), len(y))
        for ms in times:
            start = int(rate * ms / 1000)
            self.assertGreater(np.max(np.abs(preview[start:start+200])), .30)
        self.assertLess(np.max(np.abs(preview[am.SR//2:am.SR*3//4])), .01)

    def test_profiles_and_fractional_limits(self):
        normal = am.settings(5, 1., None)
        hard = am.settings(6, 1., None)
        self.assertEqual((normal['regular_nps'], hard['regular_nps']), (10., 12.))
        self.assertEqual((normal['max_nps'], hard['max_nps']), (14., 14.))
        self.assertEqual((normal['speed'], hard['speed']), (16., 20.))
        self.assertAlmostEqual(normal['max_jump'], math.sqrt(5))
        self.assertAlmostEqual(hard['max_jump'], 2.4)
        self.assertEqual(am.settings(5.5, 1., None)['speed'], 18.)
        self.assertEqual(am.settings(5, 1., None, 'flow')['max_nps'], 10.)


class AutoMotionTests(unittest.TestCase):
    def test_return_requires_a_musical_match_not_just_equal_gaps(self):
        times = np.arange(24) * .2 + .2
        a = track(times, 5, 150)
        spans = [(0, 8), (8, 16), (16, 24)]
        energy, pitch, color = movement._music(times, a)
        color[:8, 0] = color[16:, 0] = 1.
        color[8:16, 2] = 1.
        rng = np.random.default_rng(42)
        self.assertEqual(movement._recurring_phrases(times, spans, energy, pitch, color, a, rng),
                         {16: 0})
        a['env'][:] = 0.
        self.assertFalse(movement._recurring_phrases(times, spans, energy, pitch, color, a, rng))
        a['env'][0] = 1.
        self.assertFalse(movement._recurring_phrases(times, spans, energy, pitch, color, a, rng))

    def test_reprises_are_limited_to_two_or_three_per_song(self):
        times = np.arange(.2, 130., .2)
        a = track(times, 130., 150)
        spans = list(movement._phrases(times, a['pulses']))
        energy, pitch, color = movement._music(times, a)
        counts = []
        for seed in range(5):
            targets = movement._recurring_phrases(times, spans, energy, pitch, color, a,
                                                 np.random.default_rng(seed))
            self.assertTrue(all(source < start for start, source in targets.items()))
            counts.append(len(targets))
        self.assertEqual(set(counts), {2, 3})

    def test_travel_scales_with_difficulty_even_on_fast_passages(self):
        times = list(range(200, 25800, 90))
        shares = []
        for level in (5, 7, 9):
            cfg = am.settings(level, 1., None)
            points = note_array(am.place_notes(times, cfg, 42))
            steps = np.linalg.norm(np.diff(points[:, 1:], axis=0), axis=1)
            self.assertLessEqual(max(steps), min(cfg['max_jump'], .09 * cfg['speed']))
            shares.append(np.mean(steps >= 2))
        self.assertEqual(shares[0], 0.)
        self.assertGreater(shares[1], .1)
        self.assertGreater(shares[2], shares[1])

    def test_repeated_rhythm_can_recall_a_transformed_phrase(self):
        times = list(range(200, 25800, 200))
        a = track(np.array(times) / 1000, 26., 150)
        cfg = am.settings(5, 1., None)
        notes = am.place_notes(times, cfg, 42, a)
        self.assertEqual(notes, am.place_notes(times, cfg, 42, a))
        other = am.place_notes(times, cfg, 43, a)
        self.assertNotEqual(notes, other)
        self.assertEqual([n['Time'] for n in other], times)
        cells = np.array([3*n['Y'] + n['X'] for n in notes])
        phrases = cells.reshape(-1, 8)
        self.assertTrue(any(np.array_equal(orientation[p[:7]], q[:7])
                            for j, p in enumerate(phrases) for q in phrases[j+1:]
                            for orientation in SYMMETRIES[1:]))
        self.assertGreater(len(np.unique(phrases, axis=0)), 8)

    def test_sharp_accents_alternate_with_readable_fast_runs(self):
        times = np.cumsum([180, 180, 180, 180, 90, 90, 90, 90] * 16).tolist()
        cfg = am.settings(5, 1., None)
        pts = note_array(am.place_notes(times, cfg, 42))
        metrics = chart_metrics(pts, 18)
        self.assertGreater(metrics['wide_step_share'], .25)
        self.assertEqual(metrics['fast_unit_step_share'], 1.)
        self.assertLess(metrics['immediate_return_share'], .12)
        dt = np.diff(times)
        steps = np.diff(pts[:, 1:], axis=0)
        self.assertTrue(np.all(np.linalg.norm(steps, axis=1) <= cfg['speed'] * dt / 1000))

    def test_all_auto_profiles_and_short_phrase_boundaries(self):
        for level in [1, 3, 4, 4.5, 5, 5.5, 6, 7.5, 8, 9, 10]:
            cfg = am.settings(level, 1., None)
            for n in (0, 1, 3, 9, 40):
                times = np.cumsum(np.resize([80, 40, 135, 320, 20], n)).tolist()
                notes = am.place_notes(times, cfg, 68)
                self.assertEqual([note['Time'] for note in notes], times)
                for x, y in zip(notes, notes[1:]):
                    dt = (y['Time'] - x['Time']) / 1000
                    distance = math.hypot(y['X']-x['X'], y['Y']-x['Y'])
                    self.assertLessEqual(distance, min(cfg['speed']*dt, cfg['max_jump']) + 1e-8)
