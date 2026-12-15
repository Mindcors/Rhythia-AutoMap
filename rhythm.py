from __future__ import annotations

import bisect
import math

import numpy as np
from scipy.fft import next_fast_len, rfft
from scipy.ndimage import maximum_filter1d, uniform_filter1d


PULSES_PER_PHRASE = 8
PULSES_PER_SECTION = 2 * PULSES_PER_PHRASE
FAST_GAP_MS = 115


def spaced_notes(candidates: dict[int, float], min_gap: int) -> list[int]:
    times = sorted(candidates)
    best = [0.]
    previous = []
    for i, ms in enumerate(times):
        count = bisect.bisect_right(times, ms - min_gap, 0, i)
        previous.append(count)
        best.append(max(best[i], best[count] + candidates[ms]))

    chosen = []
    i = len(times)
    while i:
        if best[i] > best[i - 1]:
            chosen.append(times[i - 1])
            i = previous[i - 1]
        else:
            i -= 1
    return chosen[::-1]


def nearby_index(times, t: float, tolerance: float) -> int | None:
    i = bisect.bisect_left(times, t)
    if i and (i == len(times) or t - times[i-1] <= times[i] - t):
        i -= 1
    return i if i < len(times) and abs(times[i] - t) <= tolerance else None


def _fit_pulse(env, hop):
    size = next_fast_len(max(2048, 8 * len(env)), real=True)
    hz = 1. / (hop * size)
    bins = np.arange(math.ceil(3.35 / hz), math.floor(7.25 / hz) + 1)
    spectrum = np.abs(rfft(env, n=size))
    score = spectrum[bins] + .32 * spectrum[bins * 2] + .17 * spectrum[bins // 2]
    k = bins[np.argmax(score)]
    left, top, right = spectrum[k-1:k+2]
    delta = .5 * (right - left) / max(float(2 * top - left - right), 1e-8)
    frequency = (k + np.clip(delta, -.5, .5)) * hz
    harmonic = spectrum[2*k-1:2*k+2]
    if harmonic[1] > 3 * top:
        left, top, right = harmonic
        delta = .5 * (right - left) / max(float(2 * top - left - right), 1e-8)
        frequency = (k + .5 * np.clip(delta, -.5, .5)) * hz
    period = 1. / frequency
    angle = np.exp(-2j * np.pi * frequency * hop * np.arange(len(env)))
    z = np.sum(env * angle)
    if harmonic[1] > 3 * abs(z):
        z2 = np.sum(env * angle**2)
        z = np.sqrt(z2 * abs(z2))
    phase = (-np.angle(z) / (2 * np.pi) * period - hop) % period
    hits = np.where((env == maximum_filter1d(env, 7)) & (env > .7))[0]
    error = (hits * hop - phase + period / 2) % period - period / 2
    aligned = error[np.abs(error) < .032]
    if len(aligned) >= 4:
        phase = (phase + np.clip(np.median(aligned), -.012, .012)) % period
    return float(period), float(phase), abs(z) / max(float(env.sum()), 1e-7)


def _tempo_regions(a):
    ft, env = a['frame_times'], a['env']
    duration = a['duration']
    if a.get('manual_grid'):
        period = 60. / a['bpm']
        division = 2 ** max(0, round(math.log2(period / .20)))
        origin = a.get('grid_origin', a['beats'][0] if len(a['beats']) else 0.)
        yield 0., duration, period / division, origin
        return

    hop = ft[1] - ft[0]
    pulse, phase, strength = _fit_pulse(env, hop)
    blocks = []
    for start in np.arange(0., duration, 4.):
        i, j = np.searchsorted(ft, [max(0., start - 2.), start + 6.])
        local = env[i:j]
        if len(local) * hop < 3. or strength > .05 and np.max(local) < .15:
            blocks.append((pulse, phase))
            continue
        p, origin, weight = _fit_pulse(local, hop)
        origin += ft[i]
        fixed = abs(np.sum(local * np.exp(-2j * np.pi * ft[i:j] / pulse)))
        fixed /= max(float(local.sum()), 1e-7)
        drift = abs((origin - phase + pulse / 2) % pulse - pulse / 2)
        if weight > .085 and (weight > fixed * 1.32 or
                              (abs(p / pulse - 1) < .01 and drift > .035 and weight > .15)):
            blocks.append((p, origin))
        else:
            blocks.append((pulse, phase))

    for i in range(1, len(blocks) - 1):
        if blocks[i-1] == blocks[i+1]:
            blocks[i] = blocks[i-1]
    boundaries = [0]
    for i, (p, origin) in enumerate(blocks[1:], 1):
        last, before = blocks[i-1]
        if abs(p / last - 1) > .018 or abs((origin - before + p / 2) % p - p / 2) > .044:
            boundaries.append(i)
    for start, stop in zip(boundaries, boundaries[1:] + [len(blocks)]):
        lo, hi = 4. * start, min(4. * stop, duration)
        if blocks[start] == (pulse, phase):
            p, origin, confidence = pulse, phase, strength
        else:
            i, j = np.searchsorted(ft, [lo, hi])
            p, origin, confidence = _fit_pulse(env[i:j], hop)
            origin += ft[i]
        if confidence < .05:
            p = 60 / a['bpm']
            p /= 2 ** max(0, round(math.log2(p / .20)))
            origin = a['beats'][0] if len(a['beats']) else 0.
        yield lo, hi, p, origin


def pulse_grid(a):
    pulses = []
    regions = []
    for start, end, period, origin in _tempo_regions(a):
        first = origin + math.ceil((start - origin - 1e-8) / period) * period
        grid = np.arange(first, end - 1e-8, period)
        if not a.get('manual_grid') and start == 0 and 0 < period - first < .015:
            grid = np.r_[0., grid]
        pulses.extend(grid)
        ratio = 60 / (a['bpm'] * period)
        if a.get('manual_grid'):
            division = round(ratio)
            bpm = a['bpm']
        else:
            division = 3 if abs(ratio - 3) < .06 else (4 if period < .15 else 2)
            bpm = 60 / (period * division)
        regions.append(dict(start_s=round(float(start), 3), end_s=round(float(end), 3),
                            pulse_ms=round(period * 1000, 3), pulses_per_beat=division,
                            bpm=round(bpm, 3)))
    return np.asarray(pulses), regions


def song_sections(a):
    ft, rms, env, pulses = a['frame_times'], a['rms'], a['env'], a['pulses']
    if len(pulses) < 2:
        return []
    size = PULSES_PER_SECTION
    starts = np.r_[0., pulses[size::size]]
    ends = np.r_[starts[1:], a['duration']]
    boundaries = np.searchsorted(ft, np.r_[starts, a['duration']])
    peaks = maximum_filter1d(env, 9)
    colors = a.get('bands', env[None, :])
    rms_max = max(float(np.percentile(rms, 85)), 1e-6)
    levels, fingerprints = [], []
    for k, (left, right) in enumerate(zip(boundaries, boundaries[1:])):
        left = min(left, len(ft) - 1)
        right = max(left + 1, right)
        volume = np.mean(rms[left:right]) / rms_max
        balance = colors[:, left:right].mean(axis=1)
        balance /= max(float(balance.sum()), 1e-6)
        accents = np.interp(pulses[size*k:size*(k+1)], ft, peaks)
        levels.append(.65 * min(volume, 1.) + .35 * np.mean(np.minimum(accents, 1.)))
        fingerprints.append(np.r_[balance * 2, np.resize(np.minimum(accents, 2.), size)])

    levels = np.array(levels)
    fingerprints = np.array(fingerprints)
    low, high = np.percentile(levels, [20, 85])
    contrast = np.clip((levels - (high + low) / 2) / max(high - low, .24), -.5, .5)
    drive = np.clip(levels + .45 * contrast, 0., 1.)
    sections = []
    for k, (start, end) in enumerate(zip(starts, ends)):
        if levels[k] < .10:
            role = 'break'
        elif k < 2 and levels[k] < high - .12:
            role = 'intro'
        elif k >= len(levels) - 2 and levels[k] < high - .12:
            role = 'fade'
        elif k and levels[k] - levels[k-1] > .20 and drive[k] > .8:
            role = 'drop'
        elif drive[k] > .8 and k >= 4 and np.min(
                np.mean(abs(fingerprints[:k-3] - fingerprints[k]), axis=1)) < .24:
            role = 'refrain'
        else:
            role = 'verse'
        sections.append(dict(start_s=round(float(start), 3), end_s=round(float(end), 3),
                             role=role, drive=round(float(drive[k]), 3)))
    return sections


def _accent_track(a, pulse):
    ft, env, rms = a['frame_times'], a['env'], a['rms']
    hop = ft[1] - ft[0]
    window = max(1, round(PULSES_PER_PHRASE * pulse / hop))
    level = np.clip(uniform_filter1d(rms, window) / max(np.percentile(rms, 85), 1e-6), 0, 1)
    bands = a.get('bands')
    if bands is None:
        return env, level
    activity = uniform_filter1d(bands, window, axis=1)
    weights = activity / np.maximum(activity.sum(axis=0), 1e-6)
    score = .8 * env + .2 * np.sum(weights * bands, axis=0)
    background = uniform_filter1d(score, window)
    return score * (1 + 8 * np.clip(.20 - background, 0, .15)), level


def _pulse_energy(a, level):
    energy = np.interp(a['pulses'], a['frame_times'], level)
    for i, section in enumerate(a.get('sections', ())):
        span = slice(PULSES_PER_SECTION * i, PULSES_PER_SECTION * (i + 1))
        energy[span] = .45 * energy[span] + .55 * section['drive']
        if section['role'] in ('drop', 'refrain'):
            energy[span] = np.minimum(1., energy[span] + .08)
    return energy


def _primary_accents(pulse, scores, energy, threshold):
    for start in range(0, len(pulse), PULSES_PER_PHRASE):
        chunk = scores[start:start+PULSES_PER_PHRASE]
        parity = int(chunk[1::2].sum() > chunk[::2].sum())
        drive = float(np.mean(energy[start:start+PULSES_PER_PHRASE]))
        cutoff = threshold * (1.70 - .85 * drive)
        count = np.count_nonzero(chunk >= cutoff)
        steady = count >= .75 * len(chunk)
        weak_floor = .70 * np.median(chunk[parity::2]) if drive < .50 else 0.
        quiet_accent = max(.82 * threshold, 1.22 * np.median(chunk))
        for j, score in enumerate(chunk):
            t = pulse[start+j]
            strong = j % 2 == parity
            minimum = cutoff * (.72 if strong else 1.12)
            if steady:
                minimum *= .64
            if not strong:
                minimum = max(minimum, weak_floor)
            if .10 <= drive < .48 and count <= 2:
                minimum = min(minimum, quiet_accent)
            if score >= minimum:
                yield t, 1.65 + min(float(score), 3.) + .3 * strong


def _offbeats(a, strength, level, threshold, accents, occupied):
    pulse, ft = a['pulses'], a['frame_times']
    thirds = np.column_stack((pulse[:-1] + np.diff(pulse) / 3,
                              pulse[1:] - np.diff(pulse) / 3))
    third_hits = accents(thirds)
    recurring = uniform_filter1d((third_hits > threshold * 1.3).astype(float),
                                 6, axis=0, mode='constant') >= .32
    onsets = np.asarray(a['onsets'])
    onset_scores = np.interp(onsets, ft, strength)
    for t, score in zip(onsets, onset_scores):
        if score < threshold * 1.60:
            continue
        i = np.searchsorted(pulse, t) - 1
        if 0 <= i < len(thirds):
            left, right = pulse[i:i+2]
            if min(t - left, right - t) <= .028:
                continue
            midpoint = (left + right) / 2
            if abs(t - midpoint) <= .028:
                if left not in occupied or right not in occupied:
                    yield midpoint, score
                continue
            j = int(t > midpoint)
            if abs(t - thirds[i, j]) <= .021 and recurring[i, j]:
                t = thirds[i, j]
            elif score < max(1.05, threshold * 2.2):
                continue
        yield t, score

    for t, score in zip(a.get('vocal_times', ()), a.get('vocal_scores', ())):
        quiet = .1 <= np.interp(t, ft, level) < .45
        if score < (max(.50, .85 * threshold) if quiet else max(.65, threshold)):
            continue
        k = nearby_index(onsets, t, .025)
        yield (onsets[k] if k is not None else t), score


def phrase_times(a: dict, cfg: dict, shift_ms: float) -> list[int]:
    pulse = a['pulses']
    if len(pulse) < 2:
        return []
    ft, rms = a['frame_times'], a['rms']
    period = float(np.median(np.diff(pulse)))
    strength, level = _accent_track(a, period)
    peaks = maximum_filter1d(strength, 9)
    active = maximum_filter1d(rms, 5) > max(1e-5, float(rms.max()) * .035)
    vocal = np.zeros_like(strength)
    for t, score in zip(a.get('vocal_times', ()), a.get('vocal_scores', ())):
        vocal[min(len(ft)-1, np.searchsorted(ft, t))] = score
    voice = maximum_filter1d(vocal, 13)

    def accents(times):
        hit = np.interp(times, ft, peaks)
        sung = np.interp(times, ft, voice)
        return np.maximum(hit + .1 * sung, .8 * sung)

    def millis(t):
        return int(round(t * 1000 + shift_ms))

    def playable(t):
        return (0 <= millis(t) < int(a['duration'] * 1000) and
                active[min(len(active)-1, np.searchsorted(ft, t))])

    energy = _pulse_energy(a, level)
    threshold = cfg['onset_threshold']
    gap = math.ceil(1000 / cfg['max_nps'])
    normal_gap = max(gap, math.ceil(1000 / cfg['regular_nps']))
    onsets = np.asarray(a['onsets'])
    sustained = a.get('manual_grid') and not np.any(
        (onsets > .03) & (onsets < a['duration'] - .03))
    primary = _primary_accents(pulse, accents(pulse), energy, threshold)
    occupied = {t: score for t, score in primary if playable(t)}
    if sustained:
        occupied = {t: 1. for t in a['beats'] if playable(t)}
    main = {millis(t): score for t, score in occupied.items()}
    anchors = sorted(main)
    for t, score in _offbeats(a, strength, level, threshold, accents, occupied):
        if sustained and (t < .03 or t > a['duration'] - .03):
            continue
        separation = 125 if np.interp(t, ft, level) < .45 else 48
        if playable(t) and nearby_index(anchors, millis(t), separation) is None:
            main[millis(t)] = max(main.get(millis(t), 0.), 1. + min(float(score), 2.))

    anchors = spaced_notes(main, normal_gap)
    chosen = set(anchors)
    midpoints = (pulse[1:] + pulse[:-1]) / 2
    middle = accents(midpoints)
    regular = uniform_filter1d((middle >= .8 * threshold).astype(float), 5) >= .8
    streak = 0
    for i, (t, score) in enumerate(zip(midpoints, middle)):
        left, right = millis(pulse[i]), millis(pulse[i+1])
        mid = millis(t)
        distance = min(mid - left, right - mid)
        fast = distance < normal_gap
        cutoff = threshold * ((1.85 if fast else 1.52) - .30 * energy[i])
        if not fast and regular[i] and np.mean(middle[max(0, i-2):i+3]) >= .75:
            cutoff *= .55
        if (distance < gap or score < cutoff or not playable(t)
                or left not in chosen or right not in chosen
                or (fast and (energy[i] < .32 or streak >= cfg['burst_pairs']))):
            streak = 0
            continue
        j = bisect.bisect_right(anchors, left)
        if j < len(anchors) and anchors[j] < right:
            streak = 0
            continue
        chosen.add(mid)
        streak = streak + 1 if fast else 0
    return sorted(chosen)
