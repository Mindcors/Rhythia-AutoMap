from __future__ import annotations

import bisect
import math

import numpy as np
from scipy.fft import next_fast_len, rfft
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d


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


def _accent_track(a, pulse, rng):
    ft, env, rms = a['frame_times'], a['env'], a['rms']
    hop = ft[1] - ft[0]
    window = max(1, round(PULSES_PER_PHRASE * pulse / hop))
    level = np.clip(uniform_filter1d(rms, window) / max(np.percentile(rms, 85), 1e-6), 0, 1)
    bands = a.get('bands')
    if bands is None:
        return env, level
    activity = uniform_filter1d(bands, window, axis=1)
    knots = a['pulses'][::PULSES_PER_SECTION]
    for band in activity:
        band *= np.interp(ft, knots, rng.uniform(.25, 1.75, len(knots)))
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


def _primary_accents(pulse, scores, energy, threshold, regular_nps):
    for start in range(0, len(pulse), PULSES_PER_PHRASE):
        chunk = scores[start:start+PULSES_PER_PHRASE]
        parity = int(chunk[1::2].sum() > chunk[::2].sum())
        drive = float(np.mean(energy[start:start+PULSES_PER_PHRASE]))
        cutoff = threshold * (1.70 - .85 * drive)
        count = np.count_nonzero(chunk >= cutoff)
        steady = count >= .75 * len(chunk)
        span = pulse[start + len(chunk) - 1] - pulse[start]
        rate = (len(chunk) - 1) / span if span > 0 else 0.
        pressure = np.clip((rate / regular_nps - .60) / .15, 0., 1.)
        weak_floor = max(.7 if drive < .50 else 0., .82 * pressure) * np.median(chunk[parity::2])
        quiet_accent = max(.82 * threshold, 1.22 * np.median(chunk))
        for j, score in enumerate(chunk):
            t = pulse[start+j]
            strong = j % 2 == parity
            minimum = cutoff * (.72 if strong else 1.12)
            if steady:
                minimum = max(.64 * minimum, threshold * (.55 if strong else .68))
            if not strong:
                minimum = max(minimum, weak_floor)
            if .10 <= drive < .48 and count <= 2:
                minimum = min(minimum, quiet_accent)
            if score >= minimum:
                yield t, 1.65 + min(float(score), 3.) + .3 * strong


def _swing_accents(a, strength, threshold):
    pulse = a['pulses']
    if len(pulse) < PULSES_PER_PHRASE:
        return
    span = pulse[2:] - pulse[:-2]
    grid = pulse[:-2, None] + span[:, None] * np.array([1/4, 1/3, 1/2, 2/3, 3/4])
    peaks = maximum_filter1d(strength, 5)
    hits = np.minimum(np.interp(grid, a['frame_times'], peaks), 1.25)
    contrast = hits[:, 1::2].mean(axis=1) - hits[:, ::2].mean(axis=1)
    for parity in (0, 1):
        support = uniform_filter1d(contrast[parity::2], PULSES_PER_PHRASE)
        for i in parity + 2 * np.flatnonzero(support > .14):
            swing = hits[i, 1::2]
            if hits[i, 2] >= .85 * max(swing) or max(swing) < threshold:
                continue
            yield pulse[i+1], [(t, s) for t, s in zip(grid[i, 1::2], swing) if s >= .85 * threshold]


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
            snap = .018 if a.get('manual_grid') else .028
            if min(t - left, right - t) <= snap:
                continue
            midpoint = (left + right) / 2
            if abs(t - midpoint) <= snap:
                if left not in occupied or right not in occupied:
                    yield midpoint, score
                continue
            j = int(t > midpoint)
            if abs(t - thirds[i, j]) <= min(.018, .065 * (right - left)) and recurring[i, j]:
                t = thirds[i, j]
            elif (left in occupied and right in occupied) or score < max(1.05, threshold * 2.2):
                continue
        yield t, score

    for t, score in zip(a.get('vocal_times', ()), a.get('vocal_scores', ())):
        quiet = .1 <= np.interp(t, ft, level) < .45
        if score < (max(.50, .85 * threshold) if quiet else max(.65, threshold)):
            continue
        k = nearby_index(onsets, t, .025)
        yield (onsets[k] if k is not None else t), score


def attack_lead_ms(a):
    if a.get('manual_grid'):
        return 0
    ft, env = a['frame_times'], a['env']
    hop = ft[1] - ft[0]
    peaks = np.flatnonzero((env == maximum_filter1d(env, 7)) & (env > .8))
    peaks = peaks[peaks >= 5]
    if len(peaks) < 8:
        return 0
    rise = env[peaks[:, None] - np.arange(6)]
    floor = rise.min(axis=1)
    span = rise[:, 0] - floor
    above = rise[:, 1:] > (floor + .12 * span)[:, None]
    frames = np.argmax(~above, axis=1)
    return min(15, round(float(np.median(frames)) * hop * 1000))


def steady_beats(beats, pulses):
    if not len(pulses):
        return beats
    pulses = np.asarray(pulses)
    right = np.searchsorted(pulses, beats)
    before = pulses[np.maximum(0, right - 1)]
    after = pulses[np.minimum(len(pulses) - 1, right)]
    closest = np.where(abs(beats - before) <= abs(beats - after), before, after)
    return np.where(abs(beats - closest) < .040, closest, beats)


def _subdivisions(pulse, middle, energy, cfg, normal_gap):
    threshold = cfg['onset_threshold']
    drive = energy[:-1]
    fast = np.diff(pulse) * 500 < normal_gap
    support = uniform_filter1d(np.minimum(middle, 1.25), 5)
    recurring = uniform_filter1d((middle >= .8 * threshold).astype(float), 5) >= .8
    scale = np.interp(cfg['difficulty'], [5, 6, 7, 8, 9], [1.38, 1.46, 1.16, 1.05, .90])
    scale += np.clip(cfg['difficulty'] - 6, 0, 1) * np.clip(2 / np.diff(pulse) - 10, -3, 5) * .075
    cutoff = threshold * (scale + .08 * fast + min(1.75, .25 * cfg['difficulty']) * (1 - drive))
    strong = middle >= cutoff
    rolling = recurring & (support >= .92 * cutoff) & (drive >= .48)
    return (strong | rolling) & (~fast | (drive >= .32))


def _stream_divisions(a, cfg, strength, energy, gap, emphasis):
    pulse, ft = a['pulses'], a['frame_times']
    delta = np.diff(pulse)
    result = np.zeros(len(delta), dtype=int)
    if cfg['difficulty'] < 7 or not np.any(delta * 1000 >= 3 * gap - 1e-6):
        return result
    peaks = maximum_filter1d(strength, 3)
    drive = energy[:-1]
    threshold = max(cfg['onset_threshold'], .22 / cfg['density'])
    evidence = {}
    best = np.zeros(len(delta))
    for division in (2, 3, 4, 6, 8):
        long_enough = delta * 1000 >= division * gap - 1e-6
        if not long_enough.any():
            break
        slots = np.arange(1, division)
        slots = slots[np.gcd(slots, division) == 1] / division
        grid = pulse[:-1, None] + delta[:, None] * slots
        accents = np.minimum(np.interp(grid, ft, peaks), 1.25)
        hits = .8 * accents.mean(axis=1) + .2 * accents.min(axis=1)
        evidence[division] = .25 * hits + .75 * uniform_filter1d(hits, 5)
        if division == 2:
            continue
        support = evidence[division]
        if division >= 4:
            support = np.minimum(support, 1.25 * evidence[division // 2])
        rate = division / delta
        cutoff = threshold * (.75 + .04 * rate + 2.35 * (1 - drive))
        viable = long_enough & (drive >= .48) & (support * emphasis[:-1] >= cutoff)
        if division == 3:
            viable &= support >= 1.05 * evidence[2]
        score = support + .012 * division
        better = viable & (score > best)
        result[better] = division
        best[better] = score[better]
    return result


def phrase_times(a: dict, cfg: dict, shift_ms: float, rng=None) -> list[int]:
    pulse = a['pulses']
    if len(pulse) < 2:
        return []
    if rng is None:
        rng = np.random.default_rng()
    ft, rms = a['frame_times'], a['rms']
    period = float(np.median(np.diff(pulse)))
    strength, level = _accent_track(a, period, rng)
    strength = np.where(strength > 1.2 * minimum_filter1d(strength, 9), strength, 0.)
    peaks = maximum_filter1d(strength, 7 if a.get('manual_grid') else 9)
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

    knots = np.arange(0, len(pulse) + PULSES_PER_PHRASE, PULSES_PER_PHRASE)
    emphasis = np.interp(np.arange(len(pulse)), knots, rng.uniform(.78, 1.22, len(knots)))
    emphasis += rng.uniform(-.07, .07, len(pulse))
    energy = _pulse_energy(a, level)
    threshold = max(cfg['onset_threshold'], .38 / cfg['density'])
    gap = math.ceil(1000 / cfg['max_nps'])
    normal_gap = max(gap, math.ceil(1000 / cfg['regular_nps']))
    onsets = np.asarray(a['onsets'])
    sustained = a.get('manual_grid') and not np.any(
        (onsets > .03) & (onsets < a['duration'] - .03))
    primary = _primary_accents(pulse, accents(pulse) * (.65 + .35 * emphasis), energy,
                               threshold, cfg['regular_nps'])
    occupied = {t: score for t, score in primary if playable(t)}
    if sustained:
        occupied = {t: 1. for t in a['beats'] if playable(t)}
    else:
        for straight, swing in _swing_accents(a, strength, threshold):
            occupied.pop(straight, None)
            occupied.update((t, 1.65 + s) for t, s in swing if playable(t))
    divisions = _stream_divisions(a, cfg, strength, energy, gap, emphasis)
    present = np.array([t in occupied for t in pulse])
    divisions[~(present[:-1] & present[1:])] = 0
    main = {millis(t): score for t, score in occupied.items()}
    anchors = sorted(main)
    for t, score in _offbeats(a, strength, level, threshold, accents, occupied):
        if sustained and (t < .03 or t > a['duration'] - .03):
            continue
        i = bisect.bisect_right(pulse, t) - 1
        if 0 <= i < len(divisions) and divisions[i]:
            continue
        separation = 125 if np.interp(t, ft, level) < .45 else 48
        if playable(t) and nearby_index(anchors, millis(t), separation) is None:
            main[millis(t)] = max(main.get(millis(t), 0.), 1. + min(float(score), 2.))

    anchors = spaced_notes(main, normal_gap)
    chosen = set(anchors)
    midpoints = (pulse[1:] + pulse[:-1]) / 2
    middle = accents(midpoints) * emphasis[:-1]
    wanted = _subdivisions(pulse, middle, energy, cfg, normal_gap)
    streak = 0
    for i, t in enumerate(midpoints):
        left, right = millis(pulse[i]), millis(pulse[i+1])
        if divisions[i] and left in chosen and right in chosen:
            subdivision = (pulse[i+1] - pulse[i]) / divisions[i]
            inner = [pulse[i] + k * subdivision for k in range(1, divisions[i])]
            ticks = [left, *map(millis, inner), right]
            if all(y - x >= gap for x, y in zip(ticks, ticks[1:])):
                chosen.update(millis(t) for t in inner if playable(t))
            streak = 0
            continue
        mid = millis(t)
        distance = min(mid - left, right - mid)
        fast = distance < normal_gap
        if (distance < gap or not wanted[i] or not playable(t)
                or left not in chosen or right not in chosen
                or (fast and streak >= cfg['burst_pairs'])):
            streak = 0
            continue
        j = bisect.bisect_right(anchors, left)
        if j < len(anchors) and anchors[j] < right:
            streak = 0
            continue
        chosen.add(mid)
        streak = streak + 1 if fast else 0
    return sorted(chosen)
