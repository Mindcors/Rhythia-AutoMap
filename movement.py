from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from rhythm import FAST_GAP_MS, PULSES_PER_PHRASE, nearby_index


CELLS = np.array([(x, y) for y in range(3) for x in range(3)])
STEP = CELLS[None, :, :] - CELLS[:, None, :]
DISTANCE = np.linalg.norm(STEP, axis=2)
SHORT_DIAGONAL = np.sum(STEP**2, axis=2) == 2
CORNER = np.all(CELLS != 1, axis=1)
CENTER = 4
RUN_PREFIX = 11
CROSS = (STEP[:, :, None, 0] * STEP[None, :, :, 1] -
         STEP[:, :, None, 1] * STEP[None, :, :, 0])
DOT = np.sum(STEP[:, :, None, :] * STEP[None, :, :, :], axis=3)
REVERSE = (CROSS == 0) & (DOT < 0)
SYMMETRIES = np.stack([np.rot90(a, k).ravel() for a in
                       (np.arange(9).reshape(3, 3), np.arange(9).reshape(3, 3)[:, ::-1])
                       for k in range(4)])


def _music(times, analysis):
    ft = analysis.get('frame_times', ())
    voice = analysis.get('vocal_times', ())
    pitch = np.zeros(len(times))
    for i, t in enumerate(times):
        index = nearby_index(voice, t, .04)
        if index is not None:
            pitch[i] = np.clip(analysis['pitch_changes'][index] / 3, -1., 1.)
    if len(ft) < 2:
        return np.full(len(times), .7), pitch, np.zeros((len(times), 3))

    window = max(1, round(.45 / (ft[1] - ft[0])))
    rms = analysis['rms']
    level = np.interp(times, ft, uniform_filter1d(rms, window))
    level = np.minimum(level / max(np.percentile(rms, 85), 1e-6), 1.)
    env = analysis['env']
    accents = np.interp(times, ft, maximum_filter1d(env, 9))
    accents = np.minimum(accents / max(np.percentile(env, 98), 1e-6), 1.)
    bands = analysis.get('bands')
    color = np.zeros((len(times), 3))
    if bands is not None:
        color = np.stack([np.interp(times, ft, maximum_filter1d(b, 9)) for b in bands], axis=1)
        color /= np.maximum(color.sum(axis=1, keepdims=True), 1e-6)
    return .7 * level + .3 * accents, pitch, color


def _phrases(times, pulses):
    boundaries = np.searchsorted(times + .030, np.asarray(pulses)[::PULSES_PER_PHRASE])
    start = 0
    while start < len(times):
        j = np.searchsorted(boundaries, start + 4)
        end = int(boundaries[j]) if j < len(boundaries) else start + 8
        end = min(end, len(times), start + 16)
        while end < min(start + 16, len(times)) and times[end] - times[end-1] < FAST_GAP_MS / 1000:
            end += 1
        if start + 16 >= len(times) and len(times) - end < 4:
            end = len(times)
        yield start, end
        start = end


def _recurring_phrases(times, spans, energy, pitch, color, analysis, rng):
    ft = analysis.get('frame_times', ())
    if len(ft) < 2:
        return {}
    env = analysis['env']
    if np.ptp(env) < .1:
        return {}
    peaks = maximum_filter1d(env, 5) / max(np.percentile(env, 98), .1)
    attacks = np.interp(times, ft, peaks)
    between = np.interp((times[:-1] + times[1:]) / 2, ft, peaks)
    sound = np.column_stack((2 * energy, pitch, color, attacks, np.r_[between, 0.]))
    separation = min(12., (times[-1] - times[0]) / 5)
    groups = {}
    matches = []
    for start, end in spans:
        if end - start < 6 or np.max(attacks[start:end]) < .25:
            continue
        rhythm = tuple(np.rint(np.diff(times[start:end]) / .015).astype(int))
        groups.setdefault(rhythm, []).append(start)

    for rhythm, starts in groups.items():
        if len(starts) < 2:
            continue
        signatures = np.stack([sound[i:i+len(rhythm)+1] for i in starts])
        signatures[:, -1, -1] = 0.
        before = np.searchsorted(times[starts], times[starts] - separation, side='right')
        for i in np.flatnonzero(before):
            errors = np.mean(abs(signatures[:before[i]] - signatures[i]), axis=(1, 2))
            j = int(np.argmin(errors))
            if errors[j] < .09:
                matches.append((errors[j] + rng.uniform(0., .02), starts[i], starts[j]))

    returns = {}
    budget = rng.integers(2, 4)
    for _, start, previous in sorted(matches):
        if any(abs(times[start] - times[k]) < separation for k in returns):
            continue
        returns[start] = previous
        if len(returns) == budget:
            break
    return returns


def _reprise(path, previous, limit, rng):
    options = SYMMETRIES[1:, path]
    distance = DISTANCE[previous, options[:, 0]]
    viable = options[(distance <= limit + 1e-8) & (distance > 0)]
    return viable[rng.integers(len(viable))] if len(viable) else None


def _preferences(gaps, energy, cfg, rng):
    difficulty = cfg['difficulty']
    quick = np.interp(difficulty, [5, 6, 7, 8, 9, 10], [115, 100, 76, 62, 54, 45])
    fast = gaps < quick
    ramp = np.interp(difficulty, [7, 9], [.38, .55])
    room = np.clip((gaps / quick - 1.) / ramp, 0., 1.)
    chance = room * np.clip(np.interp(difficulty, [5, 7], [.11, .18]) + .78 * energy, .25, .92)
    chance *= np.interp(difficulty, [4, 5], [.45, 1.])
    groups = np.cumsum(rng.integers(3, 8, len(gaps) // 3 + 1))
    rolls = rng.random(len(groups))[np.searchsorted(groups, np.arange(len(gaps)), side='right')]
    wide = (rolls < chance) & (cfg['max_jump'] >= 2.)
    hold = (difficulty >= 3) & (gaps >= 1.3 * quick) & (rng.random(len(gaps)) < .018 + .16 * (1 - energy))
    hold[1:] &= ~hold[:-1]
    return wide, hold, fast


def _plan(history, fast, energy, pitch, limit, wide, hold, visits, target, rng):
    beam = np.array([history], dtype=np.uint8)
    costs = np.zeros(1)
    noise = rng.normal(0., .23, (len(fast), 9, 9))
    for i, quick in enumerate(fast):
        prev = beam[:, -1]
        before = beam[:, -2]
        if hold[i]:
            desired = 0.
        elif wide[i]:
            desired = min(limit[i], 2. + .26 * energy[i])
        else:
            desired = 1.
        score = 1.15 * np.abs(DISTANCE - desired) + noise[i]
        score += .90 * pitch[i] * STEP[:, :, 1]
        score += .24 * SHORT_DIAGONAL
        score[:, CENTER] += .38 if quick else .23
        score[:, CORNER] -= .065
        if quick and limit[i] >= 1:
            score[(DISTANCE == 0) | (DISTANCE >= 2)] = np.inf
            if limit[i] < 2:
                score[SHORT_DIAGONAL] = np.inf
        score[DISTANCE > limit[i] + 1e-8] = np.inf
        if target is not None:
            score[:, target[i]] -= 2.8 if i < len(target) - 1 else 1.65

        turns = CROSS[before, prev]
        last = CROSS[beam[:, -3], before, prev]
        change = turns * last[:, None] < 0
        total = costs[:, None] + score[prev]
        total += change * (1.1 if quick else .16)
        total += REVERSE[before, prev] * (2.5 if quick else .67)
        for period in (4, 8):
            if beam.shape[1] >= 2 * period:
                repeat = np.all(beam[:, 1-2*period:-period] == beam[:, 1-period:], axis=1)
                total[repeat, beam[repeat, -period]] += 1.4
        if visits and target is None:
            for row, prefix in enumerate(beam[:, -RUN_PREFIX:]):
                penalty = visits.get(prefix.tobytes())
                if penalty is not None:
                    total[row] += penalty
        if len(history) == 3 and i == 0:
            total = noise[i, CENTER][None, :] - .28 * CORNER
        width = min(10, int(np.isfinite(total).sum()))
        best = np.argpartition(total.ravel(), width - 1)[:width]
        parent, dest = np.divmod(best, 9)
        costs = total[parent, dest]
        beam = np.column_stack((beam[parent], dest.astype(np.uint8)))
    return beam[np.argmin(costs), -len(fast):]


def plan_path(times_ms, cfg, rng, analysis, offset_ms):
    if not len(times_ms):
        return []
    times = (np.asarray(times_ms) - offset_ms) / 1000
    gaps = np.diff(times_ms, prepend=times_ms[0] - 1000)
    limit = np.minimum(cfg['max_jump'], gaps * cfg['speed'] / 1000)
    energy, pitch, color = _music(times, analysis)
    wide, hold, fast = _preferences(gaps, energy, cfg, rng)
    route = []
    visits = {}
    spans = list(_phrases(times, analysis.get('pulses', ())))
    returns = _recurring_phrases(times, spans, energy, pitch, color, analysis, rng)
    for start, end in spans:
        sl = slice(start, end)
        memory = [CENTER] * 3 if not route else route[-16:]
        target = None
        if start in returns:
            source = returns[start]
            target = _reprise(route[source:source+end-start], memory[-1], limit[start], rng)
        path = _plan(memory, fast[sl], energy[sl], pitch[sl], limit[sl],
                     wide[sl], hold[sl], visits, target, rng)
        for cell in path.tolist():
            if len(route) >= RUN_PREFIX:
                key = bytes(route[-RUN_PREFIX:])
                if key not in visits:
                    visits[key] = np.zeros(9)
                visits[key][cell] += .65
            route.append(cell)
    return [dict(Time=int(t), X=int(CELLS[k, 0]), Y=int(CELLS[k, 1]))
            for t, k in zip(times_ms, route)]
