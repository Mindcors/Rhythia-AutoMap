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


def _reprise(motifs, key, sound, previous, limit, rng):
    if key not in motifs or rng.random() > .74:
        return None
    original, path = motifs[key]
    if np.mean(np.abs(original - sound)) > .12:
        return None
    options = SYMMETRIES[1:, path]
    distance = DISTANCE[previous, options[:, 0]]
    viable = options[(distance <= limit + 1e-8) & (distance > 0)]
    return viable[rng.integers(len(viable))] if len(viable) else None


def _preferences(gaps, energy, cfg, rng):
    wide = np.zeros(len(gaps), dtype=bool)
    hold = np.zeros(len(gaps), dtype=bool)
    for i in range(0, len(gaps), 4):
        drive = np.mean(energy[i:i+4])
        wide[i:i+4] = rng.random() < np.clip(.02 + .90 * drive, .20, .94)
    fast = gaps < FAST_GAP_MS
    wide |= np.r_[fast[1:], False] | np.r_[False, fast[:-1]]
    wide &= (gaps >= 130) & (cfg['max_jump'] >= 2.)
    for i in range(1, len(gaps)):
        if gaps[i] >= 150 and not hold[i-1] and rng.random() < .20 * (1 - energy[i]):
            hold[i] = True
    return wide, hold


def _plan(history, gaps, energy, pitch, limit, wide, hold, target, rng):
    beam = np.array([history], dtype=int)
    costs = np.zeros(1)
    noise = rng.normal(0., .23, (len(gaps), 9, 9))
    for i, dt in enumerate(gaps):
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
        score += .95 * SHORT_DIAGONAL
        score[:, CENTER] += .23
        score[:, CORNER] -= .065
        if dt < FAST_GAP_MS and limit[i] >= 1:
            score[DISTANCE != 1.] = np.inf
        score[DISTANCE > limit[i] + 1e-8] = np.inf
        if target is not None:
            score[:, target[i]] -= 2.8 if i < len(target) - 1 else 1.65

        turns = CROSS[before, prev]
        last = CROSS[beam[:, -3], before, prev]
        change = turns * last[:, None] < 0
        total = costs[:, None] + score[prev]
        total += change * (1.1 if dt < FAST_GAP_MS else .16)
        total += REVERSE[before, prev] * (2.5 if dt < 140 else .67)
        if beam.shape[1] >= 8:
            repeat = np.all(beam[:, -7:-4] == beam[:, -3:], axis=1)
            total[repeat, beam[repeat, -4]] += 1.4
        if len(history) == 3 and i == 0:
            total = noise[i, CENTER][None, :] - .28 * CORNER
        width = min(10, int(np.isfinite(total).sum()))
        best = np.argpartition(total.ravel(), width - 1)[:width]
        parent, dest = np.divmod(best, 9)
        costs = total[parent, dest]
        beam = np.column_stack((beam[parent], dest))
    return beam[np.argmin(costs), -len(gaps):]


def plan_path(times_ms, cfg, rng, analysis, offset_ms):
    if not len(times_ms):
        return []
    times = (np.asarray(times_ms) - offset_ms) / 1000
    gaps = np.diff(times_ms, prepend=times_ms[0] - 1000)
    limit = np.minimum(cfg['max_jump'], gaps * cfg['speed'] / 1000)
    energy, pitch, color = _music(times, analysis)
    wide, hold = _preferences(gaps, energy, cfg, rng)
    route = []
    motifs = {}
    pulses = analysis.get('pulses', ())
    subdivision = np.median(np.diff(pulses)) * 1000 / 8 if len(pulses) >= 2 else 20.
    for start, end in _phrases(times, pulses):
        sl = slice(start, end)
        key = tuple(np.rint(gaps[start+1:end] / subdivision).astype(int))
        sound = np.column_stack((energy[sl], color[sl]))
        memory = [CENTER] * 3 if not route else route[-8:]
        target = _reprise(motifs, key, sound, memory[-1], limit[start], rng)
        path = _plan(memory, gaps[sl], energy[sl], pitch[sl], limit[sl],
                     wide[sl], hold[sl], target, rng)
        if target is None:
            motifs[key] = (sound, path)
        route.extend(path.tolist())
    return [dict(Time=int(t), X=int(CELLS[k, 0]), Y=int(CELLS[k, 1]))
            for t, k in zip(times_ms, route)]
