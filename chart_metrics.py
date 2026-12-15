from __future__ import annotations

import numpy as np

from rhythm import FAST_GAP_MS


def note_array(notes: list[dict]) -> np.ndarray:
    return np.array([(n['Time'], n['X'], n['Y']) for n in notes], dtype=float).reshape(-1, 3)


def timing_f1(reference, generated, tolerance_ms: int = 40) -> float:
    target, actual = np.unique(reference), np.unique(generated)
    i = j = matches = 0
    while i < len(target) and j < len(actual):
        delta = target[i] - actual[j]
        if abs(delta) <= tolerance_ms:
            matches += 1
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return 2 * matches / max(1, len(target) + len(actual))


def chart_metrics(points: np.ndarray, duration: float) -> dict:
    t, xy = points[:, 0], points[:, 1:]
    if not len(t) or duration <= 0 or np.any(np.diff(t) < 0):
        raise ValueError('Expected a non-empty ordered chart and positive audio duration')
    times = np.unique(t)
    gaps = np.diff(times)
    peak = np.max(np.searchsorted(times, times + 1000) - np.arange(len(times)))

    def share(values):
        return float(np.mean(values)) if len(values) else None

    edges = np.flatnonzero(np.diff(np.r_[False, gaps < FAST_GAP_MS, False]))
    runs = [(a, b) for a, b in edges.reshape(-1, 2) if b - a >= 2]
    lengths = [int(b - a + 1) for a, b in runs]
    evenly_spaced = [np.ptp(gaps[a:b]) <= 2 for a, b in runs]

    valid = np.all((xy == np.rint(xy)) & (xy >= 0) & (xy <= 2), axis=1)
    dt = np.diff(t)
    pairs = valid[1:] & valid[:-1] & (dt > 0)
    lengths_sq = np.sum(np.diff(xy, axis=0) ** 2, axis=1)
    speed = np.sqrt(lengths_sq[pairs]) * 1000 / dt[pairs]
    fast = pairs & (dt < FAST_GAP_MS)
    windows = np.arange(times[0], times[-1] + 1, 4000)
    counts = np.diff(np.searchsorted(times, windows))
    return dict(
        events=len(times),
        average_nps=len(times) / duration,
        peak_one_second_nps=int(peak),
        equal_interval_share=share(np.abs(np.diff(gaps)) <= 2),
        density_cv_4s=float(np.std(counts) / counts.mean()) if len(counts) and counts.mean() else None,
        fast_runs=len(runs),
        longest_fast_run=max(lengths, default=0),
        even_fast_run_share=share(evenly_spaced),
        wide_step_share=share(lengths_sq[pairs] >= 4),
        short_diagonal_share=share(lengths_sq[pairs] == 2),
        center_share=share(np.all(xy[valid] == 1, axis=1)),
        immediate_return_share=share(np.all(xy[2:] == xy[:-2], axis=1)[pairs[1:] & pairs[:-1]]),
        fast_steps=int(fast.sum()),
        fast_unit_step_share=share(lengths_sq[fast] == 1),
        p95_speed=float(np.percentile(speed, 95)) if len(speed) else None,
    )


def density_sections(times_ms: np.ndarray, duration: float, length: int = 4) -> list[dict]:
    starts = np.arange(0, duration, length)
    boundaries = np.append(starts, duration)
    counts = np.diff(np.searchsorted(times_ms, boundaries * 1000))
    return [dict(start_s=int(start), end_s=round(float(end), 3), notes=int(count),
                 nps=round(float(count / (end - start)), 3))
            for start, end, count in zip(starts, boundaries[1:], counts)]
