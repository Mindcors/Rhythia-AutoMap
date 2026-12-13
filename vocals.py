import librosa
import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import find_peaks


def _voice_track(y, sr, hop):
    n_fft = 2048
    cutoff = round(4000 * n_fft / sr)
    spectrum = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, win_length=1536)[:cutoff])
    hz = np.arange(len(spectrum)) * sr / n_fft
    spectrum *= np.clip((hz[:, None] - 65) / 420, 0, 1)
    background = uniform_filter1d(spectrum, round(sr / hop), axis=1)
    spectrum = np.maximum(spectrum - .65 * background, 0)
    level = np.linalg.norm(spectrum, axis=0)
    peaks = np.maximum(spectrum - uniform_filter1d(spectrum, 9, axis=0), 0)
    pitches = np.arange(40., 85., .5)
    bins = librosa.midi_to_hz(pitches) * n_fft / sr
    salience = np.zeros((len(pitches), len(level)), dtype=np.float32)
    strongest = np.zeros_like(salience)
    for harmonic in range(1, 10):
        indices = np.rint(bins * harmonic).astype(int)
        valid = indices < len(peaks)
        partial = peaks[indices[valid]]
        salience[valid] += partial
        strongest[valid] = np.maximum(strongest[valid], partial)

    salience -= .85 * strongest
    smoothed = uniform_filter1d(salience, 5, axis=1)
    best = smoothed.argmax(axis=0)
    strength = salience[best, np.arange(len(level))]
    clarity = strength / np.maximum(level, 1e-7)
    return pitches[best], strength, clarity


def vocal_events(y: np.ndarray, sr: int, hop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hop *= 2
    pitch, strength, clarity = _voice_track(y, sr, hop)
    floor = max(np.percentile(strength, 95) * .06, 1e-6)
    voiced = (uniform_filter1d(clarity, 5) > .32) & (strength > floor)
    voice = uniform_filter1d(strength, 3)
    scale = maximum_filter1d(voice, 17)
    rise = np.zeros_like(voice)
    rise[2:-2] = (voice[4:] - voice[:-4]) / np.maximum(scale[2:-2], 1e-6)

    smooth = median_filter(pitch, 5)
    stable = uniform_filter1d((voiced & (abs(pitch - smooth) <= 1)).astype(float), 5) >= .8
    change = np.zeros_like(pitch)
    change[4:-4] = (smooth[8:] - smooth[:-8]) * (stable[8:] & stable[:-8])
    change[(abs(change) < 1.5) | (abs(change) > 11)] = 0.
    score = np.maximum(np.where(rise >= .48, rise, 0.), np.minimum(abs(change) / 4, 1.))
    sustained = uniform_filter1d(voiced.astype(float), 5) >= .8
    score *= maximum_filter1d(sustained, 7)
    hits, _ = find_peaks(score, height=.35, distance=round(.09 * sr / hop))
    return hits * hop / sr, np.clip(score[hits], 0, 1), change[hits]
