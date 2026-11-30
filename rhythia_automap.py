from __future__ import annotations
import argparse
import base64
import bisect
import hashlib
import datetime
import io
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

import librosa
import numpy as np
import soundfile as sf

VERSION = '1.1.1'
SR, HOP = 22050, 256
KEYS = dict(zip('QWEASDZXC', [(0,0),(1,0),(2,0),(0,1),(1,1),(2,1),(0,2),(1,2),(2,2)]))
COVER = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=')


def stage(message: str) -> None:
    print('['+datetime.datetime.now().isoformat(timespec='seconds')+'] '+message, flush=True)


AUDIO_BLOCK_FRAMES = 4096


def read_audio_blocks(source) -> tuple[np.ndarray, int]:
    with sf.SoundFile(source, mode='r') as stream:
        sr, channels = stream.samplerate, stream.channels
        blocks = []
        while True:
            block = stream.read(AUDIO_BLOCK_FRAMES, dtype='float32', always_2d=True)
            if len(block) == 0:
                break
            blocks.append(block)
    data = np.concatenate(blocks, axis=0) if blocks else np.empty((0, channels), dtype=np.float32)
    return data, sr


def write_ogg_blocks(target, data: np.ndarray, sr: int) -> None:
    data = np.asarray(data)
    if data.ndim not in (1, 2):
        raise ValueError('Audio must be mono or frames-by-channels')
    channels = 1 if data.ndim == 1 else data.shape[1]
    with sf.SoundFile(target, mode='w', samplerate=sr, channels=channels,
                      format='OGG', subtype='VORBIS') as stream:
        for start in range(0, len(data), AUDIO_BLOCK_FRAMES):
            block = np.ascontiguousarray(data[start:start+AUDIO_BLOCK_FRAMES], dtype=np.float32)
            stream.write(block)


def load_audio(path: Path) -> tuple[np.ndarray, bytes]:
    with tempfile.TemporaryDirectory(prefix='rhythia_') as tmp:
        target = Path(tmp) / 'audio.ogg'
        ffmpeg = shutil.which('ffmpeg')
        if ffmpeg:
            stage('DECODE 1: FFmpeg -> temporary OGG')
            proc = subprocess.run([ffmpeg, '-v', 'error', '-nostdin', '-y', '-i',
                str(path.resolve()), '-vn', '-c:a', 'libvorbis', '-q:a', '5',
                str(target)], capture_output=True, text=True)
            if proc.returncode:
                raise ValueError('FFmpeg could not decode input: ' + proc.stderr[-1000:])
            audio_bytes = target.read_bytes()
        else:
            try:
                stage('DECODE 1: soundfile/libsndfile reads input (FFmpeg not found)')
                data, sr = read_audio_blocks(str(path))
                if data.shape[1] > 2:
                    data = data.mean(axis=1, keepdims=True)
                stage(f'DECODE 2: input read, {sr} Hz, {data.shape}; encoding OGG in {AUDIO_BLOCK_FRAMES}-frame blocks')
                write_ogg_blocks(str(target), data, sr)
                audio_bytes = target.read_bytes()
            except Exception as exc:
                raise ValueError('Cannot decode/encode audio. Install FFmpeg for M4A/AAC/other formats. ' + str(exc)) from exc
        stage('DECODE 3: reading embedded OGG with soundfile')
        data, sr = read_audio_blocks(io.BytesIO(audio_bytes))
    y = data.mean(axis=1)
    if sr != SR:
        stage(f'DECODE 4: resampling {sr} -> {SR} Hz')
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    if len(y) < SR or not np.isfinite(y).all():
        raise ValueError('Audio must contain at least 1 second of finite samples.')
    if np.max(np.abs(y)) < 1e-5:
        raise ValueError('Input is silent; no playable chart can be generated.')
    stage(f'DECODE OK: {len(y)/SR:.2f} seconds')
    return y, audio_bytes


def analyze(y: np.ndarray, bpm: float | None, beat_offset_ms: float | None) -> dict:
    stage('ANALYZE 1: broadband onset strength')
    full_env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    full_env /= max(float(np.percentile(full_env, 95)), 1e-8)
    stage('ANALYZE 2: bass onset strength')
    bass_env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP,
                    fmin=25, fmax=300, n_mels=24)
    bass_env /= max(float(np.percentile(bass_env, 95)), 1e-8)
    env = .5*full_env + .5*bass_env
    beat_env = .3*full_env + .7*bass_env
    stage('ANALYZE 3: RMS activity')
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    frames = np.arange(len(env))
    ft = librosa.frames_to_time(frames, sr=SR, hop_length=HOP)
    duration = len(y) / SR
    if bpm is None:
        stage('ANALYZE 4: automatic beat tracking (librosa/numba)')
        tempo, bf = librosa.beat.beat_track(onset_envelope=beat_env, sr=SR,
                    hop_length=HOP, trim=False)
        beats = librosa.frames_to_time(bf, sr=SR, hop_length=HOP)
        tempo = float(np.asarray(tempo).reshape(-1)[0])
        if len(beats) < 2 or tempo <= 0:
            raise ValueError('Beat tracking failed. Try --bpm 120 --beat-offset-ms 0.')
        step = float(np.median(np.diff(beats)))
        before = np.arange(beats[0] - step, -step, -step)[::-1]
        after = np.arange(beats[-1] + step, duration, step)
        beats = np.r_[before, beats, after]
        beats = beats[(beats >= 0) & (beats < duration)]
    else:
        tempo = bpm
        phase = (beat_offset_ms or 0) / 1000
        period = 60 / bpm
        first = phase + math.ceil(-phase / period) * period
        beats = np.arange(first, duration, period)
    stage('ANALYZE 5: onset detection')
    onset_frames = librosa.onset.onset_detect(onset_envelope=env, sr=SR,
        hop_length=HOP, normalize=False, delta=.25, units='frames')
    onsets = librosa.frames_to_time(onset_frames, sr=SR, hop_length=HOP)
    return dict(env=env, rms=rms, frame_times=ft, beats=beats, onsets=onsets,
                bpm=tempo, duration=duration)


PROFILES = [
    dict(nps=1.5, speed=3,   jump=1.0,  onset=.85, sub=1, stream=0,  burst=0,  jw=0.0, name='Beginner'),
    dict(nps=2.5, speed=5,   jump=1.0,  onset=.78, sub=1, stream=0,  burst=0,  jw=0.0, name='Easy'),
    dict(nps=4.0, speed=7,   jump=1.2,  onset=.70, sub=2, stream=0,  burst=0,  jw=0.05, name='Easy Plus'),
    dict(nps=6.0, speed=10,  jump=1.4,  onset=.62, sub=2, stream=0,  burst=0,  jw=0.10, name='Normal'),
    dict(nps=8.7, speed=14,  jump=1.7,  onset=.55, sub=2, stream=0,  burst=0,  jw=0.15, name='Normal Plus'),
    dict(nps=12., speed=20,  jump=2.0,  onset=.48, sub=4, stream=0,  burst=0,  jw=0.25, name='Hard'),
    dict(nps=16., speed=28,  jump=2.4,  onset=.40, sub=4, stream=4,  burst=0,  jw=0.40, name='Hard Plus'),
    dict(nps=24., speed=44,  jump=2.6,  onset=.32, sub=4, stream=4,  burst=8,  jw=0.60, name='Very Hard'),
    dict(nps=36., speed=70,  jump=2.8,  onset=.25, sub=8, stream=8,  burst=8,  jw=0.80, name='Expert'),
    dict(nps=48., speed=110, jump=2.85, onset=.18, sub=8, stream=8,  burst=16, jw=1.0, name='Extreme'),
]
STYLES = (
    'auto', 'flow', 'stream', 'jump', 'chaos',
    'alternating', 'staircase', 'wave', 'burst', 'syncopated', 'mixed'
)


def profile_at(difficulty: float) -> dict:
    d = min(max(difficulty, 1.), 10.)
    lo = int(math.floor(d)); hi = min(lo + 1, 10)
    t = d - lo
    if t <= 0 or lo == hi:
        return dict(PROFILES[lo-1])
    base = {}
    for k, v in PROFILES[lo-1].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            base[k] = v + (PROFILES[hi-1][k] - v) * t
        else:
            base[k] = v if t < .5 else PROFILES[hi-1][k]
    return base


def settings(difficulty: float, density: float, max_nps: float | None, style: str = 'auto') -> dict:
    p = profile_at(difficulty)
    cfg = dict(difficulty=difficulty, density=density, style=style,
        max_nps=max_nps if max_nps is not None else p['nps'],
        speed=p['speed'], max_jump=p['jump'],
        onset_threshold=max(.10, p['onset'] / density),
        subdivisions=max(1, int(round(p['sub']))),
        stream_subdivisions=int(p['stream']),
        burst_subdivisions=int(p['burst']),
        jump_weight=p['jw'], name=p['name'])
    if style == 'flow':
        cfg.update(jump_weight=0., stream_subdivisions=0, burst_subdivisions=0,
                   subdivisions=min(cfg['subdivisions'], 2), max_jump=min(cfg['max_jump'], 1.5))
    elif style == 'stream':
        cfg.update(jump_weight=0., subdivisions=max(cfg['subdivisions'], 4),
                   stream_subdivisions=max(cfg['stream_subdivisions'], 4),
                   speed=max(cfg['speed'], 24.))
    elif style == 'jump':
        cfg.update(jump_weight=1., max_jump=max(cfg['max_jump'], 2.2),
                   speed=max(cfg['speed'], 28.))
    elif style == 'chaos':
        cfg.update(jump_weight=0.)
    elif style == 'alternating':
        cfg.update(jump_weight=0., subdivisions=max(1, cfg['subdivisions']))
    elif style in ('staircase', 'wave'):
        cfg.update(jump_weight=0., max_jump=min(cfg['max_jump'], 1.8))
    elif style == 'burst':
        cfg.update(jump_weight=.25, subdivisions=max(2, cfg['subdivisions']),
                   stream_subdivisions=max(4, cfg['stream_subdivisions']),
                   burst_subdivisions=max(8, cfg['burst_subdivisions']))
    elif style == 'syncopated':
        cfg.update(jump_weight=0., subdivisions=max(4, cfg['subdivisions']),
                   stream_subdivisions=0)
    return cfg


def select_times(a: dict, cfg: dict, shift_ms: float) -> list[int]:
    ft, env, rms = a['frame_times'], a['env'], a['rms']
    activity_floor = max(1e-5, float(rms.max()) * .035)
    min_gap = math.ceil(1000 / cfg['max_nps'])

    def active(t: float) -> bool:
        i = int(round(t * SR / HOP))
        return bool(rms[max(0,i-2):min(len(rms),i+3)].max(initial=0) > activity_floor)
    def strength(t: float) -> float:
        i = int(round(t * SR / HOP))
        return float(env[max(0,i-2):min(len(env),i+3)].max(initial=0))
    onsets = np.asarray(a['onsets'], dtype=float)
    def onset_match(t: float, tolerance: float) -> float | None:
        i = bisect.bisect_left(onsets, t - tolerance)
        return float(onsets[i]) if i < len(onsets) and onsets[i] <= t + tolerance else None

    beats = a['beats']
    subdivisions = cfg['subdivisions']
    base_stream = cfg.get('stream_subdivisions', 0)
    burst = cfg.get('burst_subdivisions', 0)
    stream_floor = max(float(np.percentile(rms, 65)), float(rms.max()) * .18) * .5
    grid: list[float] = []
    candidates: dict[int,float] = {}

    def add(t: float, score: float):
        if 0 <= t < a['duration'] and active(t):
            ms = int(round(t*1000 + shift_ms))
            if 0 <= ms < int(a['duration']*1000):
                candidates[ms] = max(candidates.get(ms, -1), score)
    stride = max(1, round((2 if cfg['difficulty'] < 2 else 1) / cfg['density']))
    for i, t in enumerate(beats):
        if i % stride == 0:
            add(float(t), 2.4 + .3 * min(strength(t), 3))

        grid.append(float(t))
        if i + 1 == len(beats):
            break
        period = float(beats[i + 1] - t)
        grid.extend(float(t + period * j / subdivisions) for j in range(1, subdivisions))
        if not base_stream:
            continue
        energy = float(np.interp(t + period / 2, ft[:len(rms)], rms[:len(ft)]))
        if energy < stream_floor:
            continue

        division = base_stream
        if burst > base_stream and energy >= stream_floor * 1.3:
            tolerance = min(.04, .45 * period / burst)
            accents = 0
            for j in range(1, burst):
                if (j * base_stream) % burst == 0:
                    continue
                hit = onset_match(t + period * j / burst, tolerance)
                if hit is not None and strength(hit) >= cfg['onset_threshold']:
                    accents += 1
            if accents >= 2:
                division = burst
        while division > 1 and period / division * 1000 < min_gap:
            division //= 2
        if cfg['density'] < .8:
            division = max(1, division // 2)
        for j in range(1, division):
            time = float(t + period * j / division)
            hit = onset_match(time, min(.045, .45 * period / division))
            score = 1.2 if hit is None else 2.2 + .45 * min(strength(hit), 3)
            add(time, score)

    for t in onsets:
        s = strength(float(t))
        if s < cfg['onset_threshold']:
            continue
        i = bisect.bisect_left(grid, t)
        near = grid[max(0, i - 1):i + 1]
        if near:
            nearest = min(near, key=lambda point: abs(point - t))
            if abs(nearest - t) <= .045:
                if subdivisions > 1:
                    add(nearest, 1.7 + .45 * min(s, 3))
                continue
        if cfg['difficulty'] >= 4 and s >= 1.35 * cfg['onset_threshold']:
            add(float(t), 1.1 + .35 * min(s, 3))

    chosen: list[int] = []
    for ms in sorted(candidates, key=lambda ms: (-candidates[ms], ms)):
        i = bisect.bisect_left(chosen, ms)
        if i and ms - chosen[i - 1] < min_gap:
            continue
        if i < len(chosen) and chosen[i] - ms < min_gap:
            continue
        chosen.insert(i, ms)
    return chosen


def adjacent_pairs() -> list[str]:
    names = list(KEYS)
    return [a+b for i,a in enumerate(names) for b in names[i+1:]
            if max(abs(KEYS[a][0]-KEYS[b][0]), abs(KEYS[a][1]-KEYS[b][1])) <= 1]


def place_notes(times: list[int], cfg: dict, seed: int, analysis: dict | None = None,
                note_offset_ms: float = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    style = cfg.get('style', 'auto')
    cells = np.array(list(KEYS.values()), dtype=float)
    prev = np.array([1., 1.])
    heading = np.array([1., 0.])
    beats = np.asarray((analysis or {}).get('beats', []), dtype=float)
    beat_period = float(np.median(np.diff(beats))) if len(beats) > 1 else .5
    env = np.asarray((analysis or {}).get('env', []), dtype=float)
    rms = np.asarray((analysis or {}).get('rms', []), dtype=float)
    frame_times = np.asarray((analysis or {}).get('frame_times', []), dtype=float)
    env_scale = max(float(np.percentile(env, 90)) if len(env) else 0, 1e-6)
    rms_scale = max(float(np.percentile(rms, 85)) if len(rms) else 0, 1e-6)
    out = []
    for i, ms in enumerate(times):
        t = (ms - note_offset_ms) / 1000
        dt = (ms - times[i - 1]) / 1000 if i else 1.
        limit = min(cfg['max_jump'], cfg['speed'] * dt)
        steps = cells - prev
        dist = np.linalg.norm(steps, axis=1)
        allowed = np.where(dist <= limit + 1e-8)[0]

        frame = int(np.searchsorted(frame_times, t)) if len(frame_times) else 0
        env_value = float(env[min(frame, len(env)-1)]) if len(env) else 0.
        rms_value = float(rms[min(frame, len(rms)-1)]) if len(rms) else 0.
        onset_energy = float(np.clip(env_value / env_scale, 0, 1.5))
        loudness = float(np.clip(rms_value / rms_scale, 0, 1.5))
        beat_index, beat_distance = 0, 1.
        if len(beats):
            beat_index = bisect.bisect_left(beats, t)
            if beat_index == len(beats) or (beat_index and t - beats[beat_index - 1] <= beats[beat_index] - t):
                beat_index -= 1
            beat_distance = abs(float(beats[beat_index]) - t)
        on_beat = float(np.clip(1 - beat_distance / max(beat_period * .22, .035), 0, 1))
        downbeat = float(beat_index % 4 == 0) * on_beat
        energy = float(np.clip(.48 * onset_energy + .32 * loudness + .14 * on_beat + .06 * downbeat, 0, 1))

        turn = rng.normal(0, .16 + .38 * energy)
        if onset_energy > .70:
            turn += float(rng.choice((-1, 1))) * (.25 + .65 * min(onset_energy, 1))
        if style in ('flow', 'stream'):
            turn *= .55
        elif style in ('jump', 'burst'):
            turn *= 1.35
        elif style == 'alternating':
            turn += float(rng.choice((-1, 1))) * (.18 + .48 * energy)
        elif style == 'staircase':
            turn += .32 if heading[0] * heading[1] >= 0 else -.32
        elif style == 'wave':
            turn += .42 * (onset_energy - loudness)
        elif style == 'chaos':
            turn = float(rng.uniform(-math.pi, math.pi))
        elif style == 'syncopated':
            turn += (.65 if on_beat < .35 else -.25) * (1 if onset_energy >= loudness else -1)
        elif style in ('auto', 'mixed') and cfg['difficulty'] >= 7:
            turn *= 1 + .35 * energy
        angle = math.atan2(heading[1], heading[0]) + turn
        heading = np.array([math.cos(angle), math.sin(angle)])
        outward = ((prev == 0) & (heading < 0)) | ((prev == 2) & (heading > 0))
        heading[outward] *= -1

        movement = .25 + energy * (.35 + cfg['jump_weight'] * cfg['max_jump'] * .75)
        if style in ('flow', 'stream'):
            movement *= .8
        elif style in ('jump', 'burst'):
            movement *= 1.25
        desired_step = min(limit, max(1., movement))
        target = np.clip(prev + heading * desired_step, 0, 2)

        if style == 'chaos':
            idx = int(allowed[rng.integers(len(allowed))])
        else:
            cost = np.linalg.norm(cells - target, axis=1)
            cost += .35 * np.abs(dist - desired_step)
            if len(allowed) > 1:
                cost[dist < .1] += .55 + .45 * (1 - energy)
            if style in ('flow', 'wave', 'stream'):
                cross = heading[0] * steps[:, 1] - heading[1] * steps[:, 0]
                cost += .12 * np.abs(cross)
            idx = int(allowed[np.argmin(cost[allowed])])
        pos = cells[idx]
        out.append(dict(Time=int(ms), X=int(pos[0]), Y=int(pos[1])))
        prev = pos.copy()
    return out


def str16(s: str) -> bytes:
    data = s.encode('utf-8')
    if len(data)>65535: raise ValueError('Metadata string too long')
    return struct.pack('<H',len(data)) + data


def write_sspm(path: Path, meta: dict, audio: bytes) -> None:
    notes = meta['Notes']
    markers = b''.join(struct.pack('<IBBBB',n['Time'],0,0,n['X'],n['Y']) for n in notes)
    metadata = str16(meta['LegacyId']) + str16(meta['Title']) + str16(meta['SongName'])
    metadata += struct.pack('<H',len(meta['Mappers'])) + b''.join(str16(m) for m in meta['Mappers'])
    custom = struct.pack('<H',2) + str16('difficulty_name') + b'\x09' + str16(meta['CustomDifficultyName'])
    custom += str16('automap_generator') + b'\x09' + str16('rhythia-automap/'+VERSION)
    definitions = b'\x01' + str16('ssp_note') + b'\x01\x07\x00'
    chunks = [custom,audio,COVER,definitions,markers]
    offset = 128 + len(metadata)
    pointers = b''
    for chunk in chunks:
        pointers += struct.pack('<QQ',offset,len(chunk)); offset += len(chunk)
    header = b'SS+m' + struct.pack('<H',2) + bytes(4) + hashlib.sha1(markers).digest()
    header += struct.pack('<IIIBHBBB',meta['Duration'],len(notes),len(notes),meta['Difficulty'],0,1,1,0)
    assert len(header)==48 and len(pointers)==80
    path.write_bytes(header+pointers+metadata+b''.join(chunks))


def export_chart(out: Path, title: str, artist: str, mapper: str, audio: bytes,
                 notes: list[dict], a: dict, cfg: dict, args: argparse.Namespace) -> dict:
    label = f'Auto {cfg["name"]} {cfg["difficulty"]:g}'
    slot = 1 if cfg['difficulty']<3 else 2 if cfg['difficulty']<5 else 3 if cfg['difficulty']<7 else 4 if cfg['difficulty']<9 else 5
    identity = hashlib.sha256(audio+json.dumps(notes,sort_keys=True).encode()).hexdigest()[:24]
    meta = dict(OnlineId=None, OnlineStatus=None, LegacyId='automap_'+identity,
        SongName=f'{artist} - {title}' if artist else title,
        Mappers=[mapper], Title=f'{artist} - {title}' if artist else title,
        Duration=int(a['duration']*1000), Difficulty=slot,
        CustomDifficultyName=label, StarRating=0, Notes=notes,
        AudioFileName='audio', ImagePath='cover')
    out.mkdir(parents=True,exist_ok=True)
    paths = [out/'map.rhm',out/'map.sspm',out/'ssqe_raw.txt',out/'audio.ogg',out/'report.json']
    if args.preview: paths.append(out/'preview.ogg')
    if not args.overwrite and any(p.exists() for p in paths):
        raise ValueError('Output exists. Choose another --out directory or pass --overwrite.')
    with zipfile.ZipFile(paths[0],'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('map',json.dumps(meta,ensure_ascii=False,separators=(',',':')))
        z.writestr('audio',audio); z.writestr('cover',COVER)
    write_sspm(paths[1],meta,audio)
    raw = '0,' + ','.join(f'{2-n["X"]}|{2-n["Y"]}|{n["Time"]}' for n in notes)
    paths[2].write_text(raw,encoding='utf-8')
    paths[3].write_bytes(audio)
    gaps = np.diff([n['Time'] for n in notes])/1000
    distances = np.linalg.norm(np.diff([[n['X'],n['Y']] for n in notes],axis=0),axis=1) if len(notes)>1 else np.array([])
    t = np.array([n['Time'] for n in notes])
    peak_nps = max(int(np.searchsorted(t,ms+1000,side='left')-i) for i,ms in enumerate(t))
    report = dict(generator='rhythia-automap/'+VERSION, input=args.audio.name,
        difficulty_note='Generator scale only, not official stars or a guaranteed game rating.',
        config=cfg, difficulty_label=label, estimated_bpm=round(a['bpm'],3), manual_bpm=args.bpm,
        beat_offset_ms=args.beat_offset_ms, note_offset_ms=args.offset_ms,
        seed=args.seed, duration_seconds=round(a['duration'],3), notes=len(notes),
        first_note_ms=int(t[0]), last_note_ms=int(t[-1]),
        average_nps=round(len(notes)/a['duration'],3), peak_one_second_nps=peak_nps,
        min_gap_ms=int(round(gaps.min()*1000)) if len(gaps) else None,
        max_cursor_speed_cells_per_second=round(float(np.max(distances/gaps)),3) if len(gaps) else 0,
        tested_in_game=False)
    paths[4].write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def preview_audio(y: np.ndarray, notes: list[dict], path: Path) -> None:
    result = y.copy() * .45
    tt = np.arange(int(SR*.035))/SR
    tick = .45*np.sin(2*np.pi*1700*tt)*np.exp(-tt*110)
    for n in notes:
        i = int(n['Time']*SR/1000)
        size = min(len(tick),len(result)-i)
        if size>0: result[i:i+size] += tick[:size]
    write_ogg_blocks(str(path),np.clip(result,-1,1),SR)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Audio -> Rhythia RHM / SSPM / SSQE text. Local/offline; difficulty is NOT official stars.')
    p.add_argument('audio',type=Path,help='MP3, OGG, WAV, FLAC; FFmpeg enables M4A/AAC etc.')
    p.add_argument('--difficulty','-d',type=float,default=5,help='Generator scale 1..10 (Beginner..Extreme); 9-10 = extreme streams and jumps, NOT official stars')
    p.add_argument('--style',choices=STYLES,default='auto',help='Procedural cursor steering: auto, flow, stream, jump, chaos, alternating, staircase, wave, burst, syncopated, mixed')
    p.add_argument('--out','-o',type=Path,help='Output directory; default: <script_dir>/maps/<song_name>')
    p.add_argument('--bpm',type=float,help='Override beat tracker with a constant BPM')
    p.add_argument('--beat-offset-ms',type=float,help='Beat-grid phase, only with --bpm; default 0')
    p.add_argument('--offset-ms',type=float,default=0,help='Shift notes only: positive = later, negative = earlier')
    p.add_argument('--density',type=float,default=1,help='Density multiplier .25..2 (not a guaranteed NPS target)')
    p.add_argument('--max-nps',type=float,help='Limit frequency 0.5..60; also enforces minimum gap 1000/NPS ms')
    p.add_argument('--seed',type=int,default=42,help='Nonnegative deterministic pattern seed')
    p.add_argument('--title',help='Song title; defaults to input filename')
    p.add_argument('--artist',default='')
    p.add_argument('--mapper',default='Rhythia AutoMap')
    p.add_argument('--preview',action='store_true',help='Also export audio with ticks at note times')
    p.add_argument('--overwrite',action='store_true',help='Allow overwriting known generated files')
    return p


def default_output_dir(audio: Path) -> Path:
    """maps/<song name> next to this script; _2, _3... suffix if it already exists."""
    name = re.sub(r'[<>:"/\\|?*]', '_', audio.stem).strip(' .') or 'song'
    root = Path(__file__).resolve().parent / 'maps'
    out = root / name
    n = 2
    while out.exists():
        out = root / f'{name}_{n}'
        n += 1
    return out


def main() -> int:
    p = parser(); args = p.parse_args()
    if not args.audio.is_file(): p.error('Audio file does not exist')
    for name,lo,hi in [('difficulty',1,10),('density',.25,2),('max_nps',.5,60),('bpm',20,400)]:
        v = getattr(args,name)
        if v is not None and (not math.isfinite(v) or not lo<=v<=hi): p.error(f'{name} must be in {lo}..{hi}')
    if args.seed<0: p.error('seed must be nonnegative')
    if not math.isfinite(args.offset_ms): p.error('offset-ms must be finite')
    if args.beat_offset_ms is not None and (args.bpm is None or not math.isfinite(args.beat_offset_ms)):
        p.error('--beat-offset-ms requires --bpm and a finite value')
    if args.out is None:
        args.out = default_output_dir(args.audio)
    args.out = args.out.expanduser().resolve()
    try:
        print('Output folder: '+str(args.out),flush=True)
        print('Decoding and analyzing audio...',flush=True)
        y,audio = load_audio(args.audio)
        a = analyze(y,args.bpm,args.beat_offset_ms)
        cfg = settings(args.difficulty,args.density,args.max_nps,args.style)
        stage('MAP 1: selecting note times')
        times = select_times(a,cfg,args.offset_ms)
        if not times: raise ValueError('No active notes found. Check BPM, offsets or audio volume.')
        stage('MAP 2: placing notes')
        notes = place_notes(times,cfg,args.seed,a,args.offset_ms)
        stage('SAVE: writing map files')
        report = export_chart(args.out,args.title or args.audio.stem,args.artist,args.mapper,audio,notes,a,cfg,args)
        if args.preview:
            stage('PREVIEW: writing OGG')
            preview_audio(y,notes,args.out/'preview.ogg')
        expected = ['map.rhm','map.sspm','ssqe_raw.txt','audio.ogg','report.json']
        if args.preview: expected.append('preview.ogg')
        for filename in expected:
            path = args.out / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise OSError('Output file was not saved: '+str(path))
        with zipfile.ZipFile(args.out/'map.rhm') as archive:
            bad = archive.testzip()
            if bad: raise OSError('RHM verification failed: '+bad)
        print(f'Done: {args.out} | BPM ~{a["bpm"]:.1f} | {len(notes)} notes | peak {report["peak_one_second_nps"]} NPS')
        for filename in expected:
            path = args.out / filename
            print(f'SAVED: {path} ({path.stat().st_size} bytes)')
        print('Import map.rhm into Rhythia, or use map.sspm / ssqe_raw.txt for compatible editors.')
        print('Difficulty is a generator scale, not official stars. Playtest before sharing.')
        return 0
    except (ValueError,OSError,RuntimeError) as exc:
        import traceback
        traceback.print_exc()
        print('Error: '+str(exc),file=sys.stderr,flush=True); return 1

if __name__=='__main__':
    raise SystemExit(main())
