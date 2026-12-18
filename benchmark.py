from __future__ import annotations

import argparse
from contextlib import nullcontext
import io
import json
from pathlib import Path
import struct
import zipfile

import librosa
import numpy as np
import soundfile as sf

import rhythia_automap as automap
from chart_metrics import chart_metrics, note_array, timing_f1


TARGETS = {
    'equal_interval_share': (.65, .85),
    'wide_step_share': (.50, .70),
    'center_share': (.02, .06),
    'short_diagonal_share': (0., .03),
    'fast_unit_step_share': (.90, 1.),
    'peak_one_second_nps': (7., 12.),
    'f1_40ms': (.78, 1.),
}


def _v1_chunk(data, pos):
    if not data[pos]:
        return pos + 1, pos + 1
    size, = struct.unpack_from('<Q', data, pos + 1)
    start = pos + 9
    if start + size > len(data):
        raise ValueError('Invalid SSPM v1 chunk length')
    return start, start + size


def _read_v1(data: bytes):
    pos = 8
    for _ in range(3):
        pos = data.index(b'\n', pos) + 1
    note_count, difficulty = struct.unpack_from('<IB', data, pos + 4)
    _, cover_end = _v1_chunk(data, pos + 9)
    start, pos = _v1_chunk(data, cover_end)
    audio = data[start:pos]
    if audio.startswith(b'\0'):
        unpadded = audio.lstrip(b'\0')
        if unpadded.startswith(b'\xff'):
            audio = unpadded
    return difficulty, _notes(data, pos, len(data), note_count, note_count, version=1), audio


def _read_v2(data: bytes):
    note_count, marker_count, difficulty = struct.unpack_from('<IIB', data, 34)
    audio_pos, audio_len = struct.unpack_from('<QQ', data, 64)
    defs_pos, defs_len, pos, size = struct.unpack_from('<4Q', data, 96)
    if max(pos + size, audio_pos + audio_len, defs_pos + defs_len) > len(data):
        raise ValueError('Invalid SSPM chunk length')
    definitions = data[defs_pos:defs_pos + defs_len]
    note_def = b'\x08\x00ssp_note\x01\x07\x00'
    bpm_def = b'\x07\x00ssp_bpm\x01\x01\x00'
    if definitions not in (b'\x01' + note_def, b'\x02' + note_def + bpm_def):
        raise ValueError('Unsupported SSPM marker definitions')
    points = _notes(data, pos, pos + size, note_count, marker_count, version=2,
                    has_bpm=definitions[0] == 2)
    return difficulty, points, data[audio_pos:audio_pos + audio_len]


def _notes(data, pos, end, note_count, marker_count, *, version, has_bpm=False):
    if marker_count > (end - pos) // 5:
        raise ValueError('Invalid SSPM marker count')
    notes = []
    for _ in range(marker_count):
        if version == 1:
            time, flag = struct.unpack_from('<IB', data, pos)
            pos += 5
        else:
            time, kind, flag = struct.unpack_from('<IBB', data, pos)
            pos += 6
            if kind == 1 and has_bpm:
                continue
            if kind != 0:
                raise ValueError('Unsupported SSPM marker')
        if flag not in (0, 1):
            raise ValueError('Unsupported SSPM position')
        x, y = struct.unpack_from('<ff' if flag else '<BB', data, pos)
        pos += 8 if flag else 2
        notes.append((time, x, y))
    if len(notes) != note_count or pos != end:
        raise ValueError('SSPM note count or marker length mismatch')
    return np.array(notes, dtype=float).reshape(-1, 3)


def read_chart(data: bytes) -> tuple[int, np.ndarray, bytes]:
    if data.startswith(b'PK'):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            meta = json.loads(archive.read('map'))
            names = archive.namelist()
            name = 'audio' if 'audio' in names else meta.get('AudioFileName')
            audio = archive.read(name) if name in names else b''
            difficulty, points = meta['Difficulty'], note_array(meta['Notes'])
    else:
        try:
            if data.startswith(b'SS+m\x01\x00'):
                difficulty, points, audio = _read_v1(data)
            elif data.startswith(b'SS+m\x02\x00'):
                difficulty, points, audio = _read_v2(data)
            else:
                raise ValueError('Expected SSPM v1, SSPM v2 or RHM')
        except (IndexError, struct.error) as exc:
            raise ValueError('Truncated SSPM data') from exc
    if np.any(np.diff(points[:, 0]) < 0):
        points = points[np.argsort(points[:, 0], kind='stable')]
    return difficulty, points, audio


def _read(source, name):
    return (source / name).read_bytes() if isinstance(source, Path) else source.read(name)


def split_collection(source: Path | zipfile.ZipFile, slot: int = 3,
                     skipped: list[str] | None = None) -> dict[str, list[str]]:
    if isinstance(source, Path):
        names = (p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file())
    else:
        names = source.namelist()
    ordered = []
    for name in names:
        if not name.lower().endswith(('.sspm', '.rhm')):
            continue
        difficulty, points, audio = read_chart(_read(source, name))
        if difficulty != slot:
            continue
        if not audio:
            if skipped is not None:
                skipped.append(name)
            continue
        duration = sf.info(io.BytesIO(audio)).duration
        ordered.append((len(np.unique(points[:, 0])) / duration, name))
    result = {'tune': [], 'control': []}
    for i, (_, name) in enumerate(sorted(ordered)):
        result['control' if i % 5 == 2 else 'tune'].append(name)
    return result


def compare(reference, generated, duration: float) -> dict:
    measures = chart_metrics(generated, duration)
    for tolerance in (15, 25, 40):
        measures[f'f1_{tolerance}ms'] = timing_f1(reference[:, 0], generated[:, 0], tolerance)
    edges = np.append(np.arange(0, duration, 4), duration) * 1000
    counts = [np.diff(np.searchsorted(np.unique(p[:, 0]), edges)) for p in (reference, generated)]
    measures['density_mae_4s'] = float(np.abs(counts[0] - counts[1]).sum() / duration)
    return dict(reference=chart_metrics(reference, duration), generated=measures)


def summarize(rows: list[dict], difficulty: float = 5) -> dict:
    if not rows:
        raise ValueError('No matching charts in this split')
    medians = {}
    for side in ('reference', 'generated'):
        medians[side] = {}
        for key in rows[0][side]:
            values = [r[side][key] for r in rows if r[side][key] is not None]
            medians[side][key] = float(np.median(values)) if values else None
    total = sum(r['generated']['fast_steps'] for r in rows)
    unit = sum((r['generated']['fast_unit_step_share'] or 0.) * r['generated']['fast_steps']
               for r in rows)
    fast_share = unit / total if total else None
    passed = {}
    if difficulty == 5:
        passed = {key: medians['generated'][key] is not None and lo <= medians['generated'][key] <= hi
                  for key, (lo, hi) in TARGETS.items()}
        passed['all_fast_steps'] = fast_share is not None and fast_share >= .9
    return dict(tracks=len(rows), medians=medians, fast_unit_step_share=fast_share, passed=passed)


def evaluate(source, names, seed, difficulty=5):
    cfg = automap.settings(difficulty, 1., None, 'auto')
    rows = []
    for i, name in enumerate(names, 1):
        print(f'[{i}/{len(names)}] {name}', flush=True)
        _, reference, audio = read_chart(_read(source, name))
        data, sr = automap.read_audio_blocks(io.BytesIO(audio))
        y = data.mean(axis=1)
        if sr != automap.SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=automap.SR)
        analysis = automap.analyze(y, None, None)
        times = automap.select_times(analysis, cfg, 0, seed=seed)
        notes = automap.place_notes(times, cfg, seed, analysis)
        rows.append(dict(name=name, **compare(reference, note_array(notes), analysis['duration'])))
    return dict(summary=summarize(rows, difficulty), charts=rows)


def main():
    parser = argparse.ArgumentParser(description='Offline Auto evaluation on a folder or ZIP of SSPM and RHM files.')
    parser.add_argument('collection', type=Path)
    parser.add_argument('-d', '--difficulty', type=float, default=5, help='Auto difficulty 1..10 (default 5)')
    parser.add_argument('--split', choices=['tune', 'control', 'all'], default='tune')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path, help='Save per-track measurements and medians as JSON')
    parser.add_argument('--check', action='store_true', help='Exit with status 1 if any target fails')
    args = parser.parse_args()
    if not 1 <= args.difficulty <= 10:
        parser.error('difficulty must be in 1..10')
    if args.seed < 0:
        parser.error('seed must be nonnegative')
    if args.check and args.difficulty != 5:
        parser.error('--check targets apply only to Auto 5')
    slot = automap.difficulty_slot(args.difficulty)
    report = dict(generator=automap.VERSION, difficulty=args.difficulty, slot=slot,
                  seed=args.seed, splits={}, missing_audio=[])
    collection = nullcontext(args.collection) if args.collection.is_dir() else zipfile.ZipFile(args.collection)
    with collection as source:
        splits = split_collection(source, slot, report['missing_audio'])
        for name in report['missing_audio']:
            print(f'Skipping chart without embedded audio: {name}')
        for split, names in splits.items():
            if names and args.split in (split, 'all'):
                report['splits'][split] = evaluate(source, names, args.seed, args.difficulty)
    if not report['splits']:
        parser.error(f'No charts with audio in slot {slot} for this split')
    for split, result in report['splits'].items():
        print(split, json.dumps(result['summary'], indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    failed = any(not all(s['summary']['passed'].values()) for s in report['splits'].values())
    return int(args.check and failed)


if __name__ == '__main__':
    raise SystemExit(main())
