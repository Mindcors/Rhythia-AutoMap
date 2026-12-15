from __future__ import annotations

import argparse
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


def read_chart(data: bytes) -> tuple[int, np.ndarray, bytes]:
    if data.startswith(b'PK'):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            meta = json.loads(archive.read('map'))
            audio = archive.read('audio' if 'audio' in archive.namelist() else meta['AudioFileName'])
            return meta['Difficulty'], note_array(meta['Notes']), audio

    if not data.startswith(b'SS+m\x02\x00'):
        raise ValueError('Expected SSPM v2 or RHM')
    note_count, marker_count, difficulty = struct.unpack_from('<IIB', data, 34)
    audio_pos, audio_len = struct.unpack_from('<QQ', data, 64)
    defs_pos, defs_len, pos, size = struct.unpack_from('<4Q', data, 96)
    end = pos + size
    if end > len(data) or audio_pos + audio_len > len(data) or marker_count > size // 5:
        raise ValueError('Invalid SSPM chunk length')
    definitions = data[defs_pos:defs_pos + defs_len]
    note_def = b'\x08\x00ssp_note\x01\x07\x00'
    bpm_def = b'\x07\x00ssp_bpm\x01\x01\x00'
    if definitions not in (b'\x01' + note_def, b'\x02' + note_def + bpm_def):
        raise ValueError('Unsupported SSPM marker definitions')
    notes = []
    for _ in range(marker_count):
        time, kind, flag = struct.unpack_from('<IBB', data, pos)
        pos += 6
        if kind == 1 and definitions[0] == 2:
            continue
        if kind != 0 or flag not in (0, 1):
            raise ValueError('Unsupported SSPM marker')
        x, y = struct.unpack_from('<ff' if flag else '<BB', data, pos)
        pos += 8 if flag else 2
        notes.append((time, x, y))
    if len(notes) != note_count or pos != end:
        raise ValueError('SSPM note count or marker length mismatch')
    return difficulty, np.array(notes, dtype=float).reshape(-1, 3), data[audio_pos:audio_pos + audio_len]


def split_collection(archive: zipfile.ZipFile) -> dict[str, list[str]]:
    ordered = []
    for entry in archive.infolist():
        if entry.is_dir() or not entry.filename.lower().endswith(('.sspm', '.rhm')):
            continue
        slot, points, audio = read_chart(archive.read(entry))
        if slot == 3:
            duration = sf.info(io.BytesIO(audio)).duration
            ordered.append((len(np.unique(points[:, 0])) / duration, entry.filename))
    result = {'tune': [], 'control': []}
    for i, (_, name) in enumerate(sorted(ordered)):
        result['control' if i % 5 == 2 else 'tune'].append(name)
    return result


def compare(reference, generated, duration: float) -> dict:
    measures = chart_metrics(generated, duration)
    for tolerance in (25, 40):
        measures[f'f1_{tolerance}ms'] = timing_f1(reference[:, 0], generated[:, 0], tolerance)
    return dict(reference=chart_metrics(reference, duration), generated=measures)


def summarize(rows: list[dict]) -> dict:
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
    passed = {key: medians['generated'][key] is not None and lo <= medians['generated'][key] <= hi
              for key, (lo, hi) in TARGETS.items()}
    passed['all_fast_steps'] = fast_share is not None and fast_share >= .9
    return dict(tracks=len(rows), medians=medians, fast_unit_step_share=fast_share, passed=passed)


def evaluate(archive, names, seed):
    cfg = automap.settings(5, 1., None, 'auto')
    rows = []
    for i, name in enumerate(names, 1):
        print(f'[{i}/{len(names)}] {name}', flush=True)
        _, reference, audio = read_chart(archive.read(name))
        data, sr = automap.read_audio_blocks(io.BytesIO(audio))
        y = data.mean(axis=1)
        if sr != automap.SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=automap.SR)
        analysis = automap.analyze(y, None, None)
        times = automap.select_times(analysis, cfg, 0)
        notes = automap.place_notes(times, cfg, seed, analysis)
        rows.append(dict(name=name, **compare(reference, note_array(notes), analysis['duration'])))
    return dict(summary=summarize(rows), charts=rows)


def main():
    parser = argparse.ArgumentParser(description='Offline Auto 5 evaluation on a ZIP collection. Nothing is extracted to disk.')
    parser.add_argument('collection', type=Path)
    parser.add_argument('--split', choices=['tune', 'control', 'all'], default='tune')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path, help='Save per-track measurements and medians as JSON')
    parser.add_argument('--check', action='store_true', help='Exit with status 1 if any target fails')
    args = parser.parse_args()
    report = dict(generator=automap.VERSION, difficulty=5, seed=args.seed, splits={})
    with zipfile.ZipFile(args.collection) as archive:
        for split, names in split_collection(archive).items():
            if args.split in (split, 'all'):
                report['splits'][split] = evaluate(archive, names, args.seed)
    for split, result in report['splits'].items():
        print(split, json.dumps(result['summary'], indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    failed = any(not all(s['summary']['passed'].values()) for s in report['splits'].values())
    return int(args.check and failed)


if __name__ == '__main__':
    raise SystemExit(main())
