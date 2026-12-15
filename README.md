# Rhythia AutoMap 1.4

Generate playable beatmaps for Rhythia from any local audio file — fully offline, no manual charting.

Supports MP3, OGG, WAV, FLAC (FFmpeg enables M4A/AAC and other formats).

## Features

- Automatic tempo and pulse tracking, with manual BPM and phase controls
- Auto plans short cursor phrases on the 3×3 grid. It uses broad sweeps on slower notes and single-cell steps on fast runs.
- Notes follow attacks in the bass, midrange and treble. Closely spaced accents produce streams, while sustained sounds keep a simpler pulse.
- Vocal analysis picks up sung pitch changes and the rhythm of voiced syllables, including repeated syllables in rap.
- Difficulty scale 1–10 (generator setting, not an official star rating)
- Exports `map.rhm` (Rhythia), `map.sspm` (SSPM v2), and `ssqe_raw.txt`
- A fresh cursor path on each run, reproducible with `--seed`

## Installation

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

FFmpeg is optional but recommended for non-WAV/OGG/FLAC inputs.

## Usage

```bash
python rhythia_automap.py "song.mp3" --difficulty 5 --preview
```

Start with **Auto 5** for a comfortable chart in difficulty slot 3/5.
Try **Auto 6** for more subdivisions and faster travel. The generator needs
only the song. It runs locally without a reference collection or model files.

Generated files are saved to `maps/<song_name>/` next to the script
(`map.rhm`, `map.sspm`, `ssqe_raw.txt`, `audio.ogg`, `report.json`).

Useful options:

```bash
python rhythia_automap.py song.mp3 -d 8 --bpm 174 --preview --overwrite
```

- `-d, --difficulty` — 1..10 (see table below)
- `--style` — procedural cursor steering: `auto` (default), `flow`, `stream`, `jump`, `chaos`, `alternating`, `staircase`, `wave`, `burst`, `syncopated`, `mixed`
- `--bpm`, `--beat-offset-ms` — override automatic beat tracking
- `--offset-ms` — shift notes in time
- `--no-vocals` — skip vocal analysis
- `--vocal-stem vocals.wav` — analyze a separate vocal recording aligned to the song
- `--density` — control how readily the generator admits weaker accents
- `--max-nps` — set a hard frequency limit. For example, `--max-nps 10` enforces at least 100 ms between notes.
- `--seed` — replay a path with the same audio, settings and generator version
- `--preview` — also export OGG with ticks at note times
- `-o, --out` — custom output directory

### Vocal timing

Vocal analysis runs offline by default. It follows groups of harmonics in the mix.
Lead instruments can resemble singing, and loud accompaniment can mask quiet vocals.
If you have an isolated vocal track, use the same starting point and keep any leading silence.

```bash
python rhythia_automap.py song.mp3 -d 5 --vocal-stem vocals.wav --preview
```

The full song supplies the beat grid and exported audio. From difficulty 4,
vocal accents can add notes between beats or reinforce nearby hits. Pitch changes
also steer the cursor up or down within the movement limits. The report lists
the analysis source, detected vocal events and pitch changes before note selection.

## Difficulty

Scale from 1 to 10. Each level has its own note cap (NPS), cursor speed,
jump range, and rhythmic grid. Fractional values (e.g. `6.5`) blend two levels.

| Level | Name | Feel |
|-------|----------|--------------------------------------------------------------|
| 1 | Beginner | Very sparse notes on the main beats, tiny steps |
| 2 | Easy | Beats only, short sweeps, comfortable pace |
| 3 | Easy Plus | First off-beats, two-note subdivisions, small steps |
| 4 | Normal | Steady beat map with occasional 8th notes and wider movement |
| 5 | Normal Plus | Auto allows 10 notes/s plus short accented runs up to 14 notes/s |
| 6 | Hard | Auto allows 12 notes/s plus accented runs up to 14 notes/s |
| 7 | Hard Plus | Faster streams, sharper turns, and wider moves on strong accents |
| 8 | Very Hard | Dense streams, occasional bursts, and faster cursor movement |
| 9 | Expert | 32nd-note grid, very dense streams, and larger accent-driven moves |
| 10 | Extreme | Maximum timing density and movement range; extreme and often unplayable |

Levels 9–10 are intentionally extreme and may be unplayable for most people.

### Styles

Auto uses phrase timing from level 4 up to, but excluding, level 8 with
`--density` above 0.5. It estimates a stable pulse for each tempo region,
checks subdivisions against the audio, and keeps recurring triplets, swing
and distinct syncopations. Level 5 allows up to three consecutive quick
subdivisions between accented notes, producing runs of 3, 5 or 7 notes.

From level 4, Auto compares routes over 4–16 notes at a time. Similar
passages can recall earlier movements with a rotation, reflection or varied
ending. At level 5 the cursor can travel up to 16 cells/s and cross two
columns and one row in one move. At level 6 the limits are 20 cells/s and
2.4 cells. Changing the seed varies the path while preserving musical timing.

- `auto` — phrase-based movement with short runs and wider moves on accents
- `flow` — smoother motion and smaller steps
- `stream` — denser timing with smooth cursor motion
- `jump` — wider turns and moves on stronger musical accents
- `alternating` — procedural changes in turning direction
- `staircase` — gradual directional drift with movement limits
- `wave` — curved motion steered by changes in sound energy
- `burst` — denser timing with stronger accent-driven movement
- `syncopated` — steering that reacts to off-beat note timing
- `mixed` — energy-driven motion with broader turns at higher difficulties
- `chaos` — seeded random movement, still respecting movement limits

Example: an easy-but-jumpy map — `python rhythia_automap.py song.mp3 -d 3 --style jump`

### Windows

Run `start_windows.bat` or `run_diagnostic_windows.bat`. After choosing the difficulty, press Enter or type `1` to include vocal analysis. Type `2` to skip it. Both modes keep the full song in the map.

Both launchers save a `run.log` in the output folder and generate a `preview.ogg` with audible ticks at note times.

### Reports and verification

`report.json` includes the seed, actual note count, peak NPS, minimum gap,
maximum speed and the following diagnostics.

- `tempo_regions` lists estimated local tempos and pulse lengths. With phrase timing, `estimated_bpm` comes from the longest region. `beat_grid_bpm` records the underlying beat tracker or manual BPM.
- `musical_sections` estimates intensity and section roles from dynamics, rhythm and spectral balance. The labels are approximate.
- `density_sections` counts notes in four-second windows, including rests.
- `quality` summarizes interval consistency, fast runs, movement, center use and returns. A metric is null if the chart has no qualifying events.

From a source checkout, run the unit tests without a collection. The release
ZIP includes the benchmark tool and omits the test suite.

```bash
python -m unittest discover -s tests
```

For an optional local comparison, pass a ZIP of SSPM v2 or RHM maps with embedded audio.

```bash
python benchmark.py "collection.zip" --split all --check --out maps/benchmark.json
```

The benchmark uses Auto 5 with seed 42 and vocal analysis enabled. It reads
maps by content and decodes each embedded track directly. Only difficulty
slot 3/5 is evaluated. After sorting by unique events per second and name,
the middle track in each group of five goes to the control set. Use
`--split tune` (default) for development and `--split control` to validate.

Timing F1 counts one-to-one matches of unique note times within 40 ms
without shifting either chart. Motion measurements use consecutive integer
positions on the 3×3 grid, excluding simultaneous pairs. `--check` enforces
the following targets on each selected split.

| Median across songs | Target |
|---|---|
| Adjacent intervals differing by at most 2 ms | 65–85% |
| Travel of at least two cells | 50–70% |
| Center notes | 2–6% |
| One-cell diagonal steps | ≤3% |
| Steps of one cell along an axis for gaps below 115 ms | ≥90% across songs and pooled steps |
| Peak notes in a sliding second | 7–12 |
| Timing F1 at 40 ms | ≥0.78 |

## Disclaimer

Difficulty is a generator scale, not official stars. Always playtest maps before sharing.
