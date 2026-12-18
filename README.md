# Rhythia AutoMap 1.5

Generate playable beatmaps for Rhythia from any local audio file — fully offline, no manual charting.

Supports MP3, OGG, WAV, FLAC, M4A, AAC and MP4 audio.

## Features

- Automatic tempo and pulse tracking, with manual BPM and phase controls
- Auto plans short cursor phrases on the 3×3 grid. The available time, song energy and difficulty determine the reach of each step.
- Notes follow attacks in the bass, midrange and treble. Closely spaced accents produce streams, while sustained sounds keep a simpler pulse.
- Vocal analysis picks up sung pitch changes and the rhythm of voiced syllables, including repeated syllables in rap.
- Difficulty scale 1–10 (generator setting, not an official star rating)
- Exports `map.rhm` (Rhythia), `map.sspm` (SSPM v2), and `ssqe_raw.txt`
- Each run generates a fresh cursor path and chooses which secondary accents to play. Use `--seed` to recreate both.

## Installation

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

AutoMap uses FFmpeg from your PATH when available. Otherwise it uses the
copy bundled with `imageio-ffmpeg` on supported platforms, including 64-bit
Windows. FFmpeg reads the file contents, so an MP4 audio track saved with
an `.mp3` extension works without renaming it.

## Usage

```bash
python rhythia_automap.py "song.mp3" --difficulty 5 --preview
```

Start with **Auto 5** for a comfortable chart in difficulty slot 3/5.
Try **Auto 6** for more subdivisions and faster travel. The generator needs
only the song. It runs locally without a reference collection or model files.

Generated files are saved to `maps/<song_name>/` next to the script
(`map.rhm`, `map.sspm`, `ssqe_raw.txt`, `audio.ogg`, `report.json`).
Run the same command again for another version in a numbered folder.
To replay a favorite, find its seed in `report.json` and supply it with
the same audio, settings and generator version. You can use the exported
`audio.ogg` directly. Mono and stereo OGG Vorbis files are preserved without
another lossy encode. If you used a vocal stem, supply it again too.

```bash
python rhythia_automap.py song.mp3 -d 5 --seed 42 --preview
```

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
- `--seed` — reproduce note selection and movement with a nonnegative integer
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
| 9 | Expert | Very dense straight or triplet streams and larger accent-driven moves |
| 10 | Extreme | The highest timing density and movement range |

Levels 9–10 are intentionally extreme and may be unplayable for most people.

### Styles

Auto estimates a local pulse through tempo changes. Levels 1–3 keep a
sparser beat grid. Levels 4–10 use phrase timing with `--density` above 0.5.
The generator weighs the bass, midrange and treble differently across the
song on each run. Strong beats stay on the grid. Optional notes can change
without randomly nudging their timestamps. A simple, steady song can have
the same note times on different runs.

Level 5 allows up to three consecutive quick subdivisions between accented
notes, producing runs of 3, 5 or 7 notes. From level 7, Auto compares straight
and triplet subdivisions against nearby attacks and the energy of the
passage. This helps a fast run survive a weaker hit and thin out during breaks.

Auto plans routes over 4–16 notes at a time. It builds each movement from
scratch and discourages retracing long runs. If a rhythm returns with similar
accents, timbre, energy and pitch changes, Auto can rotate or reflect a phrase
it generated earlier in this song. Each run allows up to two or three such
returns. A song can have none. Short steps can coincide naturally on a 3×3
grid. The generator stores no library of chart patterns.

At level 5 the cursor can travel up to 16 cells/s and cross two columns
and one row in one move. At level 6 the limits are 20 cells/s and 2.4 cells.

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
- `attack_lead_ms` measures how far the start of an attack precedes its peak. Auto applies one correction of up to 15 ms across the song. A manual BPM disables this correction. `--offset-ms` remains a separate adjustment.
- `musical_sections` estimates intensity and section roles from dynamics, rhythm and spectral balance. The labels are approximate.
- `density_sections` counts notes in four-second windows, including rests.
- `quality` summarizes interval consistency, fast runs, movement, center use and returns. A metric is null if the chart has no qualifying events.

From a source checkout, run the unit tests without a collection. The release
ZIP includes the benchmark tool and omits the test suite.

```bash
python -m unittest discover -s tests
```

For an optional local comparison, pass a folder or ZIP containing SSPM v1,
SSPM v2 or RHM maps with embedded audio. Subfolders are included.

```bash
python benchmark.py "!maps" --split all --check --out maps/benchmark.json
python benchmark.py "collection.zip" -d 8 --split control --out maps/benchmark-8.json
```

The benchmark defaults to Auto 5 with seed 42 and vocal analysis enabled.
It reads maps by content and decodes each embedded track directly. It
reports maps with missing audio and skips them. The requested difficulty
selects the same slot used for exports. Levels 1–2 use slot 1, 3–4 use
slot 2, 5–6 use slot 3, 7–8 use slot 4 and 9–10 use slot 5. After sorting
by unique events per second and name, the middle track in each group of
five goes to the control set. Use `--split tune` (default) for development
and `--split control` to validate.

Timing F1 counts one-to-one matches of unique note times within 15, 25 and
40 ms without shifting either chart during scoring. `density_mae_4s` is the
time-weighted mean absolute difference in notes per second across four-second
windows, including rests. Motion measurements use consecutive integer
positions on the 3×3 grid, excluding simultaneous pairs. The optional
`--check` applies only to Auto 5 and enforces the following targets on
each selected split.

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
