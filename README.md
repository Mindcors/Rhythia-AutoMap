# Rhythia AutoMap

Generate playable beatmaps for Rhythia from any local audio file — fully offline, no manual charting.

Supports MP3, OGG, WAV, FLAC (FFmpeg enables M4A/AAC and other formats).

## Features

- Automatic BPM detection and beat tracking (or set `--bpm` manually)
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
python rhythia_automap.py "song.mp3" --difficulty 5
```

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
- `--density`, `--max-nps` — control note frequency
- `--seed` — replay a path using the number saved in `report.json` with the same audio and settings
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

Scale from 1 to 10. Each level has its own profile: note cap (NPS), cursor speed,
jump range, and rhythmic grid. Fractional values (e.g. `6.5`) blend two levels.

| Level | Name | Feel |
|-------|----------|--------------------------------------------------------------|
| 1 | Beginner | Very sparse notes on the main beats, tiny steps |
| 2 | Easy | Beats only, short sweeps, comfortable pace |
| 3 | Easy Plus | First off-beats, two-note subdivisions, small steps |
| 4 | Normal | Steady beat map with occasional 8th notes and wider movement |
| 5 | Normal Plus | Regular 8ths and accented 16ths, up to 10 notes per second |
| 6 | Hard | More 16th notes, faster cursor, occasional jumps |
| 7 | Hard Plus | Faster streams, sharper turns, and wider moves on strong accents |
| 8 | Very Hard | Dense streams, occasional bursts, and faster cursor movement |
| 9 | Expert | 32nd-note grid, very dense streams, and larger accent-driven moves |
| 10 | Extreme | Maximum timing density and movement range; extreme and often unplayable |

Levels 9–10 are intentionally extreme and may be unplayable for most people.

### Styles

The generator builds each path from the audio, difficulty, style and seed.
It steers on each note using the local accents, loudness and beat position,
and discourages repeating recent moves. There are no stored note sequences.
Changing the seed varies the path while keeping the same musical timing.

- `auto` — smooth procedural motion, with wider turns as difficulty and energy rise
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

## Disclaimer

Difficulty is a generator scale, not official stars. Always playtest maps before sharing.
