# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.5] - 2026-11-30

### Changed

- Lock riffy 0.4.0 (#51).

## [0.2.4] - 2026-11-30

### Fixed

- The README's install instructions cover installing from PyPI (`uv tool install magpy-gui`
  or `pip install magpy-gui`) instead of saying MagPy isn't published yet, and the docs no
  longer point at a `legacy/` folder or a `bioamla_notes.md` file that aren't in the
  repository (#46).

## [0.2.3] - 2026-11-30

### Removed

- The Home screen's Acknowledgments panel, which only said "Coming soon"; About MagPy and
  Related Projects now share the row (#47).
- The unused `PlaceholderScreen` and `coming_soon_card` from `magpy.screens`. Every nav
  button has opened a real screen since the Hugging Face screen landed (#47).

## [0.2.2] - 2026-11-30

### Security

- Refresh `uv.lock` to versions that fix the open security advisories in transitive
  dependencies: Pillow 13.0.0, GitPython 3.2.1, mlflow 3.18.0, sqlparse 0.6.1, filelock
  4.3.2, cryptography 50.0.2, urllib3 2.8.0, anyio 4.14.2, certifi 2026.11.20, fsspec
  2026.6.0, datasets 5.0.1, accelerate 1.16.0, graphql-core 3.2.14, Mako 1.4.3, msgpack
  1.2.4, multidict 6.9.1 and Werkzeug 3.1.9 (#45). setuptools stays at 81.0.0 because
  torch 2.12 requires `setuptools<82`.

## [0.2.1] - 2026-11-28

### Fixed

- Predict on the Training screen lists up to five most likely classes under "Top-k"; the list
  was always empty because bioamla's `predict_file()` doesn't rank classes (#38).

## [0.2.0] - 2026-11-28

### Changed

- **Every Batch operation shows progress and can be cancelled between files.** Detect and
  cluster used to run with a busy bar and no Cancel button. Audio info, segment and acoustic
  indices now run through bioamla's own batch functions instead of MagPy's per-file loop, and
  gain a "Parallel workers" field (#13). A Cancel that comes after the last file (cluster's
  clustering step, say) can't stop the run; the report then says it finished first.
- **Behavior change:** the CSVs from Batch audio info and acoustic indices are bioamla's.
  `audio_info.csv` names each file by its full path and drops `bit_depth` and `subtype`;
  `indices.csv` names its first column `filepath` (full path) instead of `file_name`, and adds
  `success` and `error` columns with a row for each file that failed. Batch segment mirrors
  the input's subfolders, so same-named files in different subfolders no longer overwrite
  each other's clips, and errors name files by their full path.
- **Requires bioamla 0.5.0 or newer, installed with all its extras** (`bioamla[all]`).
  Since 0.3.0 a plain `bioamla` install leaves out librosa, torch, matplotlib and the rest,
  which MagPy needs for every screen. The augmentation settings on the Batch screen use
  bioamla's renamed `WaveformAugmentationConfig` (#15).
- **Behavior change:** batch segmenting follows bioamla 0.5: clips are named
  `<file>_seg0000.wav`, every clip is exactly the chosen duration with a shorter last clip
  left out, and a file shorter than one clip is reported as failed. Batch conversion and
  resampling keep a stereo file stereo instead of downmixing it.
- **Behavior change:** each entry in the `predictions.json` that Batch → Models predict writes
  has `top` (a list of `{label, confidence}`, best first) and `margin` (top-1 minus top-2)
  instead of `top_k_labels` and `top_k_scores`, and a file below Min confidence is left out
  of the file (still counted as processed). Batch embed mirrors the input's subfolders under
  the output folder.
- **Requires Python 3.11 or newer**, as bioamla 0.5 does. Python 3.10 is no longer tested.

### Fixed

- Cancelling a Batch run no longer leaves the previous run's report on screen: each run
  clears it when it starts.

## [0.1.6] - 2026-10-10

### Added

- **Draw to annotate.** Dragging on the spectrogram draws a time-frequency box that becomes an
  annotation; dragging on the waveform makes a time-only one. Clicking selects, clicking empty
  space moves the playhead, double-clicking plays the box. The selected box has handles on
  every corner and edge; time-only annotations can be dragged too.
- **Viewport-rendered spectrogram.** The spectrogram is computed for the visible window at a
  resolution matched to the screen, so recordings of any length open quickly and zooming in
  sharpens the time detail. Levels use a fixed dBFS reference with the display floor set from
  the recording's noise floor, so calls stand out without adjustment.
- **Spectrogram controls**: brightness, contrast, colormap (including grayscale), FFT size,
  overlap, and window function, remembered between sessions. The cursor readout shows time,
  frequency, and level.
- **Navigation**: scroll zooms time at the cursor, Ctrl/Cmd+scroll zooms frequency, sideways
  scroll or right-drag pans; the waveform shares the spectrogram's time axis; time axes switch
  to `m:ss` / `h:mm:ss` on long recordings; zoom-to-selection.
- **Measurements in the selection table.** Choose from every measurement bioamla computes
  (duration, peak/center frequency, bandwidths, frequency percentiles, levels, power, entropy,
  peak-frequency contour); values update as boxes are edited. Export the table with its
  measurements as CSV.
- **Labels**: an active label applied to new boxes, number keys 1-9 to relabel, a colour per
  label on every view, and editable begin/end/low/high cells for exact placement.
- **Undo / redo** for every annotation edit, including imports and model labelling.
- **Playback**: play the selection, loop it, and play at 0.1x-2x speed (pitch follows speed).
  Space plays/pauses, Shift+Space plays the selection; "Follow" keeps the playhead in view.
- **Identify**: label the selected, the unlabelled, or all annotations with an AST classifier
  (Hugging Face id or local folder). The model is loaded once per run; labels and confidence
  are written as a single undo step. A confidence column shows detector and model certainty.
- **Detections on the spectrogram**: detector candidates draw as dashed boxes for review, and
  promoted candidates take the active label.
- A README with a screenshot, feature tour, and gesture/key reference.

### Changed

- Requires **bioamla >= 0.2.3**.
- The annotation screen's layout: the spectrogram is the main surface, the waveform a slim
  strip above it, the selection table runs along the bottom, and Detect is tabbed with
  Properties on the right. The Workspace panel moved to the left, beside the navigation bar.
- Toolbar commands are grouped into **Add** and **Table** menus so the toolbar fits on a
  laptop screen; the Home screen's tool cards reflow to the window width.

### Fixed

- Linking a file that is already in the workspace no longer adds a duplicate entry.
- The test suite no longer reads or overwrites the developer's real MagPy settings: all
  settings go through `magpy.settings.app_settings()`, which tests redirect to a temporary
  directory.
- Removed the `make cli` target, which ran a console script that does not exist.

