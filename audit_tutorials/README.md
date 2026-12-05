# Audit Tutorials

## Table Of Content
- [Description](#description)
- [Prerequisites](#prerequisites)
- [Rebuilding The Videos](#rebuilding-the-videos)
- [Writing A Series](#writing-a-series)

## Description
If you would rather watch the task audit than read its reports, these videos explain it.
One narrated video per report of `documentation/task_audit`: the shared pipeline (up to 25 minutes), then every task
(up to 15 minutes each). Each video gives the bugs, the accuracy and convergence findings, the metric findings and the
speed and memory findings of its report, with the evidence behind each one (a static code proof or a short GB10
measurement), the fix, the measured gain, what already works, a suggested order for the fixes and the questions the
report tends to raise.

This folder is a project of the private builder
[tutorial-video-builder](https://github.com/kelevra1993/tutorial-video-builder), kept apart from `tutorials/`: its own
output folder (`~/Data/audit_tutorial_videos`) and cache (`~/.cache/vlms_audit_tutorials`). The builder README is the
reference of the storyboard keys, the scenes and the diagram elements.

To find your way in this folder:

| Folder or file | Content |
|---|---|
| `build_tutorials.sh` | Launcher of the build: the builder of the environment of this folder run on `tutorial_project.yaml` |
| `tutorial_project.yaml` | The project: name, repository root, figures module, output and cache folders, the reports folder as experiments folder |
| `pyproject.toml`, `uv.lock` | Environment of the build, the builder pinned to its release tag |
| `storyboards/` | `series.yaml` (one series per report) and one folder of chapters per series |
| `figures/audit_reader.py` | Reader of the reports: overview table, finding sections, grouped items, verified non-issues, the scorecard |
| `figures/<series>/figures.py` | The numbers of one video, each read from its finding section by a pattern that stops the build when it no longer matches |
| `tutorial_sources.yaml` | The report read by every series |

## Prerequisites
Before the first build, the machine needs:
- uv, for the environment of this folder (`uv sync --project audit_tutorials`) and the one of the repository (`uv sync` at its root), which runs the figure scripts.
- SSH access to GitHub for the private builder repository.
- Chrome or Chromium, to capture the diagrams.
- The voice and speech recognition models in `~/.cache/vlms_audit_tutorials/models`, downloaded on the first build, or copied from the cache of `tutorials/`:

```bash
# Reuse the models of the tutorials instead of downloading them again
cp -r ~/.cache/vlms_tutorials/models ~/.cache/vlms_audit_tutorials/
```

## Rebuilding The Videos
Whenever a report changes, rebuild the videos from the repository root; a number gone from a report stops the build at
its figure script.

```bash
# Every series, at the lowest priority, with 12 threads
audit_tutorials/build_tutorials.sh --threads 12

# Check the storyboards against the code and the reports only
audit_tutorials/build_tutorials.sh --check-references

# Previews of one series after an edit
audit_tutorials/build_tutorials.sh --series sequence_comparison --previews-only
```

The videos, their subtitles and `index.html` are written to `~/Data/audit_tutorial_videos`.

## Writing A Series
Should a new report be added, `sequence_comparison` is the series to copy: its figure script reads every quoted number
with `build_series_facts` of `audit_reader.py`, and its five chapters follow the order of every audit video (how the
audit was made, the bugs, accuracy and convergence, metrics speed and memory, what holds and what to fix first). The
category colours are the same in every video: red for the bugs, aqua for accuracy and convergence, yellow for metrics
and evaluation, violet for speed and memory.
