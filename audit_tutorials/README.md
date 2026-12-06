# Audit Tutorials

## Table Of Content
- [Description](#description)
- [Prerequisites](#prerequisites)
- [Rebuilding The Videos](#rebuilding-the-videos)
- [Writing A Series](#writing-a-series)

## Description
If you would rather watch the task audit than read its reports, these videos explain it.
One narrated video per report of `documentation/task_audit` (up to 16 minutes each), except the shared pipeline,
image classification, object detection, instance segmentation, keypoint detection, semantic segmentation, sequence
classification, sequence labelling, sequence comparison and frame selection, which follow the story format below (up to 30 minutes each for parts carrying the full navigation and
smaller-item format): the shared pipeline in
three parts (`general` for how the audit was made and the bugs, `general_part_2` for accuracy and metrics, and
`general_part_3` for speed, memory, what holds and what to fix first), and image classification in two parts
(`classification` for the bugs and what holds accuracy back, and `classification_part_2` for the metrics, the speed and
memory, what holds and what to fix first). Each video gives the bugs, the accuracy and convergence findings, the metric
findings and the speed and memory findings of its report, with the evidence behind each one (a static code proof or a
short GB10 measurement), the fix, the measured gain, what already works, a suggested order for the fixes and the
questions the report tends to raise.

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
with `build_series_facts` of `audit_reader.py`, and its five chapters follow the order of the audit videos (how the
audit was made, the bugs, accuracy and convergence, metrics speed and memory, what holds and what to fix first). The
category colours are the same in every video: red for the bugs, aqua for accuracy and convergence, yellow for metrics
and evaluation, violet for speed and memory, and blue for test cards. The shared pipeline splits into three
story-format parts of three chapters each (`general`, `general_part_2`, `general_part_3`).

So that the videos read as one set, every series also keeps:
- The title-card footnote `Audit · <Task> (<CODE>) · the <ordinal> chapter`, without a code for the shared pipeline, and naming the part (`· Bugs`, `· Accuracy and metrics`, `· Speed and memory`) for multi-part series.
- The first sentence of the first chapter, "This video walks through the audit of the <task> task, …: for every finding, what goes wrong, how it was proven, the fix, and what the fix gained when it was measured."
- The scene titles "How the evidence was gathered", "The scorecard", "Where the findings act", "What already works", "A suggested order for the fixes" and "Questions you may have".
- The closing sentences of the chapters: "The next chapter opens the bugs.", "The next chapter turns to accuracy and convergence.", "The next chapter covers the metrics, the speed and the memory.", "The last chapter gathers what already works, an order for the fixes, and your questions." and, last of the video, "And every measured gain comes from short runs on synthetic data, so confirm it on your own data before changing a default."
- "Stall" rather than "wait" for the GPU, since the voice makes "wait" sound like "weight".
- A finding of another report named by its video ("covered in the shared pipeline video").

### Story Format
So that a viewer new to a finding can follow it, the three shared pipeline videos (`general`, `general_part_2`,
`general_part_3`), the two image classification videos (`classification`, `classification_part_2`), `object_detection`,
`instance_segmentation`, `keypoint_detection`, `semantic_segmentation`, `sequence_classification`,
`sequence_labelling`, `sequence_comparison` and `frame_selection` tell every priority finding as a story; `self_supervised` is to follow. Each story:
- Opens on the situation in which you would meet the finding in your own run ("Suppose you train a multi-label classifier…").
- Shows what is meant to happen with a simple picture (made-up values in an `example: true` scene), then what the code does instead, with the line that causes it lit in a `listing`.
- Says what you would see in your results and how the audit proved it. A measured result first gets a test card, the scene "The test behind it": one row per sentence for the model, the data, the training length (steps and batch size), the score (which metric, on which images) and what was compared; a size computed without a run gets "The calculation behind it" instead, and a result computed rather than run says so.
- Ends on the fix and what to do if one of your runs is affected.
- Explains every term the first time it is said (logits, F1, softmax, cache, sync), and lights the part of a busy screen being talked about (`highlight` on every element, never a `text_panel`).
- Explains the smaller items in full too (situation, plain problem, why it matters and action) rather than one-line lists, opens each chapter with an agenda, announces and closes every finding, and marks every screen with the finding position and story step (as in `general`, `general_part_2`, `general_part_3`, `classification_part_2`, `object_detection`, `instance_segmentation`, `keypoint_detection`, `semantic_segmentation`, `sequence_classification`,
`sequence_labelling`, `sequence_comparison` and `frame_selection`).
- Defines the scores it uses once, before the findings ("The scores used in this video").
