# Audit Video Rewrite Instructions

## Table Of Content
- [Purpose](#purpose)
- [The Feedback These Rules Come From](#the-feedback-these-rules-come-from)
- [Before Starting](#before-starting)
- [The Task: The Shared Pipeline Video](#the-task-the-shared-pipeline-video)
- [The Story Of One Finding](#the-story-of-one-finding)
- [Navigation](#navigation)
- [Same Depth Until The End](#same-depth-until-the-end)
- [The Test Card](#the-test-card)
- [Screens](#screens)
- [Narration](#narration)
- [Numbers And Facts](#numbers-and-facts)
- [Length](#length)
- [Adding Series And Renumbering Folders](#adding-series-and-renumbering-folders)
- [Commands](#commands)
- [Checks Before Handing Back](#checks-before-handing-back)
- [Handing Back](#handing-back)
- [What Claude Will Check](#what-claude-will-check)

## Purpose
If you are an agent asked to rewrite one of the narrated audit videos of `audit_tutorials/`, this file tells you what
the user expects and how to produce it. The first target is the shared pipeline video (`general`). The two image
classification videos (`audit_tutorials/storyboards/01_classification/` and `02_classification_part_2/`) were already
rewritten under these rules, and the user approved their format. Use them as the reference implementation: when this
file and those storyboards seem to disagree, follow the storyboards and say so in your report. Two exceptions, found
while the user watched them: they never tell the viewer where they are, and their later findings are rushed. For those
two points, follow [Navigation](#navigation) and [Same Depth Until The End](#same-depth-until-the-end), not the
classification storyboards.

Claude reviews your work afterwards. Do not commit, merge or push, and do not upload anything to Google Drive. Claude
does the upload once the review passes.

## The Feedback These Rules Come From
So that you understand why each rule exists, here is what the user said about the first audit videos, verbatim:

- "Unfortunately it is very hard to understand, everything is listed without context and not scenario based which makes it extremely hard to undersand"
- Asked what made the videos unclear, the user picked: terms left unexplained, no reason given to care, too many findings too fast, and "Having a busy screen is not bad as long as we know what tonlook at, so highlighted".
- "Sometimes we didn't even clearly state which metric was being used or the data that was used or the iterations, it was very hard to follow initially"
- For classification: "two videos of 20 minutes with a buffer of 2 minutes for each video", then "Even if the duration is 5 minutes above no need to rebuild".
- The user approved this level of detail: about 2.5 minutes per priority finding, priority findings in depth, the picture first and the code line after it. The smaller items were first given one sentence each; the user later rejected that (see below).
- After watching the classification videos: "I never knew when we were moving on to another bug or another, let's say, a new problem. It just keeps on talking, but it never says, okay, we're moving on to a new one."
- "It wasn't even tracked, or in the video if we were at bug number 1 or bug number 2 [...] I never knew if when I was in a new place, if it was related to the other slide that was presented before."
- On the header: "When we look above, we only see audit, image classification, bugs, and accuracy 2 of 3, but that we don't even understand what that means."
- On the decorrelation finding: "We just saw figures of full batch, something green that was small, last batch, something big that was red with numbers, but they never took the time to explain exactly everything, how it was and what it meant."
- "Even when you look at the formula, we just only see D, but D is not explained. We don't know what it is. And then we see N, and you don't even know what it is as well."
- "I think that initially you do things correctly in the video, but then it just becomes rushed, and I would like the same level of consistency for the whole videos."
- On the closing list of smaller bugs: "I did not like that you were just listed at the end. You started throwing lines of bugs and you didn't take the time to explain them properly. They should have all been explained properly so that it would have been clear for me to understand what are the actions to take and what's the context."
- On the decorrelation, where the 256 units and the batch of 256 images had the same value: "that would assume in some sense that we hope that the batch that we're going to be choosing has to be near the same [...] number as the dimensions."

## Before Starting
Before you edit anything, read these files in this order:

1. `~/.claude/skills/tutorial-videos/SKILL.md` (also at `~/.gemini/config/skills/tutorial-videos/SKILL.md`): the general rules of the narrated videos.
2. `audit_tutorials/README.md`: the conventions of the audit series, including the section "Story Format".
3. The builder README in `~/Projects/tutorial-video-builder/README.md`: the storyboard keys, the scene kinds, the diagram elements and the number lint.
4. `documentation/task_audit/general.md`: the report the video tells.
5. The reference storyboards, all six of them: `audit_tutorials/storyboards/01_classification/*.yaml` and `02_classification_part_2/*.yaml`, with their figure script `audit_tutorials/figures/classification/figures.py`.
6. The current general storyboards in `audit_tutorials/storyboards/00_general/` and `audit_tutorials/figures/general/figures.py`: their facts and verified excerpts can be reused.
7. The project memories in `~/.gemini/claude/projects/-home-robert-kelevra-Projects-visual-language-model-spark/memory/`, in particular `audit-tutorials.md`, `audit-video-story-format.md` and `tutorial-narration-examples.md`.
8. `documentation/task_audit/audit_video_viewer_questions.md`: the questions the user asked while watching the videos. The new video answers them on screen.

Then work in a git worktree of your own, created from `main` once the classification rewrite is merged:

```bash
# A worktree of your own, so that the main checkout of the user stays untouched
git worktree add .claude/worktrees/audit-general-story -b audit-general-story main

# The build environment of the audit videos, inside the worktree
cd .claude/worktrees/audit-general-story && uv sync --project audit_tutorials
```

## The Task: The Shared Pipeline Video
The current general video is one series of seven chapters (24:46) that lists 28 priority findings in the dense style
the user rejected. Rewrite it as three videos of about 20 minutes each, every priority finding told as a story:

| Series | Title | Content |
|---|---|---|
| `general` | `Audit · The Shared Pipeline · Bugs` | How the audit was made, the scores used, the scorecard; B1 to B9; the smaller bugs |
| `general_part_2` | `Audit · The Shared Pipeline · Accuracy and metrics` | L1 to L6, M1 and M2; the smaller learning and metric items |
| `general_part_3` | `Audit · The Shared Pipeline · Speed and memory` | P1 to P9; the smaller speed items; what already works, what the measurements changed, an order for the fixes, questions, how to check your own runs |

If a part comes out clearly too long or too short once written, move a finding between parts and say so in your report.
Each part opens with a short title card recalling the other parts, as `02_classification_part_2/01_metrics_and_evaluation.yaml` does.

## The Story Of One Finding
Each priority finding takes about 2.5 minutes, over three to five screens, in this order:

1. **The situation**: when the viewer would meet the finding in their own run, opened with a scenario ("Suppose you train…", "Say you profile…", "Faced with…").
2. **What is meant to happen**: a simple picture of the idea, with made-up values in a scene marked `example: true`.
3. **What the code does instead**: then the line that causes it, in a `listing` element with that line highlighted.
4. **What you would see, and how the audit proved it**: a measured finding first gets its test card ([The Test Card](#the-test-card)), then the results. A finding proven by reading the code says so plainly ("proven by reading the code, no run needed").
5. **The fix, and what to do**: the fix, and what to do if one of your runs is affected, including until the fix lands.

Further rules for the stories:
- Explain every term the first time it is said, by what it does: a sync, a BatchNorm running statistic, an EMA, a letterbox, area interpolation, a confidence interval.
- The skill `tutorial-videos` (section 15.7, Clarity For The Viewer) holds the same clarity rules for every narrated video.
- Say why the viewer should care before the mechanism.
- Explain the smaller items too, never as a list of one-liners: each gets one or two screens with its situation, the problem in plain words, why it matters, and what to do (or that nothing needs doing yet). If a part runs too long, move items to another part instead of shortening them.
- When a measurement changed the report (B5 revised, P3 partly refuted, the L6 fix revised), say plainly what was expected, what the run showed, and what that changes for the viewer.
- Before trusting a claim of the report, check it against the code: several reports disagree with the code, and the videos follow the code. Name any disagreement in your report.
- Reuse the scene titles of the reference: "The test behind it", "The calculation behind it", "The fix, and what to do", "What already works", "A suggested order for the fixes", "Questions you may have".

## Navigation
So that the viewer always knows which finding they are in, and whether a new screen continues it or starts another:
- **Explain the header once.** In the first chapter of every video, say what the title line and the footnote show: the
  task, the part, and "chapter 2 of 3". List the chapters of the video and what each covers.
- **Open every chapter with its agenda.** One screen listing the findings of the chapter in order, each with its
  position ("Bug 1 of 4", "Bug 2 of 4") and a plain name ("the class weights of multi-label runs").
- **Announce every new finding.** Before its first screen, come back to the agenda with the new finding highlighted, and
  say it: "We move on to the second bug of this chapter: …". Never start a new finding without that sentence.
- **Mark every screen of a finding.** Each screen carries a small marker with the finding position, its plain name, and
  the step of its story, such as "Bug 2 of 4 · the class weights of multi-label runs · step 3 of 5: what the code does
  instead". The narration of a screen that continues the finding says so: "Still on the same bug: …".
- **Name the bigger problem.** When several findings belong to one larger problem (the float32 probabilities behind a
  wrong top-k and unreachable thresholds), say so when the second one starts, and keep the name of the problem in the
  marker.
- **Close every finding.** One sentence ends it ("That closes the second bug.") before the next is announced.
- **Count within the video.** The position counts the findings of this video ("Bug 2 of 4"). It is not the audit
  identifier (B1, P4), which gets renumbered (see [Narration](#narration)). Every count still comes from a source:
  compute it in the figure script, since the builder refuses typed numbers.

## Same Depth Until The End
The first findings of the classification videos were told in full, and the later ones were rushed. The decorrelation
finding, one screen with a formula and two bars left unexplained, is the example not to follow:
- Every priority finding gets the full five steps and about 2.5 minutes, the last one of a chapter as much as the first.
  If the time budget runs short, move a finding to another part instead of shortening it.
- **Define every symbol of a formula** on the screen and in the narration before the formula is used, by what it counts:
  "D, the number of hidden units of the layer; N, the number of images in the batch". Then give the formula a value with
  real numbers, one step at a time.
- **Explain every figure before its conclusion.** Say what each bar, colour, axis and number stands for ("the green bar:
  the penalty a full batch of 256 images gets by chance alone"), then what the comparison shows.
- **Avoid coincidental values.** Two unrelated quantities with the same value (256 hidden units and a batch of 256 images)
  suggest a link that does not exist. Pick an example where they differ, or say plainly that they are unrelated.
- **Explain abstract ideas with a small case first.** Before saying "noise" or "chance", show it: two unrelated units
  that happen to rise on the same 3 images look correlated, and the effect fades with more images.
- **Show the mechanism, not only its result.** When a value grows (a loss spike), show why it grows with a small made-up
  example first, as the multi-label class weights finding does with its batch of 64 images.

## The Test Card
Whenever a result comes from a run, the user must know what was run before seeing any number. So every measured
result is preceded by a scene titled "The test behind it": five rows, one per narration sentence, each row appearing
and lit while its sentence is spoken.

| Row | What it says |
|---|---|
| model | What was trained or timed (the real `ImageClassifier`, a head alone, a 4-block ResNet…), and on which machine |
| data | The images: synthetic or real, pixel size, number of classes and images, any imbalance |
| training | Steps and batch size, the schedule and the seed when the report gives them; for a timing, the precision (FP32, BF16) |
| score | Which metric, on which images (training, validation, test), at which steps; for a timing, the unit (milliseconds per step, gigabytes) |
| compared | What changed between the runs, and that nothing else did |

Copy the layout of `01_classification/02_the_bugs.yaml`, scene "The test behind it": a filled label box
`[40, top, 330, top + 128]` and a value box `[360, top, 1720, top + 128]`, with `top = 15 + row * 143`, the label box
filled with `blue`, and both boxes carrying `appear: <row>` and `highlight: [<row>]`. The results scene that follows
keeps a small "the test card:" reminder box and names the metric in its axis caption.

A number computed without any run (a memory size from tensor shapes, an accuracy from label density) gets
"The calculation behind it" instead, as in `02_classification_part_2/02_speed_and_memory.yaml`, and its narration says
that no run produced it. When the report does not give a setting (a batch size, the split a score was read on), do not
invent it: leave it out, or say the report does not state it.

## Screens
On a busy screen, the viewer must know where to look:
- Give every element a `highlight` on the sentences that talk about it, and an `appear` on the sentence that introduces it.
- Use one box per sentence for lists. Never use `text_panel`: it cannot highlight.
- Define the scores the part uses once, before its findings, in a scene like "The scores used in this video" (`01_classification/01_how_the_audit_was_made.yaml`).
- Keep the category colours: red for the bugs, aqua for accuracy and convergence, yellow for metrics and evaluation, violet for speed and memory, blue for the test cards.
- Keep diagrams plain: boxes, arrows, grids, bars, grouped bars and listings. The user liked the made-up grids (a batch of 64 with 2 yes answers, sorted scores cut by a threshold, a CPU and GPU timeline).
- Look at every contact sheet of the previews. Column labels and captions must not overlap, and no text may leave its box.

## Narration
- One idea per sentence, at most three caption lines.
- Two to four scenario openers per chapter, never the same twice in a row.
- Examples use synthetic shapes, sometimes cats, dogs or parcels; never company or client data.
- Voice `af_heart`, `en-us`, `pace: 1.0` in every storyboard.
- Avoid "wait": the voice makes it sound like "weight". Say "stall" or "sits idle". Avoid "weighting" (heard "waiting"): say "class weights", "positive weight".
- Write "pre-trained" and "data set". Units go in full words in narration ("milliseconds", "gigabytes", "points").
- Name functions and files, never audit item numbers (B1, P4), since those get renumbered. The position of a finding in the video ("the second bug of this chapter") is not an audit number: say it, as [Navigation](#navigation) asks.
- Each recap restates every item of its card in order, one sentence each (the first opening with "To recap:"), with `sentences: [i]` on every item, at most 7 items, then one sentence announcing the next chapter.
- Keep the cross-series conventions of `audit_tutorials/README.md`: footnotes `Audit · The Shared Pipeline · <part> · the <ordinal> chapter`, the first sentence of the first chapter, and the closing sentence of the last part: "And every measured gain comes from short runs on synthetic data, so confirm it on your own data before changing a default."

## Numbers And Facts
The builder refuses any digit or number word typed in a narration or a screen text, so every number comes from a source:
- **The report**: add a pattern to `FACT_PATTERNS` of `audit_tutorials/figures/general/figures.py`, then quote it as `{{general.name}}`, with a format if needed: `:percent`, `:percent_label`, `:points`, `:,`, `:words`.
- **A document the report cites** (a benchmark plan, `documentation/suggestions.md`): add a reader like `DOCUMENT_PATTERNS` and `read_document_facts` of `audit_tutorials/figures/classification/figures.py`, failing loudly when a pattern no longer matches.
- **A configuration value or a code constant**: use `{{config:<file>#<Key.path>}}` and `{{constant:<file.py>#<NAME>}}`.
- **Made-up values** go in a scene marked `example: true`. A number word that is part of a name ("top-1", "zero" in "an F1 of zero") goes in `literal_numbers` with a comment saying why.
- Narration placeholders print at most two decimals.
- After a change to `figures.py`, run `--figures-only` before `--check-references`; a missing fact otherwise looks like a typo.

## Length
To hit 20 minutes per video (18 to 22, and the user accepts up to 5 minutes over without a rebuild), budget about
3,000 to 3,300 narration words per part. The classification parts ran at about 150 words per minute overall: 3,437
words gave 22:55 and 3,090 gave 20:10. Count the words of a part before building:

```bash
# Narration words of every chapter of one series folder
audit_tutorials/.venv/bin/python -c "import yaml, glob; [print(f, sum(len(s.split()) for scene in yaml.safe_load(open(f))['scenes'] for s in scene.get('narration', []))) for f in sorted(glob.glob('audit_tutorials/storyboards/00_general/*.yaml'))]"
```

## Adding Series And Renumbering Folders
Since the series folder number is its position in `audit_tutorials/storyboards/series.yaml`, adding `general_part_2`
and `general_part_3` right after `general` shifts every later series by two (`01_classification` becomes
`03_classification`, …, `11_self_supervised` becomes `13_self_supervised`):

1. Add both series to `series.yaml` (name, title, description) and to `audit_tutorials/tutorial_sources.yaml` (`general_part_2: documentation/task_audit/general.md`, and the same for `general_part_3`). Give their storyboards `figures: [general]`, so that all three read the facts of the general figure script.
2. Move every later storyboard folder with `git mv`, from the last one to the first, and update the folder name quoted on line 2 of the docstring of every `audit_tutorials/figures/<series>/figures.py`.
3. Move the matching folders of `~/.cache/vlms_audit_tutorials/chapter_videos/`, `~/.cache/vlms_audit_tutorials/previews/` and `~/Data/audit_tutorial_videos/` the same way, from the last to the first.
4. Rewrite `series_folder` (and the folder inside `storyboard`) in every chapter record `~/.cache/vlms_audit_tutorials/chapter_videos/*/*.json` to the folder that now holds it. Otherwise the builder joins every chapter again.
5. Check with `--check-drift` that every series other than the general ones reports "unchanged, chapter video kept".

Leave the Drive folder alone: Claude renames it there.

## Commands
Run every command from the root of your worktree. The figure scripts need the Python of the main checkout:

```bash
# Shared settings of every build command below
export NUMPY_MADVISE_HUGEPAGE=0 THP_MEM_ALLOC_ENABLE=0 PYTHONUNBUFFERED=1
BUILD="nice -n 19 audit_tutorials/.venv/bin/python -m tutorial_builder.build_tutorials --project audit_tutorials --cache-folder $HOME/.cache/vlms_audit_tutorials --output-folder $HOME/Data/audit_tutorial_videos --repository-python $HOME/Projects/visual-language-model-spark/.venv/bin/python"

# Facts of the general figure script, after every change to it
$BUILD --series general --figures-only

# Every quoted file, function, key, fact and number, for the three parts
$BUILD --series general general_part_2 general_part_3 --check-references --skip-figures

# Previews and layout check, then look at every contact sheet
$BUILD --series general general_part_2 general_part_3 --previews-only --skip-figures --threads 12

# The videos, one process per part in parallel (one process renders its chapters one after the other)
$BUILD --series general --skip-figures --threads 4

# The index page and the report of every series, once the parts are built (nothing is rendered again)
$BUILD --skip-figures --threads 12
```

Resources:
- Use 12 to 14 threads in total across parallel processes.
- Keep at least 25 GB of memory free (`free -g`), since the user trains on the same machine.
- Use `.venv/bin/python` rather than `uv run` for a logged or detached run: `uv run` exits with code 120 when its output is redirected to a file on this machine.
- Never touch the ImageNet folders, `~/Data/tutorial_runs`, or the `.pt` reference files.

## Checks Before Handing Back
Before you report the work as finished, every point below must hold, and your report shows the output that proves it:

1. `--check-references` prints "References of the storyboards found in the repository" for the three parts.
2. The layout check of `--previews-only` lists no problem, and you looked at every contact sheet.
3. Every priority finding of the report appears in one part, in the five-step order. Every measured result has its test card, and every computed number says so.
4. Every chapter opens with its agenda, every finding is announced and closed, and every screen of a finding carries its marker ([Navigation](#navigation)). The first chapter explains the header.
5. No priority finding is shorter than the others: the last finding of each chapter has its five steps too, every formula symbol is defined, and every figure is explained before its conclusion ([Same Depth Until The End](#same-depth-until-the-end)). No smaller item is a one-line entry of a list: each has its situation, problem, reason to care and action.
6. Each part lasts 18 to 22 minutes (up to 5 more is accepted), with the narration check under 5 % word error rate for every chapter.
7. `--check-drift` keeps every chapter of the other series.
8. `audit_tutorials/README.md` describes the three general videos. Its conventions still match the storyboards, and its Story Format section names the general parts once they follow it.
9. `git diff` holds no leftover: no debug print, no temporary script inside the repository, no stray TODO.

## Handing Back
Once the checks pass, leave everything uncommitted in your worktree and end with a short report:
- the worktree path and branch;
- the duration and narration word error rate of each part;
- every place where you departed from this file or from the report, and why;
- every claim of the report you found false in the code;
- what you could not verify.

## What Claude Will Check
So that nothing comes as a surprise, the review covers:
- The diff of every storyboard, read against `general.md` and the code it quotes. A claim with no source in the report, the code or a cited document is sent back.
- Every test card checked against the report section of its finding: model, data, steps, batch, score, split and comparison.
- The contact sheets of every chapter, for highlights, overlaps and readability.
- The rendered videos at a few points, and the durations.
- The agenda, announcement, marker and closing of every finding, and the depth of the last finding of every chapter.
- The renumbered cache and output folders, with `--check-drift`.

Claude then commits, merges into `main` and pushes when the user asks, renames the Drive folders and uploads the three videos.
