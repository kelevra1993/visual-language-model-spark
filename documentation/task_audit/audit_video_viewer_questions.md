# Questions Raised While Watching The Audit Videos

## Table of Contents
- [Purpose](#purpose)
- [How To Add A Question](#how-to-add-a-question)
- [Shared Pipeline](#shared-pipeline)
- [Image Classification](#image-classification)
- [Lessons For The Next Rewrites](#lessons-for-the-next-rewrites)

## Purpose
Whenever a scene of an audit video leaves the viewer unsure of what is shown or of what the problem is, the question goes here. Before rewriting an audit video, read this file together with `audit_video_rewrite_instructions.md`, so that the new video answers these questions on screen.

## How To Add A Question
Should a new question come up, add one entry under the series it belongs to, with:
- **Scene**: the series, the chapter file and the scene title.
- **Question**: what the viewer asked, in their own words.
- **Answer**: the short answer.
- **What the video should do**: the change that would have avoided the question.

## Shared Pipeline

### Rotation fill (finding B1 of general.md)
- **Scene**: `00_general/02_the_bugs_data_and_augmentation.yaml`, the rotation fill scenes.
- **Question**: the rotation makes the borders slightly black, and the fix removes that?
  - **Answer**: no. The black corners left by a rotation are normal and stay. The bug is only the one-pixel edge where the rotated image meets the black. An edge pixel half inside the image should get half its brightness (255 becomes 127.5). The code applies that half twice (255 becomes 63.75), so the edge is darker than it should be. With the black fill used today, the effect is a thin, slightly darker outline. With a grey fill, it would draw a dark line between the image and a fill of the same grey. The fix applies the share once, and skips the computation when the fill is black.
  - **What the video should do**: show a zoom on a rotated edge: the expected pixel values, then the produced ones. Say that the black corners are intended and are not the bug.

### COCO keypoint offset and edge drop (finding B9 of general.md)
- **Scene**: `00_general/02_the_bugs_data_and_augmentation.yaml`, "Where a keypoint pixel sits" and the scenes after it.
- **Question**: does it only hit keypoints at x = 0 or y = 0, and only when a flip moves them?
  - **Answer**: no, these are two separate problems. The half-pixel shift hits every COCO keypoint, with or without augmentation: COCO writes the first pixel as 0, the repository puts its centre at 0.5, so every keypoint sits half a pixel up and left (about 0.4 pixel at 512). The edge drop is the only part tied to flips: a left-right flip sends x = 0 to x = width, which the inside-the-image check (x < width) refuses, so the keypoint becomes unlabelled. The same happens at y = 0 with a vertical flip or a 90-degree rotation.
  - **What the video should do**: split the finding into its two problems, and say for each which keypoints it hits and whether it needs an augmentation.
- **Question**: is it linked only to COCO 2017, and is it harmful now?
  - **Answer**: yes, only datasets storing integer pixel numbers; the synthetic data already adds 0.5. Barely harmful: the training targets and the predictions mapped back to COCO pixel numbers carry the same shift, so it mostly cancels in the COCO score. The keypoint COCO configuration keeps the flips and 90-degree rotations off (left and right keypoint names are not swapped), so the edge drop never happens there.
  - **What the video should do**: say whether the shipped configuration triggers each problem, and whether the shift cancels at evaluation.

### BatchNorm statistics and gradients of a non-finite batch (finding B3 of general.md)
- **Scene**: `00_general/03_the_bugs_training_and_export.yaml`, bug 1 of the chapter (BatchNorm statistics and NaN gradients).
- **Question**: does the fix make the training longer, or is the loss already checked and only the bad iteration handled?
  - **Answer**: the loss is already checked at every step, and a NaN or infinite loss skips its batch (no backward pass, no step). The fix keeps that and adds two things to every step: a copy of the BatchNorm running statistics before the forward pass (60 kB for the Medium classifier, 100 kB for the Medium detector), put back when the loss is not finite, and one norm over all the gradients before the optimizer step, with one more wait for the GPU. Only a bad iteration is handled differently, but both additions run at every step.
  - **What the video should do**: say what is checked today and what the fix adds at every step, with its cost measured (memory and time per step), not called negligible without a measure.

## Image Classification

### Multi-label balanced weights (finding B1)
- **Scene**: `03_classification/02_the_bugs.yaml`, "The fix, and what to do", box "configuration_synthetic_counted_shapes: multi-label with balanced weights, exactly this combination".
- **Question**: what does "ships exactly this combination" mean?
  - **Answer**: the bug needs two settings together, `output_mode: "multi_label"` and `class_weighting: "balanced"`. The tracked configuration `configuration_synthetic_counted_shapes.yaml` sets both, so every run started from it has the bug.
  - **What the video should do**: name the two settings. Show the two lines of the configuration file, highlighted.
- **Question**: was that configuration really harmed?
  - **Answer**: barely. Every class is in about 19 % of its 512,000 training images, so the former weights were 0.994 to 1.005, almost no weighting. The collapse to 0 % F1 needs rare classes, as in the audit's 10-class run.
  - **What the video should do**: say whether the shipped data triggers the problem, with its numbers. A configuration that holds the settings is not always a broken run.
- **Scene**: same scene, box "your multi-label runs with balanced weights: do they ever answer yes? If almost never, retrain once fixed".
- **Question**: what does this box ask me to do?
  - **Answer**: the bug shows as a model that answers "no" for every class: in the audit's run every probability stayed under the 0.5 threshold (0.29 at most). Look at your past multi-label runs with balanced weights. If they almost never predict "yes" (recall and F1 near 0), retrain them after the fix. "Once" means "after", not "one time".
  - **What the video should do**: write "after the fix", not "once fixed". Show where to look: the recall and F1 columns of `class_metrics.csv`.
- **Question**: is this only for multi-label classification?
  - **Answer**: yes. Single-label runs use the softmax cross entropy, where balanced weights already work.
  - **What the video should do**: say it at the start of the finding, not only in the last box.
- **Question**: is the positive weight already a configuration option, or does it need code?
  - **Answer**: at the time it needed code: `class_weighting` only took "none" or "balanced", and the loss passed `weight=`. Since `b804beab`, "balanced" in multi-label weighs the positive targets (no new key).
  - **What the video should do**: say whether the fix is a setting to change or a code change, and which key it uses.

### Probabilities that run out of digits (finding B2)
- **Scene**: `03_classification/02_the_bugs.yaml`, "Probabilities that run out of digits" and "A wrong top-k, thresholds out of reach".
- **Question**: are -150, -120, -140 class indexes?
  - **Answer**: no. They are the logits of the classes 0 to 7, written as their distance to the top logit, which is why the top class shows 0.
  - **What the video should do**: label the rows "class index" and "logit minus the top logit". Say so in the narration.
- **Question**: why are the logits whole numbers, and how do they vary?
  - **Answer**: they are made up and rounded for the example. Real logits are decimals. Only their distance to the top logit matters.
  - **What the video should do**: write "made-up values" next to the row. Show one real logit row of an evaluated image before the made-up one.
- **Question**: the softmax row shows 1 for class 4 and 0 everywhere else. Is it an example of classes very far apart?
  - **Answer**: yes. It is the real float32 result for those logits. Every class more than about 103 below the top gets exactly 0, and the top class gets exactly 1.
  - **What the video should do**: show the same logits in float64 next to the float32 row. The tiny non-zero values then make the loss visible.
- **Question**: is the problem that the top-k becomes random?
  - **Answer**: yes. Once the classes after the first all read 0, `topk` picks among equal zeros. The order no longer follows the logits, so the true class can be left out of the top 5 even when its logit ranks it second.
  - **What the video should do**: put the two top-k lists side by side, one ranked on probabilities and one ranked on logits. Circle the true class missing from the first.
- **Question**: how does the fix work?
  - **Answer**: rank the top-k on the logits, which the evaluation already keeps. The softmax never changes the order of the classes, so ranking on logits gives the same top-k with no ties.
  - **What the video should do**: state that the softmax keeps the order. Show the one-line change of `compute_top_k_accuracy`.

### Decorrelation loss spike on the last batch (finding B4)
- **Scene**: `03_classification/02_the_bugs.yaml`, "A loss spike at the end of every epoch".
- **Question**: what do the green and red bars, and the formula D (D − 1) / (N − 1), mean?
  - **Answer**: D is the number of hidden units of the decorrelated layer (256). N is the number of images in the batch. Even unrelated units look a little correlated on a few images, by chance. Summed over all pairs of units, that chance part is about D (D − 1) / (N − 1). The green bar is that floor for a full batch of 256 images (256). The red bar is the floor for a last batch of 5 leftover images (16,320), about 64 times higher.
  - **What the video should do**: define D and N on screen before the formula. Compute it once with real numbers. Say what each bar stands for before saying it is too high. Give this finding its five steps, like the first findings.
- **Question**: so what is the problem?
  - **Answer**: the last batch of every epoch makes the loss jump about 64 times, and its gradient pushes the units on noise from 5 images. With 1 leftover image there is no loss and no gradient. The trainer drops the last incomplete batch only for a batch-normalized head, not for the decorrelation.
  - **What the video should do**: show the jump on a loss curve over two epochs. Show the one condition of `drops_last_training_batch` that misses the decorrelation.
- **Question**: how is this "noise" or "chance"? And does the batch need to be about as large as D, since both are 256?
  - **Answer**: a correlation is measured on the images of the batch only. Two unrelated units can rise on the same 3 images by luck and look strongly correlated; over 256 images that luck averages out. The squared chance correlation is about 1 / (N − 1) per pair. The batch does not need to match D: both being 256 is a coincidence. A larger batch only lowers the floor.
  - **What the video should do**: show the luck on a tiny case (two random units on 3 images, then on 256). Pick a batch size different from D, or say they are unrelated.

### The smaller bugs (closing list of the bugs chapter)
- **Scene**: `03_classification/02_the_bugs.yaml`, "The smaller bugs".
- **Question**: what do these one-line bugs mean, and what should I do about each?
  - **Answer**: the video lists five bugs in one sentence each, without their situation, consequence or action.
  - **What the video should do**: give each smaller bug one or two screens: when you meet it, the problem in plain words, why it matters, and what to do (or that nothing needs doing yet).

### Where am I in the video? (every finding)
- **Scene**: every chapter of `03_classification/` and `04_classification_part_2/`.
- **Question**: are we still on the same bug, or did a new one start? Which bug is this?
  - **Answer**: the videos never say it. A new finding starts without any announcement, and no screen shows its position.
  - **What the video should do**: open each chapter with an agenda of its findings ("Bug 1 of 4", …). Announce each new finding ("We move on to the second bug"), close it, and mark every screen with the finding, its plain name and the step of its story. See "Navigation" in `audit_video_rewrite_instructions.md`.
- **Question**: what does the header "Audit · Image Classification · Bugs and accuracy · 2 of 3" mean?
  - **Answer**: the task, the part of the video, and the chapter of that part (chapter 2 of 3). The video never says so.
  - **What the video should do**: explain the header in the first chapter, and list the chapters with what each covers.

### Many classes through a narrow head (finding L1)
- **Scene**: `03_classification/03_accuracy_and_convergence.yaml`, "Many classes through a narrow head", "The test behind it", "What you would see, and how it was proven".
- **Question**: is the problem that 8,192 features are narrowed to 512, then 256 (or 128), before 21,841 classes? Would one linear layer straight to the classes be better?
  - **Answer**: yes. Every class score is built from the last 256 numbers only. Dropout before each layer hides part of them again.
  - **What the video should do**: draw the head with its widths (8,192 → 512 → 256 → 21,841) and mark where each dropout sits.
- **Question**: "one direct linear layer" means no hidden layer, `fully_connected: []`?
  - **Answer**: yes. In the probe it was 512 features straight to 2,000 classes. In a configuration file it is `ClassificationHead.fully_connected: []`, which the head accepts.
  - **What the video should do**: show the setting of each compared head, not only its name.
- **Question**: a direct 8,192 → 21,841 layer has more weights than 8,192 → 512 → 256 → 21,841. Is that a problem?
  - **Answer**: yes, it costs memory. Direct: 179 million weights. Narrow head: about 10 million. 8,192 → 1,024 → 21,841: about 31 million. The audit fix is a middle ground: a last layer of 512 to 1,024 units, average pooling instead of flatten (with wider final backbone channels), and dropout only before the last layer.
  - **What the video should do**: give the weight count of each option, so that the viewer sees the price of the fix.
- **Question**: what is the effective rank of 38? Is it 38 classes among the 256 test images?
  - **Answer**: no, it does not count classes. It counts how many directions the 256 units of the second hidden layer really use. It was measured on two random batches of 256 test images of ImageNet-1k (many different classes, not recorded). Independent random features give about 128 on the same batches; the head gives 38, so most of its 256 units repeat each other. The step was 115,000, not "1 and 15,000".
  - **What the video should do**: define the effective rank, show the random baseline next to the measured value, say what the test batches contain, and write large step numbers on screen.

### An augmentation that is all or nothing (finding L2)
- **Scene**: `03_classification/03_accuracy_and_convergence.yaml`, "An augmentation that is all or nothing", "The test behind it", "What you would see, and how it was proven".
- **Question**: what does the video suggest, concretely?
  - **Answer**: the shipped files augment only 30 % of the images, and those get each of 26 types with its own probability (0.25, 0.5 for the left-right flip), about 6.75 types at once. The probe compared that with a smooth stack: 80 % of the images augmented, only 4 types (left-right flip, crop, brightness/contrast/saturation, blur). The fix: flips and crops on most images, 1 or 2 mild colour changes, no channel swap, no jigsaw.
  - **What the video should do**: show both stacks as configuration excerpts (probability, types, per-type probability) and the proposed setting.
- **Question**: what are the parameters of the smooth stack ("flips and crops on most images")?
  - **Answer**: the report gives only 80 % and the 4 types. It did not record their per-type probabilities. The repository's supervised strengths are: crop keeps 75 to 100 % of each side; brightness shifts by up to 40 levels, contrast and saturation scaled by 0.7 to 1.0; blur uses a 9 × 9 Gaussian kernel of sigma 2.5.
  - **What the video should do**: show every parameter of a compared setting, or say that it was not recorded.
- **Question**: why do jigsaw, translation and zoom matter for the head?
  - **Answer**: flatten ties each first-layer weight to one fixed cell of the 8 × 8 feature map. Those augmentations move the content between cells, so the same object lands on different weights.
  - **What the video should do**: show one object moving from one cell to another, and the weights it meets.

## Lessons For The Next Rewrites
- Show every compared setting in full (probabilities, types, strengths, layer widths), as a configuration excerpt. A name such as "smooth stack" is not enough.
- State the proposed fix as concrete settings, with what it costs (weights, memory, time).
- Define a measure (effective rank) with a baseline value before giving the measured one, and say what data it was measured on.
- Write large numbers on screen when they are spoken (115,000), so that the voice cannot be misheard.
- Label every axis and every row of a made-up example (class index, logit, probability). Say what each number is before saying what goes wrong.
- When the problem is a comparison (ranked on probabilities and ranked on logits), show both results next to each other, not only the broken one.
- Explain why the fix works in one sentence, not only what it changes.
- Avoid words with two meanings in boxes ("once fixed"). Write the plain action ("retrain after the fix").
- When a finding names a shipped configuration, check its real data and say whether it is harmed.
- Say early which runs the finding concerns (multi-label only, single-label only) and whether the fix is a setting or a code change.
- Always tell the viewer where they are: which finding, its position in the chapter, and whether a screen continues it or starts a new one.
- Keep the same depth until the end of a video. A finding told in one screen at the end of a chapter is not understood.
- Define every symbol of a formula (D, N) before showing it, and every bar or colour of a figure before its conclusion.
- Explain the smaller items as well as the main ones: a list of one-line bugs at the end of a chapter leaves the viewer without context or action.
- Avoid examples where two unrelated quantities share a value (256 units, batch of 256): the viewer assumes a link.
