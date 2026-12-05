# Questions Raised While Watching The Audit Videos

## Table of Contents
- [Purpose](#purpose)
- [How To Add A Question](#how-to-add-a-question)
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

## Image Classification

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

## Lessons For The Next Rewrites
- Label every axis and every row of a made-up example (class index, logit, probability). Say what each number is before saying what goes wrong.
- When the problem is a comparison (ranked on probabilities and ranked on logits), show both results next to each other, not only the broken one.
- Explain why the fix works in one sentence, not only what it changes.
