# Audit Actions Taken

Whenever a finding of a task audit report is implemented or left out on purpose, it is removed from its report and listed here.

## Classification

If you are looking for a finding that left [classification.md](classification.md), it is here.

| Finding | Status | Summary |
|---|---|---|
| B1 | Implemented | Multi-label balanced weights go on the positive targets only: images without the class / images with it. |
| B5, stale class weights on resume | Implemented | The class weights are set again from the training split when a checkpoint is loaded. |
| B2, top-k | Implemented | The top-k accuracy ranks the classes on the logits, not on probabilities tied at 0. |
| B2, probabilities saturated at 1 | Not implemented | Left to the logit temperature, which spreads them before the thresholds are chosen. |
| L1 | Not implemented | Head width, flatten and dropout are chosen per training run. |
| L2 | Not implemented | The augmentation stack is chosen per training run. |
