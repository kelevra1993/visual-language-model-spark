# Audit Actions Taken

Whenever a finding of a task audit report is implemented or left out on purpose, it is removed from its report and listed here.

## Classification

If you are looking for a finding that left [classification.md](classification.md), it is here.

| Finding | Status | Summary |
|---|---|---|
| B1 | Implemented | Multi-label balanced weights go on the positive targets only: images without the class / images with it. |
| B5, stale class weights on resume | Implemented | The class weights are set again from the training split when a checkpoint is loaded. |
| B2, top-k on tied zero probabilities | Implemented | The top-k accuracy ranks the classes on the logits of every test batch (`select_top_classes`), not on the float32 probabilities that tie at 0 more than about 103 below the top logit. |
| B2, probabilities saturated at 1 for the thresholds and curves | Not implemented | Left to the existing logit temperature: `softmax(logits / T)` of the temperature explorer spreads the probabilities squeezed against 1 before the thresholds are chosen. |
