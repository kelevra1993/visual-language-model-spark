# Audit Actions Taken

Whenever a finding of a task audit report is implemented or left out on purpose, it is removed from its report and listed here.

## Classification

If you are looking for a finding that left [classification.md](classification.md), it is here.

| Finding | Status | Summary |
|---|---|---|
| B1 | Implemented | Multi-label balanced weights go on the positive targets only: images without the class / images with it. |
| B5, stale class weights on resume | Implemented | The class weights are set again from the training split when a checkpoint is loaded. |
