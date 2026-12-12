# Pretrained Models

<!-- Written by scripts/models/publish_pretrained_model.py from manifest.json at every publication: edit the script, not this file. -->

## Table Of Content
- [Description](#description)
- [Published Models](#published-models)
- [Downloading The Models](#downloading-the-models)
- [Using A Model In A Configuration](#using-a-model-in-a-configuration)
- [Publishing A Model](#publishing-a-model)

## Description
This folder holds the models trained for this repository and shared with its users. Git tracks only `manifest.json` and this file. The model folders are downloaded from a [shared Google Drive folder](https://drive.google.com/open?id=1KaeAMxuUdO4PqPsHduMyLif8TwhfUScC), one subfolder per task, without an account.

Each model is the last checkpoint of a training run. It keeps the moving average of the weights when the run kept one (`averaged`), and the trained weights otherwise (`trained`). The optimizer state is left out.

## Published Models
If you are looking for a model, this table lists every published one, with the size of its download.

| Name | Task | Run | Iteration | Weights | Megabytes | Published |
| --- | --- | --- | ---: | --- | ---: | --- |
| imagenet-classification-large | classification | CLS_IN-KAR-256_SE-RES-BN-B1x128.2x128.2x128.16x256.20x256.20x256_HFLAT.512.256-HLN_MC21842 | 121 896 | averaged | 210.9 | 2026-12-08 |
| imagenet-classification-medium | classification | CLS_IN-KAR-256_SE-RES-BN-B1x64.2x64.2x64.16x128.20x128.20x128-PT_HFLAT.512.256-HLN-HPT_MC21842 | 250 000 | averaged | 82.7 | 2026-12-12 |
| imagenet-classification-small | classification | CLS_IN-KAR-256_SE-RES-BN-B1x32.2x32.2x32.16x64.20x64.20x64_HFLAT.256.128-HLN_MC21842 | 167 045 | averaged | 30.7 | 2026-12-08 |
| open-images-detection-medium | object_detection | DET_IN-KAR-1024_SE-RES-BN-B1x64.2x64.2x64.16x128.20x128.20x128.20x128-PT_L34567-NPAN64BN_A15.8-768.cac574_RBN-R2x64-RPL_DSE-DRES-DBN-D7.2x64.128.64_MC601 | 91 764 | averaged | 69.2 | 2026-12-08 |
| open-images-detection-small | object_detection | DET_IN-KAR-1024_SE-RES-BN-B1x32.2x32.2x32.16x64.20x64.20x64.20x64-PT_L34567-NPAN32BN_A15.8-768.cac574_RBN-R2x32-RPL_DSE-DRES-DBN-D7.2x32.64.32_MC601 | 93 457 | averaged | 18.9 | 2026-12-08 |

The ImageNet images are licensed for non-commercial research only. Check the ImageNet terms of access before using a model trained on them in a product.

## Downloading The Models
A training downloads the models it needs by itself. Should you need them before, for instance on a machine that will train offline, download them with one command.

```bash
# Download every published model
uv run python -m scripts.models.download_pretrained_models

# Download some of them
uv run python -m scripts.models.download_pretrained_models --models <name> <name>

# List the models and whether this machine holds them
uv run python -m scripts.models.download_pretrained_models --list
```

## Using A Model In A Configuration
In order to start a training from a published model, point the `pretrained` block of a section to its folder. The path is taken from the root of the repository.

```yaml
Backbone:
  pretrained:
    experiment_folder: pretrained_models/<name>
    iteration: null
```

A new training downloads the model when it is missing, or when `git pull` brought a newer version. `check_configuration --check_paths` does the same.

## Publishing A Model
Only the owner of the Drive folder publishes. The folder is `google_drive:Pretrained Models Vision Language Model`, as rclone names it on the machine of the owner.

Before the first publication, the owner installs rclone and connects it to their Google Drive once. On a machine without a browser, rclone prints an `rclone authorize` command to run on one that has a browser.

```bash
# Install rclone
sudo -v ; curl https://rclone.org/install.sh | sudo bash

# Connect it to the Google Drive of the owner
rclone config create google_drive drive scope=drive
```

Then write the folder in `manifest.json` (`"drive_folder": "google_drive:<folder>"`) and commit it. Until then, the script installs the models on this machine only. The first publication creates the folder and shares it with anyone who has its link.

Each time a run should be shared, publish its last checkpoint. The script shows the models, asks for a confirmation, uploads them, downloads them back without an account to check them, and updates `manifest.json` and this file.

```bash
# Publish the last checkpoint of a run under a name
uv run python -m scripts.models.publish_pretrained_model --experiment_folder ~/Data/<run> --name <name>

# Publish again every model whose run holds a newer checkpoint
uv run python -m scripts.models.publish_pretrained_model

# Build and list the models without uploading anything
uv run python -m scripts.models.publish_pretrained_model --dry_run
```

Every version stays in the folder under `<task>/<name>/iteration_<n>/`, so that an older commit still downloads its models. A publication larger than the free space of the Drive is refused. Delete an old version with `rclone purge "google_drive:<folder>/<task>/<name>/iteration_<n>"`.

Commit `manifest.json` and this file after a publication. The users receive the new versions after a `git pull`.
