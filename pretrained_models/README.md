# Pretrained Models

<!-- Written by scripts/models/publish_pretrained_model.py from manifest.json at every publication: edit the script, not this file. -->

## Table Of Content
- [Description](#description)
- [Published Models](#published-models)
- [Downloading The Models](#downloading-the-models)
- [Using A Model In A Configuration](#using-a-model-in-a-configuration)
- [Publishing A Model](#publishing-a-model)

## Description
This folder holds the models trained for this repository and shared with its users. Git tracks only `manifest.json` and this file. The model folders are downloaded from a public Google Cloud Storage bucket, without an account.

Each model is the last checkpoint of a training run. It keeps the moving average of the weights when the run kept one (`averaged`), and the trained weights otherwise (`trained`). The optimizer state is left out.

## Published Models
If you are looking for a model, this table lists every published one, with the size of its download.

No model is published yet.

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
Only the owner of the bucket publishes. The bucket is not set yet.

Before the first publication, the owner creates the bucket once, in a region of the free tier, and lets anyone read it.

```bash
# Log in with the account that owns the bucket
gcloud auth login

# Create the bucket in a free tier region, without soft delete
gcloud storage buckets create gs://<bucket> --project=<project> --location=us-central1 --default-storage-class=STANDARD --uniform-bucket-level-access --soft-delete-duration=0

# Let anyone read the models over HTTPS
gcloud storage buckets add-iam-policy-binding gs://<bucket> --member=allUsers --role=roles/storage.objectViewer

# Get an email if the bill of the billing account reaches one dollar
gcloud billing budgets create --billing-account=<billing account> --display-name=pretrained-models --budget-amount=1USD --threshold-rule=percent=0.5
```

Then write the bucket name in `manifest.json` (`"bucket": "<bucket>"`) and commit it. Until then, the script installs the models on this machine only.

Each time a run should be shared, publish its last checkpoint. The script shows the models, asks for a confirmation, uploads them, downloads them back to check them, and updates `manifest.json` and this file.

```bash
# Publish the last checkpoint of a run under a name
uv run python -m scripts.models.publish_pretrained_model --experiment_folder ~/Data/<run> --name <name>

# Publish again every model whose run holds a newer checkpoint
uv run python -m scripts.models.publish_pretrained_model

# Build and list the models without uploading anything
uv run python -m scripts.models.publish_pretrained_model --dry_run
```

Every version stays in the bucket under `<name>/iteration_<n>/`, so that an older commit still downloads its models. A publication taking the bucket beyond 5 gigabytes, the free storage, is refused. Delete an old version with `gcloud storage rm --recursive gs://<bucket>/<name>/iteration_<n>`.

Commit `manifest.json` and this file after a publication. The users receive the new versions after a `git pull`.
