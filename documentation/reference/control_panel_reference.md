# Control Panel Reference

If you would rather work from a browser than from terminals, the control panel runs every step of the repository from one page: configurations, trainings, runs, evaluations, exports, serving, datasets and every script. This reference completes the [Control Panel](../../README.md#control-panel) section of the README.

## Table Of Content
To find your way in this reference, the sections are:
- [Starting The Panel](#starting-the-panel)
- [Pages](#pages)
- [Jobs And The Training Queue](#jobs-and-the-training-queue)
- [Configurations](#configurations)
- [Sweeps](#sweeps)
- [Runs](#runs)
- [TensorBoard, MLflow And The Temperature Explorer](#tensorboard-mlflow-and-the-temperature-explorer)
- [Scripts](#scripts)
- [Machine](#machine)
- [Export Sizes](#export-sizes)
- [Serving](#serving)
- [Inference](#inference)
- [Datasets](#datasets)
- [State Folder](#state-folder)

## Starting The Panel
Before opening the panel, start its server from the repository root. It serves `http://127.0.0.1:8095/`.

```bash
# Serve the panel on port 8095
uv run python -m vision_training.control_panel.serve_control_panel

# The same, on another port with one more experiments folder
uv run python -m vision_training.control_panel.serve_control_panel --port 8096 --experiments_roots ~/Data/<experiments>
```

| Argument | Meaning |
|---|---|
| `--port` | the local port, `8095` by default |
| `--host` | the address listened on, `127.0.0.1` by default, so that only this machine and its SSH tunnels reach it |
| `--experiments_roots` | the folders searched for runs; by default the folders of the repository root and of the `EXPERIMENTS_ROOT` of `.env` whose name holds `experiments`, and the experiment folders of the launch files, their placeholders replaced with the values of `.env` |
| `--readable_roots` | the folders whose files the pages may show besides the repository and the experiments folders; by default the home folder, and the `DATA_ROOT` of `.env` when it lies outside it |
| `--state_folder` | the folder of the jobs, the queue and the settings, `~/.cache/vision_training_control_panel` by default |

Should you open the panel from another computer, forward its port through SSH, then open `http://localhost:8095/` there. The **TensorBoard And MLflow** page prints the tunnel command with the ports of every running viewer.

```bash
# On the other computer: forward the port of the panel
ssh -N -L 8095:localhost:8095 <user>@<machine>
```

Stopping the server (Ctrl+C) leaves its jobs running. A new server finds them again. The training queue launches nothing while the server is stopped; it goes on once a page of the new server is opened.

## Pages
To find a page, look in the sidebar. It groups the pages by step, and each group folds.

| Section | Pages |
|---|---|
| Overview | **Dashboard** (machine, running trainings, quick actions, recent runs), **Jobs And Queue**, **Machine** |
| Train | **Configurations**, **Sweeps** |
| Analyse | **Runs**, **Compare Runs**, **Evaluation Scripts**, **TensorBoard And MLflow** |
| Deploy | **Inference**, **Export Sizes**, **Exports**, **Serving**, **Deployment Scripts** |
| Data | **Datasets**, **Data Scripts** |
| Tools | **All Scripts**, **Pretrained Models**, **Documentation** |

<p align="center">
  <img src="../../README/control_panel_dashboard.png" width="100%" alt="Dashboard: the machine, the running trainings and the shortcuts to the usual tasks." />
</p>

*Dashboard: the machine, the running trainings and the shortcuts to the usual tasks.*

The address of a page keeps its state (`#/run?run=<folder>&tab=curves`), so that a page can be bookmarked or sent.

If you know what you are looking for, press **Ctrl K** (or `/`). The command palette searches the pages, the runs, the launch files and the scripts by any part of their name.

| Key | Action |
|---|---|
| `Ctrl K`, `/` | open the command palette |
| `↑`, `↓`, `Enter` | move through the palette or a dropdown and open the choice |
| `[` | fold or unfold the sidebar |
| `←`, `→` | previous or next image of an enlarged image; the wheel zooms it, a drag moves it, a double-click fits it |
| `Esc` | close a palette, dropdown or window |
| `?` | list the shortcuts |

The fields that take a run, a launch file, a checkpoint or a setting with named choices are dropdowns. Typing filters their choices, and a value outside them can still be typed.

While the panel sits in a background tab, its title and icon tell how the work goes: `(2 running)` and a green dot, or `(1 failed)` and a red dot until the jobs page is opened. A job ending after a minute or more, or failing, is also notified by a toast in the page. The browser shows the notification too once **Notify me when jobs end** is chosen in the command palette.

A page holding unsaved changes (the launch file editor) asks before another page opens or the tab closes.

## Jobs And The Training Queue
Each time the panel launches something (a training, a script, a viewer, an estimate), it runs as a job detached from the server. Its console is written to `<state folder>/jobs/<job>/console.log` and followed live on the **Jobs And Queue** page.

- **Stop** sends an interrupt (Ctrl+C) to the command. A training saves its checkpoint, then exits.
- **Terminate** ends the command without saving.
- **Remove the record** deletes the job folder of an ended job, and **Remove ended records** those of every ended job. The outputs of the jobs stay.
- The removals of a job record, of the ended records and of a queued training run after six seconds. Until then, **Undo** in the toast keeps them.
- **Run again with changes** opens the form of the script of the job, filled with the arguments of its command.

To see when a training ends, the training cards of the **Dashboard** and the **Time left** column of the jobs show its iteration, its speed over its last points and its time left. A training process names no run, so the panel takes the active run whose saved `training_configuration.yaml` is the launch file of the process. When the launch file was edited since, it takes the active run whose configuration was saved within half an hour after the start of the process.

The console of a job keeps the end of the log in view while lines arrive, its button reading **Following**. Scrolling up pauses it, and the button then counts the new lines; a click on it goes back to the end. **Search the log** marks every match, `Enter` and `Shift Enter` move between them. The error lines (tracebacks, exceptions, CUDA errors, out of memory) are marked in red, and a failed job opens at the first one. **Download** saves the lines the page holds as text. For a long log, these are the last ones only: the whole log is the `console.log` of the job.

So that the trainings do not slow each other down, **Add to queue** waits for room before launching. The queue launches its next training when:

| Setting | Default | Meaning |
|---|---|---|
| `maximum_parallel_trainings` | `2` | trainings running at once, the trainings started from a terminal included |
| `minimum_available_memory_gigabytes` | `25` | available memory needed before a launch |
| `queue_paused` | `false` | no launch while paused |

The queue checks every 10 seconds. After a launch, it waits a minute so that the new training reaches its memory before the next check.

## Configurations
Whenever a launch file must be created or changed, open it on the **Configurations** page. Its files are listed by folder. The folders of `vision_training/configurations/` are open, the other folders are folded.

- **Settings** shows every setting with the comment written above it. An edit replaces the value of its line only, every comment kept. A number typed as `3e-4` is written `3.0e-4`, which YAML reads as a number. The bar above the settings jumps to a section. A setting whose comment quotes its choices is a dropdown of them. The `experiment_folder` of a `pretrained` section and `teacher_experiment_folder` are dropdowns of the shared pretrained models and the runs. A changed setting has a **Reset** button, and **only changed** lists the changed settings alone.
- **Text** edits the whole file. Saving the text asks first when changes of the Settings tab are pending, since the text does not hold them.
- **Check And Launch** loads the file as a training would. It shows the run name, the run folder, and whether the run exists and from which checkpoint it would resume. **Check the paths** runs `vision_training.check_configuration --check_paths`.
- **Compare** lists the differences with another file or with the saved configuration of a run.
- **Backups** lists the copies of this file made before every overwrite, in `<state folder>/configuration_backups/`. **Restore** writes one back, the current file kept as a new backup. A backup made before the panel recorded the folder of the copied file (the `.source` file beside it) can be opened, not restored, since several task folders hold files of one name.
- The buttons above the tabs act on the open file. **Launch now** starts its training and **Add to queue** queues it, once its changes are saved. **Save as…** creates a new launch file from it, with its pending changes.

In order to resume a run with its own settings, press **Resume training** on its run page. The saved `training_configuration.yaml` is relaunched from a copy in `<state folder>/resume_configurations/`.

<p align="center">
  <img src="../../README/control_panel_configurations.png" width="100%" alt="Configurations: the check of a launch file, with the run it trains." />
</p>

*Configurations: the check of a launch file, with the run it trains.*

## Sweeps
Suppose several learning rates or batch sizes must be compared. The **Sweeps** page writes one launch file per combination of the values given to some settings of a base file.

- The swept settings are chosen from a dropdown of the settings of the base file, with their current value.
- **Every combination** gives every combination of the values. **Values taken together** gives one launch per position, each setting having as many values.
- A sweep has 64 launches at most.
- **Preview** checks every launch as a training loads it and shows its run, without writing the launch files.
- **Write the files** writes `<base file folder>/sweeps/<sweep name>/<sweep name>_<number>.yaml` and the record `sweep.json`.
- When two launches would train the same run folder (settings without run name token), every file gets `run_name_suffix: "<sweep name>-<number>"`.
- **Queue them all** adds every valid launch to the training queue.

Once the runs of a sweep are evaluated, open the sweep in **Sweeps written**. Its **Results** show the best test score of the run of every launch as bars, the best first, with its swept values, last score and progress. **Compare these runs** opens them in **Compare Runs**.

<p align="center">
  <img src="../../README/control_panel_sweeps.png" width="100%" alt="Sweeps: three learning rates checked with Preview before any file is written." />
</p>

*Sweeps: three learning rates checked with Preview before any file is written.*

## Runs
To find a run, open the **Runs** page. It lists the runs of every experiments folder, with their task, last activity, checkpoints and headline test metric. An experiments folder can be added from the page, kept in `<state folder>/experiments_roots.json`.

<p align="center">
  <img src="../../README/control_panel_runs.png" width="100%" alt="Runs: the runs of every experiments folder, with their best and last test score." />
</p>

*Runs: the runs of every experiments folder, with their best and last test score.*

The run page has six tabs:

| Tab | Content |
|---|---|
| Overview | best and last test scores, progress, speed (evaluation pauses left out), time left, checkpoints, classes, reports and exports, jobs of the run, disk space (on **Measure**) |
| Curves | every training, validation and test curve under the names of the reports (`Total Loss`, `Accuracy`, `Precision/<class>`), whether the run wrote the TensorBoard tags with the `Loss` and `Test` sections (`Loss/Total`, `Test/Accuracy`) or before them, with smoothing and logarithmic losses; the scale ignores the outliers (the spike of the first iterations) unless unticked; the hover cursor is shared by the charts; drag across a chart to zoom, double-click to go back |
| Evaluations | the evaluation summary, the per-class tables and the reports of an evaluated iteration chosen from a dropdown, trained or averaged weights, and the explorer of its predictions (below) |
| Images | the image folders of the evaluations, and the progression of an evaluation sample over the iterations |
| Configuration | the saved configuration, compared with a launch file or with the configurations archived when the run resumed |
| Notes | a note and a star on the run, kept in `<state folder>/run_notes.json` |

Suppose a class is often mistaken for another. The opened iteration of a run shows **Explore the predictions**: the whole explorer for CLS, M2O, M2M and CMP, the confusion matrix and the detections for DET, the confusion matrix alone for SEL, INS and SEG.

- **Confusion matrix** draws the matrix in counts, in shares of the true class (recall on the diagonal) or of the predicted class (precision on the diagonal). A click on a cell opens its images. Above 60 classes, the most frequent confusions are listed instead.
- **Predictions** shows the images of the predictions, filtered by right or wrong, true class, predicted class and confidence, sorted by confidence or by the probability of the true class (likely label errors first). A bar of the confidence histogram keeps its tenth only.
- **Class threshold** gives the precision, recall and F1 of one class at every threshold of its score, with the threshold saved by the evaluation and the best F1 marked. Its buttons open the false positives, the missed samples and the found ones at the chosen threshold.
- **Detections** (DET) draws the true and detected boxes over every test image. An object is found by a detection of its class kept at the chosen score with an overlap of at least 0.5, as for the average precision at 0.5. Found objects are green, missed ones yellow, right detections blue and false ones red. The images are filtered by class and by their errors and sorted by them, and the boxes, their labels and their opacity are switched in place. A cell of the detection matrix opens the images missing its true class, or the false detections of the background row.

<p align="center">
  <img src="../../README/control_panel_run_evaluations.png" width="100%" alt="Evaluations tab of a run: the confusion matrix in shares of the true class, each cell opening its images." />
</p>

*Evaluations tab of a run: the confusion matrix in shares of the true class, each cell opening its images.*

The images and the threshold need the `predictions.csv` of the iteration, written with `evaluation.save_predictions: True` or `evaluate_checkpoint.py --save_predictions True`. Without it, the matrix shows its counts only. The detections need the `predictions.jsonl` the same setting writes for DET, and the `labels.json` of the evaluated split for the objects. INS writes no predictions file, so its masks are not drawn. The images are read in the `data` folder of the evaluated split.

The buttons at the top of the run page start TensorBoard on the run, MLflow when the run is tracked, and the temperature explorer for a CLS run. The others resume the run, open the forms of its evaluation and export with the run filled in, and open the **Inference** page on it.

**Compare Runs** shows the runs picked on the runs page, or added from its own dropdown, side by side: their headline metrics, the settings that differ, and every curve overlaid, one colour per run. The first run is the baseline: every other run shows the change of its best test score from it (in points for the rates), and the pin of a row makes that run the baseline. A click on a legend entry hides or shows its curve, and hovering it highlights the curve. **Same evaluation sample** shows the sample image of the same name from every compared run side by side, at its last or best evaluation; the arrows of the enlarged image move from one run to the next.

<p align="center">
  <img src="../../README/control_panel_compare.png" width="100%" alt="Compare Runs: the scores against the first run, and the settings that differ." />
</p>

*Compare Runs: the scores against the first run, and the settings that differ.*

The filters of the runs page (task, folder, active or starred) are kept in the address.

Say you compare runs that differ by one setting. **Columns** on the runs page hides columns and adds settings of the runs as columns, read in their `training_configuration.yaml`. The settings that differ between runs are listed first, and a search finds the others. The choice is kept in the browser.

## TensorBoard, MLflow And The Temperature Explorer
If one wishes to explore a run with TensorBoard or MLflow, start the viewer from the run page or from the **TensorBoard And MLflow** page. Each viewer runs as a job on a free port, from `6006` (TensorBoard), `5000` (MLflow) and `8091` (temperature explorer). The viewers started outside the panel are listed too, when they listen on one of the first five ports of their kind.

## Scripts
Should a script of the repository be needed, the **All Scripts** page has a form for each one taking arguments, except the ImageNet download, the temperature explorer and the panel itself. The form is built from the parser of the script, read by running it until it parses its arguments, so that it follows the script. The script runs as a job with the values typed in. A script publishing outside the machine asks for a confirmation first.

<p align="center">
  <img src="../../README/control_panel_scripts.png" width="100%" alt="All Scripts: the form of the checkpoint evaluation." />
</p>

*All Scripts: the form of the checkpoint evaluation.*

## Machine
In case a training slows down or memory runs short, the **Machine** page shows where the memory goes.

- **Memory** splits the memory as the kernel counts it: processes, GPU memory of the processes, page cache, kernel caches, free. On the DGX Spark, the GPU memory is taken from the same memory without being counted as process memory. The available memory is drawn over the last hour against the margin of the queue. Every application is listed with its resident, proportional and GPU memory. Proportional memory counts the pages shared by forked loader workers once. A training can be stopped from its row.
- **GPU** shows the utilization, power, temperature and load over the last hour, and the applications on the GPU.
- **Containers** lists the Docker containers with their memory and processor use (`docker stats`).
- **Disk Space** shows the free space of the disks and every run by size, split into checkpoints, TensorBoard, evaluations, exports and other files.

<p align="center">
  <img src="../../README/control_panel_machine.png" width="100%" alt="Machine: where the memory goes, and the applications holding it." />
</p>

*Machine: where the memory goes, and the applications holding it.*

## Export Sizes
Before training a model, its export sizes can be estimated on the **Export Sizes** page. The page runs `scripts/deployment/estimate_export_sizes.py` as a job. It builds each model on the CPU with random weights and prints the Export Sizes panel of the training launch: PyTorch weights, TorchScript, ONNX, TensorRT engines and training checkpoint.

- Add launch files one by one, or the `*_model.yaml` files of a task.
- Add variants of one launch file by giving settings and their values, e.g. `Data.image_settings.size` with `256, 512, 1024`. An estimate takes 24 configurations at most, variants included.
- The sizes are compared side by side, a bar per size. Every estimate is kept in `<state folder>/export_size_estimates/`.

```bash
# The same estimate from a terminal
uv run python -m scripts.deployment.estimate_export_sizes --configuration_paths <launch file> [<launch file> ...]
```

The script runs on 4 threads by default (`--threads`), and the page launches it at a lower priority (`nice -n 10`), so that the loader workers of the running trainings keep their cores.

## Serving
If you are looking for the Triton server, the **Serving** page reads the server of `vision_training/deployment/triton/docker-compose.yml`.

- **Server** shows the container, its image, its ports and its mounted repository, the health of the server and its models with their statistics, and the container log. **Start**, **Stop** and **Restart** run `docker compose` as jobs after a confirmation that shows the command. Start and restart are refused while the mounted `served_models` folder is missing.
- **Model Repository** lists the models of a repository with their versions, files, input contract, configuration and, when the export recorded it, the run they came from. The window of a served model shows how to call it from code, with its own input and output names: through the helpers of the repository, with `tritonclient` alone, or with `curl`.
- **Exports** lists the runs holding exports in their `Exports/` folder or parity reports, or one chosen run. The models written by `export_model.py` go to the served repository instead, shown by **Model Repository**. The buttons of a run open the forms of the export, of the throughput measure (`run_inference`) and, for CLS, of the half precision trial.
- **Test Request** sends up to 8 images (one request each), or one sequence of frames, to a served model. It shows the outputs and the time of every request. The run the model was exported from gives the preprocessing.
- **Serving Benchmark** shows the results of `benchmark_serving_formats.py` and `evaluate_served_formats.py`: test metrics of every served path, throughput and median request time by batch size.

## Inference
To run a checkpoint on images, open the **Inference** page from the sidebar or from a run page.

- **Model** starts a session on a run, a checkpoint and optionally its averaged weights. The model is loaded once, in a worker process of its own. A live session with the same run, checkpoint and weights is reused.
- **Images** sends images dropped in the page, the images of a folder of the machine, or samples of the test split of the run: at most 64 images, or 8 sequences or pairs, at once.
- **Predictions** draws the output of every task with its preprocessing, model and drawing times. The score slider of DET, INS and KPT redraws without running the model again. For DET and INS, the class thresholds of the evaluation can replace it.

| Task | Shown |
|---|---|
| CLS | the five best classes with their probabilities, and the thresholds of the run reached or not |
| DET, INS | boxes with class names and scores, and the masks of INS |
| KPT | keypoints and skeleton |
| SEG | the class map over the image, with the share of every class |
| M2O, CMP | the frames of the sequence or of the pair, with the five best classes |
| M2M, SEL | the class of every frame, and for SEL the frames chosen for every class |
| SSL | the size and norm of every representation, their cosine similarities and the nearest image of each |

For the sequence tasks, a folder of frames is one sequence, and a folder of sequence folders gives one sequence per subfolder. A CMP pair is a folder with `before` and `after` subfolders, or a folder of frames split in two halves.

A session stops after 15 minutes without request, when the panel stops, or from its **Stop** button. At most 3 sessions run at once, and none starts below the memory margin of the queue. Its images sit in `<state folder>/inference_sessions/` and are deleted when it stops; its log stays in the `logs` folder beside them.

## Datasets
To check a split before training on it, open it on the **Datasets** page. The page lists the splits named by the launch files and the runs, grouped by task, then by dataset. **Open the split** adds any other split folder to the list. The ImageNet folders are left out.

- **Statistics** counts the samples, the classes, the objects per image, the box sizes and aspect ratios, the keypoints, the sequence lengths and the mask coverage. The image sizes of DET, INS and KPT come from the manifest, those of the other tasks from a sample of 100 files. Statistics are cached until the manifest changes. A manifest above 64 MB is read in a process of its own; above 512 MB the page asks first, with a memory estimate. Above 64 MB, the manifest is not read when that would leave less available memory than the margin of the queue.
- **Gallery** draws records with their labels: boxes, masks, keypoints, segmentation, captions, frame strips and comparison pairs. It holds every record of a manifest up to 64 MB, and above it the first records, some of every category and random ones.
- **Label mapping** shows the class index of every category for a configuration or a mapping file.

<p align="center">
  <img src="../../README/control_panel_datasets.png" width="100%" alt="Datasets: the gallery of a split of the synthetic shapes, with its boxes and masks." />
</p>

*Datasets: the gallery of a split of the synthetic shapes, with its boxes and masks.*

## State Folder
To find what the panel keeps, open its state folder (`~/.cache/vision_training_control_panel` by default). Deleting it loses the job history, the queue and its settings, the notes and stars, the backups of the launch files, the export size estimates and the experiments folders added from the page, never a run.

| Entry | Content |
|---|---|
| `jobs/<job>/` | `job.json`, `console.log`, `process.json`, `exit.json` and `runner.log` of every job, with `stop_requested.json` when it was stopped |
| `training_queue.json`, `settings.json` | the queued trainings and the settings of the queue |
| `configuration_backups/` | the copies of the overwritten launch files |
| `resume_configurations/` | the copies of the saved configurations of the resumed runs |
| `export_size_estimates/` | the request and results of every export size estimate |
| `run_notes.json`, `experiments_roots.json` | the notes and stars of the runs and the experiments folders added from the runs page |
| `tool_catalog_cache.json` | the parsers of the scripts, read again when a script changes |
| `dataset_browser/` | the statistics, gallery records and drawings of the splits, and the splits opened by hand |
| `inference_sessions/` | the images of the live inference sessions and the logs of the last ones |
| `serving_test_requests/` | the images of a test request, deleted once read |
