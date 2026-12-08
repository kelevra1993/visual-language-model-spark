/*
Inference page of the control panel (section Deploy): a trained run, checkpoint and weights (trained or averaged) loaded
once into an inference session (inference_sessions.py, a worker process holding the model on the GPU, stopped after
fifteen minutes without request), then run on images uploaded from the browser (dropped or chosen), on the images of a
folder of the machine, or on random samples of the test split of the run. Every image comes back drawn by the worker
with the drawing of the evaluation samples of its task (boxes, masks, keypoints, class map, frame grids, captions),
with its milliseconds and its decoded prediction; the detection, instance segmentation and keypoint results are
redrawn at another score threshold, or at the class thresholds of the evaluation, without running the model again.
Opened from a run page with '#/inference?run=<run folder>&iteration=<n>'.
*/
"use strict";

// Style of the page: the drop zone of the uploads, the grid of the result cards and the similarity table
Panel.addInferenceStyle = function () {
  if (document.getElementById("inference-page-style")) return;
  document.head.append(Panel.element("style", {id: "inference-page-style"}, [`
    .inference-drop-zone { border: 2px dashed var(--border); border-radius: 8px; padding: 22px; text-align: center;
      cursor: pointer; color: var(--text-secondary); }
    .inference-drop-zone.dragging { border-color: var(--accent); color: var(--accent); }
    .inference-results { display: grid; gap: 14px; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); }
    .inference-results.wide { grid-template-columns: 1fr; }
    .inference-result-card { background: var(--surface-raised); border: 1px solid var(--border); border-radius: 8px;
      padding: 8px; min-width: 0; }
    .inference-result-card img { width: 100%; display: block; cursor: zoom-in; border-radius: 4px;
      background: var(--grid); }
    .inference-result-title { font-weight: 600; font-size: 13px; margin: 6px 0 2px; overflow-wrap: anywhere; }
    .inference-result-timing { font-size: 12px; color: var(--text-secondary); margin-bottom: 6px; }
    .inference-result-card table { font-size: 12.5px; }
    .inference-source-choice { display: flex; gap: 14px; margin: 0 0 10px; flex-wrap: wrap; }
    .inference-similarity td.numeric { text-align: right; }
  `]));
};

// Task codes of the run names, shown next to the task
Panel.inferenceTaskCodes = {classification: "CLS", object_detection: "DET", instance_segmentation: "INS",
  keypoint_detection: "KPT", semantic_segmentation: "SEG", sequence_classification: "M2O",
  sequence_labelling: "M2M", sequence_comparison: "CMP", frame_selection: "SEL", self_supervised: "SSL"};

// Tasks whose results are redrawn at another score threshold, and those with class thresholds per class
Panel.inferenceThresholdTasks = ["object_detection", "instance_segmentation", "keypoint_detection"];
Panel.inferenceClassThresholdTasks = ["object_detection", "instance_segmentation"];

// Largest total size of the images sent from the browser in one request, below the body limit of the server once
// encoded in base64
Panel.inferenceMaximumUploadBytes = 44 * 1024 * 1024;

// Probability or score shown as a rate
Panel.formatInferenceRate = function (value) {
  return value === null || value === undefined ? "–" : Panel.format.percent(value);
};

// Reading of a file chosen in the browser as a data URL, the form the upload route decodes
Panel.readFileAsDataUrl = function (file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error(`The file ${file.name} cannot be read.`));
    reader.readAsDataURL(file);
  });
};

// Description of the model of a session: its run, checkpoint, weights, input and thresholds
Panel.describeInferenceModel = function (session) {
  const model = session.model;
  const thresholds = model.thresholds;
  let thresholdText = "none";
  if (thresholds && thresholds.classes && thresholds.target_precision !== undefined && thresholds.target_precision !== null) {
    const fromFile = Panel.inferenceClassThresholdTasks.includes(model.task)
      ? thresholds.classes.filter((entry) => entry.source === "class_thresholds.json").length
      : thresholds.classes.filter((entry) => entry !== null).length;
    thresholdText = `${fromFile} of ${thresholds.classes.length} classes reach ` +
      `${Panel.format.percent(thresholds.target_precision, 0)} precision`;
    if (thresholds.logit_temperature !== undefined && thresholds.logit_temperature !== 1) {
      thresholdText += `, logit temperature ${thresholds.logit_temperature} (saved from the temperature explorer)`;
    }
  } else if (thresholds && thresholds.classes) {
    thresholdText = "the evaluation had no target precision";
  }
  const thresholdFile = thresholds ? (thresholds.class_thresholds_file || thresholds.file) : null;
  return Panel.keyValues([
    ["Run", Panel.element("a", {href: Panel.href("run", {run: model.run_folder})}, [model.run_name])],
    ["Task", `${model.task} (${Panel.inferenceTaskCodes[model.task] || "?"})`],
    ["Checkpoint", `iteration ${Panel.format.integer(model.iteration)}, ` +
      `${model.use_averaged_weights ? "averaged weights (EMA)" : "trained weights"}`],
    ["Input", `${model.image_size} pixels, ${model.keep_ratio ? "aspect ratio kept (padded)" : "stretched"}` +
      (model.sequence_task ? `, sequences of up to ${model.maximum_sequence_length} frames` : "")],
    ["Class thresholds", thresholdFile ? Panel.element("span", {}, [thresholdText, " · ",
      Panel.element("a", {href: "#", onclick: (event) => { event.preventDefault(); Panel.showTextFile(thresholdFile); }},
        [thresholdFile.split("/").slice(-3).join("/")])]) : thresholdText],
    model.score_threshold ? ["Score threshold", `${model.score_threshold.configured} configured` +
      (model.task === "keypoint_detection" ? " (KeypointHead.inference.object_score_threshold)"
        : " (Detector.inference.score_threshold)")] : null,
    model.mask_threshold !== undefined ? ["Mask threshold", String(model.mask_threshold)] : null,
    model.decoding ? ["Decoding", `${model.decoding.decoding}, ${model.decoding.frames_per_class} frame(s) per class`]
      : null,
    model.representation_size ? ["Representation", `${model.representation_size} values, L2 normalized`] : null,
    ["Loaded in", Panel.format.duration(model.load_seconds)],
  ]);
};

// Table of the most probable classes of an image, sequence or pair, with the thresholds of the evaluation
Panel.renderTopClasses = function (prediction) {
  const rows = prediction.top_classes;
  const hasThresholds = rows.some((row) => row.threshold !== null);
  const columns = [
    {title: "Class", value: (row) => row.class_name},
    {title: "Probability", value: (row) => row.probability, class: "numeric",
      render: (row) => Panel.formatInferenceRate(row.probability)},
  ];
  if (hasThresholds) {
    columns.push({title: "Threshold", value: (row) => row.threshold, class: "numeric",
      render: (row) => row.threshold === null ? "none" : Panel.formatInferenceRate(row.threshold)});
    columns.push({title: "Reached", render: (row) => row.reaches_threshold === null ? "–"
      : (row.reaches_threshold ? "yes" : "no")});
  }
  const parts = [Panel.table({columns, rows, emptyText: "No class."})];
  if (prediction.predicted_classes) {
    parts.unshift(Panel.element("div", {}, ["Classes from 50 %: ", prediction.predicted_classes.length
      ? prediction.predicted_classes.map((entry) => entry.class_name).join(", ") : "none"]));
  }
  return Panel.element("div", {}, parts);
};

// Details of the prediction of one item, by task
Panel.renderInferencePrediction = function (task, item) {
  const prediction = item.prediction;
  if (["classification", "sequence_classification", "sequence_comparison"].includes(task)) {
    return Panel.renderTopClasses(prediction);
  }
  if (["object_detection", "instance_segmentation"].includes(task)) {
    const kept = prediction.detections.filter((detection) => detection.kept);
    return Panel.element("details", {}, [
      Panel.element("summary", {}, [`${kept.length} detections drawn, ${prediction.returned_count} returned from ` +
        "the lowest score"]),
      Panel.table({columns: [
        {title: "Class", value: (row) => row.class_name},
        {title: "Score", value: (row) => row.score, class: "numeric", render: (row) => Panel.formatInferenceRate(row.score)},
        {title: "Drawn", value: (row) => row.kept ? 1 : 0, render: (row) => row.kept ? "yes" : "no"},
        {title: "Box (original pixels)", render: (row) => row.box.map((value) => Math.round(value)).join(", ")},
      ], rows: prediction.detections, emptyText: "No detection.", pageSize: 50})]);
  }
  if (task === "keypoint_detection") {
    return Panel.element("details", {}, [
      Panel.element("summary", {}, [`${prediction.kept_count} objects drawn, ${prediction.returned_count} grouped`]),
      Panel.table({columns: [
        {title: "Class", value: (row) => row.class_name},
        {title: "Score", value: (row) => row.score, class: "numeric", render: (row) => Panel.formatInferenceRate(row.score)},
        {title: "Drawn", value: (row) => row.kept ? 1 : 0, render: (row) => row.kept ? "yes" : "no"},
        {title: "Keypoints found", value: (row) => row.keypoints.length, class: "numeric",
          render: (row) => `${row.keypoints.length} of ${row.keypoint_count}`},
      ], rows: prediction.objects, emptyText: "No object.", pageSize: 50})]);
  }
  if (task === "semantic_segmentation") {
    return Panel.element("div", {}, [
      Panel.element("div", {class: "muted"}, [`Mean probability of the predicted class: ` +
        `${Panel.formatInferenceRate(prediction.mean_confidence)}`]),
      Panel.table({columns: [
        {title: "Class", value: (row) => row.class_name},
        {title: "Share of the pixels", value: (row) => row.share, class: "numeric",
          render: (row) => Panel.formatInferenceRate(row.share)},
      ], rows: prediction.class_shares, emptyText: "No class."})]);
  }
  if (task === "self_supervised") {
    return Panel.keyValues([
      ["Size", `${prediction.representation_size} values`],
      ["Norm", Panel.format.number(prediction.norm, 4)],
      ["Nearest", prediction.nearest ? `${prediction.nearest.name} (cosine ${Panel.format.number(
        prediction.nearest.cosine_similarity, 3)})` : "– (one image only)"],
      ["First values", prediction.first_values.map((value) => value.toFixed(3)).join(", ")],
    ]);
  }

  // Sequence labelling and frame selection: the class of every frame, and the chosen frames of the selector
  const parts = [];
  if (prediction.selections) {
    parts.push(Panel.table({columns: [
      {title: "Class", value: (row) => row.class_name},
      {title: "Chosen frames", render: (row) => row.frames.length ? row.frames.map((chosen) =>
        `${chosen.frame} (${Panel.formatInferenceRate(chosen.probability)}${chosen.low_confidence ? ", low confidence" : ""})`)
        .join(", ") : "none"},
    ], rows: prediction.selections}));
  }
  parts.push(Panel.element("details", {}, [Panel.element("summary", {}, [`Class of every frame (${prediction.frames.length})`]),
    Panel.table({columns: [
      {title: "Frame", value: (row) => row.frame, class: "numeric"},
      {title: "Class", value: (row) => row.class_name},
      {title: "Probability", value: (row) => row.probability, class: "numeric",
        render: (row) => Panel.formatInferenceRate(row.probability)},
    ], rows: prediction.frames, pageSize: 100})]));
  return Panel.element("div", {}, parts);
};

// Cosine similarity of the representations of every pair of images of a self-supervised result
Panel.renderSimilarityTable = function (result) {
  const names = result.items.map((item) => item.name);
  const shortName = (name) => name.length > 18 ? "…" + name.slice(-17) : name;
  return Panel.element("div", {class: "table-wrapper"}, [Panel.element("table", {class: "inference-similarity"}, [
    Panel.element("thead", {}, [Panel.element("tr", {}, [Panel.element("th", {}, ["Cosine similarity"]),
      ...names.map((name) => Panel.element("th", {title: name}, [shortName(name)]))])]),
    Panel.element("tbody", {}, result.similarity.map((row, rowIndex) => Panel.element("tr", {}, [
      Panel.element("th", {title: names[rowIndex]}, [shortName(names[rowIndex])]),
      ...row.map((value, columnIndex) => Panel.element("td", {class: "numeric",
        style: {background: rowIndex === columnIndex ? "" : `color-mix(in srgb, var(--accent) ${Math.round(
          Math.max(0, value) * 45)}%, transparent)`}}, [value.toFixed(3)]))])))])]);
};

// View of a prediction result: the threshold controls of the detection tasks (built once, so that a slider being moved
// is never replaced), and the timing summary, the similarity table of the self-supervised task and one card per image,
// sequence or pair, drawn again by update(result) after a redraw
Panel.createInferenceResultView = function (container, session, result, onRedraw) {
  const task = session.model.task;
  const parts = [];

  // Score threshold slider and class thresholds of the evaluation, redrawn by the worker when changed
  if (Panel.inferenceThresholdTasks.includes(task)) {
    const thresholds = session.model.thresholds;
    const hasClassThresholds = Panel.inferenceClassThresholdTasks.includes(task) && thresholds &&
      thresholds.class_thresholds_file;
    const valueLabel = Panel.element("span", {style: {minWidth: "48px", fontVariantNumeric: "tabular-nums"}},
      [Number(result.drawing.score_threshold).toFixed(2)]);
    const slider = Panel.element("input", {type: "range", min: session.model.score_threshold.minimum, max: 1,
      step: 0.01, value: result.drawing.score_threshold, disabled: result.drawing.use_class_thresholds,
      style: {width: "260px"}});
    const classCheckbox = hasClassThresholds ? Panel.element("input", {type: "checkbox",
      checked: result.drawing.use_class_thresholds}) : null;
    let redrawTimer = null;
    const requestRedraw = () => {
      valueLabel.textContent = Number(slider.value).toFixed(2);
      slider.disabled = classCheckbox ? classCheckbox.checked : false;
      clearTimeout(redrawTimer);
      redrawTimer = setTimeout(() => onRedraw({score_threshold: Number(slider.value),
        use_class_thresholds: classCheckbox ? classCheckbox.checked : false}), 250);
    };
    slider.addEventListener("input", requestRedraw);
    if (classCheckbox) classCheckbox.addEventListener("change", requestRedraw);
    parts.push(Panel.element("div", {class: "row", style: {marginBottom: "12px"}}, [
      Panel.element("label", {}, [task === "keypoint_detection" ? "Object score threshold " : "Score threshold "]),
      slider, valueLabel,
      classCheckbox ? Panel.element("label", {}, [classCheckbox, " class thresholds of the evaluation (" +
        `${Panel.format.percent(thresholds.target_precision, 0)} precision, the configured threshold for the ` +
        "classes that never reach it)"]) : null]));
  }
  const summaryHolder = Panel.element("div");
  const grid = Panel.element("div", {class: "inference-results" + (session.model.sequence_task ? " wide" : "")});
  container.replaceChildren(...parts, summaryHolder, grid);

  // Timing summary, similarity table and cards of a result, drawn again after every redraw
  const update = (shownResult) => {
    const items = shownResult.items;
    const imagePaths = items.map((item) => item.image_path);
    const totalMilliseconds = items.reduce((total, item) => total + item.timing.model_milliseconds, 0);
    const sampleWord = session.model.sequence_task ? (task === "sequence_comparison" ? "pair" : "sequence") : "image";
    summaryHolder.replaceChildren(Panel.element("p", {class: "muted"}, [
      `${items.length} ${sampleWord}${items.length === 1 ? "" : "s"} · model ${Panel.format.number(
        shownResult.mean_model_milliseconds, 1)} milliseconds per ${sampleWord} on average (transfers to and from ` +
      `the GPU included, one ${sampleWord} per call) · ${Panel.format.number(1000 * items.length /
        Math.max(totalMilliseconds, 1e-6), 1)} ${sampleWord === "image" ? "Images" : "Samples"} Per Second`]));

    // Similarity of the representations of every pair of images
    if (shownResult.similarity && items.length > 1) {
      summaryHolder.append(Panel.element("details", {open: items.length <= 12, style: {marginBottom: "12px"}}, [
        Panel.element("summary", {}, ["Cosine similarity of the representations"]),
        Panel.renderSimilarityTable(shownResult)]));
    }

    // One card per image, sequence or pair: its drawing, its milliseconds and its prediction
    grid.replaceChildren(...items.map((item, index) => {
      const timing = item.timing;
      return Panel.element("div", {class: "inference-result-card"}, [
        Panel.element("img", {src: Panel.fileUrl(item.image_path), alt: item.name,
          onclick: () => Panel.showImage(imagePaths, index)}),
        Panel.element("div", {class: "inference-result-title", title: item.source_paths.join("\n")}, [item.name, " ",
          item.source_paths.length === 1 ? Panel.element("a", {href: Panel.fileUrl(item.source_paths[0]),
            target: "_blank", class: "muted", style: {fontWeight: 400}}, ["original"])
            : Panel.element("span", {class: "muted", style: {fontWeight: 400}}, [`${item.frame_counts.join(" + ")} frames`])]),
        Panel.element("div", {class: "inference-result-timing"}, [
          `Model ${Panel.format.number(timing.model_milliseconds, 1)} milliseconds · preprocessing ` +
          `${Panel.format.number(timing.preprocessing_milliseconds, 1)} milliseconds · drawing ` +
          `${Panel.format.number(timing.drawing_milliseconds, 1)} milliseconds` +
          (item.original_size ? ` · ${item.original_size[0]} x ${item.original_size[1]} pixels` : "")]),
        Panel.renderInferencePrediction(task, item)]);
    }));
  };
  update(result);
  return {update};
};

// Choice of the images: uploaded from the browser, a folder of the machine, or samples of the test split; resolves
// the source of a prediction request through getSource()
Panel.inferenceSourceForm = function (session, options) {
  const model = session.model;
  const sequenceTask = model.sequence_task;
  let chosenFiles = [];
  let sourceKind = sequenceTask ? "folder" : "upload";

  // Upload: a drop zone and a file input, the files kept in the order of their names
  const fileInput = Panel.element("input", {type: "file", multiple: true, accept: "image/*", hidden: true});
  const fileSummary = Panel.element("div", {class: "muted", style: {marginTop: "6px"}});
  const setFiles = (files) => {
    chosenFiles = [...files].filter((file) => file.type.startsWith("image/") || /\.(png|jpe?g|bmp|tiff?)$/i.test(file.name))
      .sort((first, second) => first.name.localeCompare(second.name, undefined, {numeric: true}));
    const totalBytes = chosenFiles.reduce((total, file) => total + file.size, 0);
    fileSummary.textContent = chosenFiles.length ? `${chosenFiles.length} image${chosenFiles.length === 1 ? "" : "s"} ` +
      `chosen (${Panel.format.bytes(totalBytes)}): ${chosenFiles.slice(0, 6).map((file) => file.name).join(", ")}` +
      (chosenFiles.length > 6 ? ", …" : "") : "No image chosen.";
  };
  fileInput.addEventListener("change", () => setFiles(fileInput.files));
  const dropZone = Panel.element("div", {class: "inference-drop-zone", onclick: () => fileInput.click()},
    [sequenceTask ? "Drop the frames of one sequence here, or click to choose them" : "Drop images here, or click to choose them"]);
  dropZone.addEventListener("dragover", (event) => { event.preventDefault(); dropZone.classList.add("dragging"); });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragging"));
  dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
    setFiles(event.dataTransfer.files);
  });
  setFiles([]);
  const uploadPanel = Panel.element("div", {}, [dropZone, fileInput, fileSummary,
    Panel.element("p", {class: "muted"}, [sequenceTask ? (model.task === "sequence_comparison"
      ? "The frames form one pair in the order of their names: the first half is the before member, the second half the after member."
      : "The frames form one sequence in the order of their names.")
      : `At most ${model.maximum_images} images per run, ${Panel.format.bytes(Panel.inferenceMaximumUploadBytes)} in all.`])]);

  // Folder of the machine, its first images in name order, or its sequence folders
  const folderField = Panel.pathInput({mode: "folder", value: options.folder || "",
    placeholder: sequenceTask ? "Folder of frames, or folder of sequence folders" : "Folder of images"});
  const countInput = Panel.element("input", {type: "number", min: 1, max: model.maximum_images,
    value: Math.min(sequenceTask ? 2 : 16, model.maximum_images), style: {width: "72px"}});
  const subfolderCheckbox = Panel.element("input", {type: "checkbox"});
  const folderPanel = Panel.element("div", {}, [folderField,
    Panel.element("div", {class: "row", style: {marginTop: "8px"}}, [
      Panel.element("label", {}, [sequenceTask ? "At most " : "First ", countInput,
        sequenceTask ? (model.task === "sequence_comparison" ? " pairs" : " sequences") : " images (name order)"]),
      sequenceTask ? null : Panel.element("label", {}, [subfolderCheckbox, " search the subfolders"])]),
    Panel.element("p", {class: "muted"}, [sequenceTask ? (model.task === "sequence_comparison"
      ? "A folder with 'before' and 'after' subfolders is one pair, a folder of frames is split in two halves, and a " +
        "folder holding neither gives one pair per subfolder."
      : "A folder of frames is one sequence; a folder of sequence folders gives one sequence per subfolder.")
      : "The images of the folder, the first ones in the order of their names."])]);

  // Test split of the run, random samples drawn again with another seed
  const sampleCountInput = Panel.element("input", {type: "number", min: 1, max: model.maximum_images,
    value: Math.min(sequenceTask ? 2 : 8, model.maximum_images), style: {width: "72px"}});
  const seedInput = Panel.element("input", {type: "number", min: 0, value: Math.floor(Math.random() * 100000),
    style: {width: "96px"}});
  const testPanel = Panel.element("div", {}, [
    Panel.element("div", {class: "row"}, [
      Panel.element("label", {}, ["Samples ", sampleCountInput]),
      Panel.element("label", {}, ["Seed ", seedInput]),
      Panel.element("button", {class: "small", type: "button", onclick: () => {
        seedInput.value = Math.floor(Math.random() * 100000);
        options.onRun();
      }}, ["Draw other samples and run"])]),
    Panel.element("p", {class: "muted"}, ["Random samples of the test split recorded in the data.json of the run, " +
      "the same seed giving the same samples."])]);

  // Choice of the source, the panel of the chosen one shown
  const panels = {upload: uploadPanel, folder: folderPanel, test_split: testPanel};
  const choice = Panel.element("div", {class: "inference-source-choice"});
  const showSource = () => {
    for (const [kind, panel] of Object.entries(panels)) panel.hidden = kind !== sourceKind;
  };
  for (const [kind, label] of [["upload", "Upload from the browser"], ["folder", "Folder of the machine"],
    ["test_split", "Test split of the run"]]) {
    choice.append(Panel.element("label", {}, [Panel.element("input", {type: "radio", name: "inference-source",
      value: kind, checked: kind === sourceKind, onchange: () => { sourceKind = kind; showSource(); }}), " ", label]));
  }
  showSource();
  const form = Panel.element("div", {}, [choice, uploadPanel, folderPanel, testPanel]);

  // Source of the request, the uploads read as data URLs
  form.getSource = async () => {
    if (sourceKind === "upload") {
      if (!chosenFiles.length) throw new Error("Choose or drop images first.");
      const totalBytes = chosenFiles.reduce((total, file) => total + file.size, 0);
      if (totalBytes > Panel.inferenceMaximumUploadBytes) {
        throw new Error(`The images weigh ${Panel.format.bytes(totalBytes)}, more than ` +
          `${Panel.format.bytes(Panel.inferenceMaximumUploadBytes)}: use the folder source for them.`);
      }
      const files = await Promise.all(chosenFiles.map(async (file) => ({name: file.name,
        data: await Panel.readFileAsDataUrl(file)})));
      return {kind: "upload", files};
    }
    if (sourceKind === "folder") {
      if (!folderField.input.value) throw new Error("Choose a folder first.");
      return {kind: "folder", folder: folderField.input.value, maximum_count: Number(countInput.value),
        search_subfolders: subfolderCheckbox.checked};
    }
    return {kind: "test_split", count: Number(sampleCountInput.value), seed: Number(seedInput.value)};
  };
  form.describeSource = () => sourceKind === "upload" ? `${chosenFiles.length} uploaded image(s)`
    : sourceKind === "folder" ? folderField.input.value : "test split samples";
  return form;
};

// Table of the sessions with their state, memory and idle time left, and their use, stop and log
Panel.inferenceSessionsTable = function (sessions, selectedIdentifier, {onUse, onStop}) {
  return Panel.table({columns: [
    {title: "Status", value: (session) => session.status, render: (session) => Panel.element("span", {}, [
      Panel.statusBadge(session.status), session.session_identifier === selectedIdentifier ? " shown" : ""])},
    {title: "Run", value: (session) => session.run_name, class: "wrap", render: (session) => Panel.element("div", {}, [
      Panel.element("a", {href: Panel.href("run", {run: session.run_folder})}, [session.run_name]),
      session.error ? Panel.element("div", {class: "error-box", style: {marginTop: "4px"}}, [
        Panel.element("pre", {style: {whiteSpace: "pre-wrap", margin: 0}}, [session.error.message.slice(-1500)])])
        : (session.stop_reason ? Panel.element("div", {class: "muted"}, [`Stopped: ${session.stop_reason}`]) : null)])},
    {title: "Task", value: (session) => session.task || "", render: (session) => session.task
      ? Panel.element("span", {class: "task-badge", title: session.task}, [Panel.inferenceTaskCodes[session.task] || "?"])
      : "–"},
    {title: "Checkpoint", value: (session) => session.iteration, class: "numeric",
      render: (session) => session.iteration === null ? "last" : Panel.format.integer(session.iteration)},
    {title: "Weights", value: (session) => session.use_averaged_weights ? "EMA" : "trained"},
    {title: "Memory", value: (session) => session.resident_gigabytes, class: "numeric",
      render: (session) => session.resident_gigabytes === null ? "–" : Panel.format.gigabytes(session.resident_gigabytes)},
    {title: "Stops in", value: (session) => session.idle_seconds_left, class: "numeric",
      render: (session) => session.idle_seconds_left === null ? "–" : Panel.format.duration(session.idle_seconds_left)},
    {title: "", render: (session) => Panel.element("div", {class: "row"}, [
      ["ready", "busy"].includes(session.status) && session.session_identifier !== selectedIdentifier
        ? Panel.element("button", {class: "small primary", onclick: () => onUse(session)}, ["Use"]) : null,
      ["loading", "ready", "busy"].includes(session.status)
        ? Panel.actionButton("Stop", () => onStop(session), {kind: "small danger"}) : null,
      Panel.element("button", {class: "small", onclick: () => Panel.showTextFile(session.log_path)}, ["Log"])])},
  ], rows: sessions, emptyText: "No inference session yet: choose a run and start one."});
};

Panel.registerPage({
  id: "inference", section: "deploy", title: "Inference", order: 20,
  async render(container, parameters) {
    Panel.addInferenceStyle();
    const token = Panel.renderToken;
    let selectedIdentifier = parameters.session || null;
    let sessions = [];
    let shownSessionKey = null;
    let currentResult = null;
    let automaticChoiceDone = false;

    // Address of the page kept in step with the chosen run, checkpoint and session, so that a reload reopens them
    const writeAddress = (changes) => {
      const route = Panel.readRoute();
      history.replaceState(null, "", Panel.href("inference", {...route.parameters, ...changes}));
    };

    // Model card: the run, its checkpoint and weights, and the start of a session
    const runFilter = Panel.element("input", {type: "search", placeholder: "Filter runs", style: {width: "220px"}});
    const runSelect = Panel.element("select", {style: {maxWidth: "640px", minWidth: "320px"}});
    const checkpointSelect = Panel.element("select");
    const averagedCheckbox = Panel.element("input", {type: "checkbox"});
    const averagedLabel = Panel.element("label", {}, [averagedCheckbox, " averaged weights (EMA)"]);
    const runInformation = Panel.element("div", {class: "muted", style: {marginTop: "6px"}});
    let runs = [];
    const drawRunOptions = () => {
      const words = runFilter.value.toLowerCase().split(/\s+/).filter(Boolean);
      const shownRuns = runs.filter((run) => words.every((word) =>
        `${run.task_code} ${run.task} ${run.run_name} ${run.group}`.toLowerCase().includes(word)));
      const selectedRun = runSelect.value || parameters.run || "";
      runSelect.replaceChildren(Panel.element("option", {value: ""}, [`Choose a run (${shownRuns.length})`]),
        ...shownRuns.map((run) => Panel.element("option", {value: run.run_folder, selected: run.run_folder === selectedRun},
          [`${run.task_code} · ${run.run_name}${run.group ? ` (${run.group})` : ""} · ${run.checkpoint_count} checkpoints`])));
    };
    const loadRunOptions = async () => {
      checkpointSelect.replaceChildren();
      runInformation.textContent = "";
      if (!runSelect.value) return;
      writeAddress({run: runSelect.value});
      try {
        const options = await Panel.api("/api/inference/run_options", {query: {run: runSelect.value}});
        const wantedIteration = Panel.readRoute().parameters.iteration;
        checkpointSelect.replaceChildren(Panel.element("option", {value: ""}, ["last checkpoint"]),
          ...[...options.checkpoints].reverse().map((checkpoint) => Panel.element("option", {
            value: checkpoint.iteration, selected: String(checkpoint.iteration) === wantedIteration},
          [`iteration ${Panel.format.integer(checkpoint.iteration)} (${Panel.format.megabytes(checkpoint.megabytes)}, ` +
            `${Panel.format.ago(checkpoint.modified)})`])));
        averagedCheckbox.disabled = !options.averaged_weights;
        if (!options.averaged_weights) averagedCheckbox.checked = false;
        averagedLabel.title = options.averaged_weights ? "Loads the moving average of the weights stored in the checkpoint"
          : "The run keeps no moving average of its weights (Optimization.exponential_moving_average)";
        runInformation.textContent = `${options.task} · ${options.checkpoints.length} checkpoints` +
          (options.has_data_record ? "" : " · no data.json, so no test split");
      } catch (error) {
        runInformation.replaceChildren(Panel.errorBox(error));
      }
    };
    runFilter.addEventListener("input", drawRunOptions);
    runSelect.addEventListener("change", () => { writeAddress({iteration: ""}); loadRunOptions(); });
    checkpointSelect.addEventListener("change", () => writeAddress({iteration: checkpointSelect.value}));
    const startButton = Panel.actionButton("Start a session", async () => {
      if (!runSelect.value) throw new Error("Choose a run first.");
      const session = await Panel.api("/api/inference/start", {body: {run: runSelect.value,
        iteration: checkpointSelect.value === "" ? null : Number(checkpointSelect.value),
        use_averaged_weights: averagedCheckbox.checked}});
      selectedIdentifier = session.session_identifier;
      writeAddress({session: selectedIdentifier});
      Panel.toast(session.reused ? "The session of this checkpoint is already running: shown below."
        : "Session started: the model is loading.");
      await refreshSessions();
    }, {kind: "primary"});

    // Sessions card, polled every three seconds
    const sessionsHolder = Panel.element("div", {}, [Panel.loading()]);
    const workHolder = Panel.element("div");
    const refreshSessions = async () => {
      let answer;
      try {
        answer = await Panel.api("/api/inference/sessions");
      } catch (error) {
        sessionsHolder.replaceChildren(Panel.errorBox(error));
        return;
      }
      if (!Panel.isCurrentRender(token)) return;
      sessions = answer.sessions;

      // Without a chosen session, the first read shows the live session of the run of the address, or the newest
      // live session when the address names no run
      if (!selectedIdentifier && !automaticChoiceDone) {
        automaticChoiceDone = true;
        const liveSessions = sessions.filter((session) => ["loading", "ready", "busy"].includes(session.status));
        const matchingSession = parameters.run ? liveSessions.find((session) => session.run_folder === parameters.run &&
          (!parameters.iteration || String(session.iteration) === parameters.iteration)) : liveSessions[0];
        if (matchingSession) {
          selectedIdentifier = matchingSession.session_identifier;
          writeAddress({session: selectedIdentifier});
        }
      }
      sessionsHolder.replaceChildren(Panel.inferenceSessionsTable(sessions, selectedIdentifier, {
        onUse: (session) => {
          selectedIdentifier = session.session_identifier;
          writeAddress({session: selectedIdentifier});
          refreshSessions();
        },
        onStop: async (session) => {
          await Panel.api("/api/inference/stop", {body: {session: session.session_identifier}});
          Panel.toast("Session stopped.");
          await refreshSessions();
        }}));
      drawWork();
    };

    // Work area of the chosen session: its model, the choice of the images and the results, drawn again only when
    // the session changes state
    const drawWork = () => {
      const session = sessions.find((entry) => entry.session_identifier === selectedIdentifier);
      const sessionKey = session ? `${session.session_identifier}:${["ready", "busy"].includes(session.status)
        ? "live" : session.status}` : "none";
      if (sessionKey === shownSessionKey) return;
      shownSessionKey = sessionKey;
      currentResult = null;
      if (!session) {
        workHolder.replaceChildren();
        return;
      }
      if (session.status === "loading") {
        workHolder.replaceChildren(Panel.card("Inference", [Panel.loading(
          `Loading the model of ${session.run_name} on the GPU…`)]));
        return;
      }
      if (!["ready", "busy"].includes(session.status)) {
        workHolder.replaceChildren(Panel.card("Inference", [Panel.element("p", {class: "muted"}, [
          `The session is ${session.status}${session.stop_reason ? `: ${session.stop_reason}` : ""}. Start it again ` +
          "from the model card."])]));
        return;
      }
      const resultHolder = Panel.element("div", {}, [Panel.element("p", {class: "muted"},
        ["Choose the images and run the model: every image comes back drawn with its prediction."])]);
      const statusLine = Panel.element("span", {class: "muted"});
      let resultView = null;
      let redrawCounter = 0;

      // Redraw of the shown result at other settings, an answer arriving after a newer request being dropped
      const redraw = async (drawing) => {
        if (!currentResult) return;
        redrawCounter += 1;
        const redrawNumber = redrawCounter;
        try {
          const result = await Panel.api("/api/inference/redraw", {body: {session: session.session_identifier,
            result: currentResult.result_identifier, drawing}});
          if (!Panel.isCurrentRender(token) || redrawNumber !== redrawCounter) return;
          currentResult = result;
          resultView.update(result);
        } catch (error) {
          Panel.toast(error.message, "error");
        }
      };
      const sourceForm = Panel.inferenceSourceForm(session, {folder: parameters.folder, onRun: () => runButton.click()});
      const runButton = Panel.actionButton("Run the model", async () => {
        const source = await sourceForm.getSource();
        statusLine.textContent = `Running the model on ${sourceForm.describeSource()}…`;
        const started = performance.now();
        try {
          const thresholds = session.model.thresholds;
          const drawing = currentResult ? currentResult.drawing : {score_threshold: null,
            use_class_thresholds: Boolean(Panel.inferenceClassThresholdTasks.includes(session.model.task) &&
              thresholds && thresholds.class_thresholds_file)};
          const result = await Panel.api("/api/inference/predict", {body: {session: session.session_identifier,
            source, drawing}});
          if (!Panel.isCurrentRender(token)) return;
          currentResult = result;
          statusLine.textContent = `Answered in ${Panel.format.number((performance.now() - started) / 1000, 2)} seconds.`;
          resultView = Panel.createInferenceResultView(resultHolder, session, result, redraw);
        } catch (error) {
          statusLine.textContent = "";
          resultHolder.replaceChildren(Panel.errorBox(error));
        }
      }, {kind: "primary"});
      workHolder.replaceChildren(
        Panel.card("Model of the session", [Panel.describeInferenceModel(session)]),
        Panel.card("Images", [sourceForm, Panel.element("div", {class: "row", style: {marginTop: "10px"}},
          [runButton, statusLine])]),
        Panel.card("Predictions", [resultHolder]));
    };

    container.append(
      Panel.card("Model", [
        Panel.element("div", {class: "row"}, [runFilter, runSelect]),
        Panel.element("div", {class: "row", style: {marginTop: "8px"}}, [
          Panel.element("label", {}, ["Checkpoint ", checkpointSelect]), averagedLabel, startButton]),
        runInformation,
        Panel.element("p", {class: "muted"}, ["A session loads the model once on the GPU and answers the images " +
          "sent to it; it stops after fifteen minutes without request, when stopped here, or when the panel stops."])]),
      Panel.card("Sessions", [sessionsHolder]),
      workHolder);

    // Sessions followed, then the runs with a checkpoint listed (a first search of the folders takes a few seconds),
    // the run of the address chosen
    Panel.every(3000, refreshSessions);
    runSelect.replaceChildren(Panel.element("option", {value: ""}, ["Searching the experiments folders…"]));
    try {
      const answer = await Panel.api("/api/runs/list");
      if (!Panel.isCurrentRender(token)) return;
      runs = answer.runs.filter((run) => run.checkpoint_count > 0);
      drawRunOptions();
      if (parameters.run) {
        if (!runs.some((run) => run.run_folder === parameters.run)) {
          runInformation.replaceChildren(Panel.errorBox(new Error(`The run ${parameters.run} is not in the runs ` +
            "list or has no checkpoint.")));
        } else {
          await loadRunOptions();
        }
      }
    } catch (error) {
      runInformation.replaceChildren(Panel.errorBox(error));
    }
  },
});
