/*
Page of one run of the control panel ('#/run?run=<folder>'): its summary and progress (speed, time left), classes and
checkpoints; its curves (training and validation losses, test metrics of the trained and averaged weights, per-class
curves, speed); its evaluations (summary of every checkpoint, then the tables, reports and figures of one); its images
by folder and the progression of the evaluation samples over the checkpoints; its configuration and the configurations
archived at its resumptions; its note and star; and the actions on it (TensorBoard, MLflow, temperature explorer,
resume, evaluation, export, inference, comparison).
*/
"use strict";

// Prefix groups of the test curves holding more curves than this are per-class curves, shown as a table
Panel.perClassGroupSize = 8;

// Curves of a run grouped for the charts: the training curves with their validation curve, the global test curves
// with their averaged weights curve, and the groups of per-class test curves
Panel.groupRunCurves = function (tags) {
  const prefixCounts = {};
  for (const tag of tags.Test || []) {
    if (tag.includes("/")) prefixCounts[tag.split("/")[0]] = (prefixCounts[tag.split("/")[0]] || 0) + 1;
  }
  const isPerClass = (tag) => tag.includes("/") && prefixCounts[tag.split("/")[0]] > Panel.perClassGroupSize;
  return {
    training: (tags.Train || []).concat((tags.Validation || []).filter((tag) => !(tags.Train || []).includes(tag))),
    test: (tags.Test || []).filter((tag) => !isPerClass(tag)),
    perClassGroups: Object.keys(prefixCounts).filter((prefix) => prefixCounts[prefix] > Panel.perClassGroupSize).sort(),
  };
};

// Viewer started for a run (TensorBoard, MLflow, temperature explorer), opened once its port answers, with the tunnel
// command when the panel is reached through a tunnel
Panel.openService = async function (startRoute, body) {
  const service = await Panel.api(startRoute, {body});
  Panel.toast(`${service.title} ${service.reused ? "already running" : "starting"} on port ${service.port}.`);
  for (let attempt = 0; attempt < 60; attempt += 1) {
    const status = await Panel.api("/api/services/status", {query: {port: service.port}});
    if (status.listening) break;
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
  const address = `http://${location.hostname}:${service.port}${service.path || "/"}`;
  window.open(address, "_blank");
  if (["localhost", "127.0.0.1"].includes(location.hostname)) {
    Panel.toast(`Opened ${address}. If the panel is reached through an SSH tunnel, forward port ${service.port} too ` +
      "(the Services page gives the command).");
  }
  return service;
};

// Actions on a run, above its tabs
Panel.runActions = function (overview) {
  const run = overview.summary.run_folder;
  const lastCheckpoint = overview.summary.last_checkpoint;
  const nextSteps = [
    Panel.element("a", {class: "button primary", href: Panel.href("tools", {module: "scripts.evaluation.evaluate_checkpoint",
      experiment_folder: run, iteration: lastCheckpoint}), title: "Score a checkpoint on a split"},
      [Panel.icon("clipboard-check"), "Evaluate"]),
    Panel.element("a", {class: "button", href: Panel.href("inference", {run, iteration: lastCheckpoint}),
      title: "Run a checkpoint on images and see its predictions"}, [Panel.icon("scan-eye"), "Try on images"]),
    Panel.element("a", {class: "button", href: Panel.href("tools", {module: "vision_training.deployment.export_model",
      experiment_folder: run, iteration: lastCheckpoint}), title: "Export a checkpoint for serving"},
      [Panel.icon("package"), "Export"]),
    Panel.actionButton("Resume training", async () => {
      const launch = await Panel.api("/api/configurations/describe_run", {query: {run}});
      if (!await Panel.confirm("Resume the training", `Launch the training of ${overview.summary.run_name} again ` +
        `from its saved configuration? It resumes from checkpoint ${launch.last_checkpoint ?? "none"} up to ` +
        `${Panel.format.iterations(launch.number_iterations)} iterations.`, "Resume", "primary")) return;
      const answer = await Panel.api("/api/configurations/resume_run", {body: {run}});
      Panel.showJob(answer.job);
    }, {icon: "play", title: "Train again from the last checkpoint with the saved configuration"}),
  ];
  const viewers = [
    Panel.actionButton("TensorBoard", () => Panel.openService("/api/services/start",
      {service: "tensorboard", options: {runs: [run]}}), {icon: "chart-line", kind: "ghost"}),
    overview.summary.mlflow ? Panel.actionButton("MLflow", () => Panel.openService("/api/services/open_run_tracking",
      {run}), {icon: "external-link", kind: "ghost"}) : null,
    overview.summary.task === "classification" ? Panel.actionButton("Temperature explorer", () =>
      Panel.openService("/api/services/start", {service: "temperature_explorer", options: {}}),
    {icon: "thermometer", kind: "ghost"}) : null,
    Panel.element("a", {class: "button ghost", href: Panel.href("serving", {run})}, [Panel.icon("server"),
      "Exports and serving"]),
    Panel.element("a", {class: "button ghost", href: Panel.href("export-sizes", {path: overview.configuration_path})},
      [Panel.icon("ruler"), "Export sizes"]),
  ];
  const utilities = [
    Panel.element("button", {class: "ghost", title: "Add the run to the comparison page", onclick: () => {
      Panel.writeComparedRuns([...Panel.readComparedRuns(), run]);
      Panel.toast("Added to the comparison.", "success");
    }}, [Panel.icon("git-compare"), "Compare"]),
    Panel.copyButton(run, {label: "Copy path", className: "ghost"}),
  ];
  return Panel.element("div", {class: "row", style: {marginBottom: "16px"}}, [...nextSteps,
    Panel.element("span", {class: "toolbar-divider"}), ...viewers, Panel.element("span", {class: "toolbar-divider"}),
    ...utilities]);
};

// Overview tab: tiles, progress, classes, checkpoints, files and jobs of the run
Panel.renderRunOverview = async function (panel, overview) {
  const summary = overview.summary, progress = overview.progress;
  const run = summary.run_folder;
  const tiles = Panel.element("div", {class: "metric-tiles"}, [
    Panel.dashboardTile("Task", summary.task_code, summary.task.replace(/_/g, " "), {icon: "layers"}),
    Panel.dashboardTile(`Best ${summary.headline.metric || "test metric"}`,
      Panel.formatHeadline(summary.headline.metric, summary.headline.best_value),
      summary.headline.best_iteration !== null ? `iteration ${Panel.format.integer(summary.headline.best_iteration)}` : "",
      {icon: "star", fraction: Panel.isPercentCurve(summary.headline.metric || "") ? summary.headline.best_value : null}),
    Panel.dashboardTile("Last evaluation", Panel.formatHeadline(summary.headline.metric, summary.headline.last_value),
      summary.headline.last_iteration !== null ? `iteration ${Panel.format.integer(summary.headline.last_iteration)}` : "",
      {icon: "clipboard-check"}),
    Panel.dashboardTile("Iterations", Panel.format.integer(progress.last_iteration),
      `of ${Panel.format.iterations(summary.number_iterations)}`, {icon: "history", fraction: summary.number_iterations
        < 1e9 ? progress.last_iteration / summary.number_iterations : null}),
    Panel.dashboardTile("Speed", progress.iterations_per_second ? `${Panel.format.number(progress.iterations_per_second, 2)}`
      : "–", "iterations per second", {icon: "zap"}),
    Panel.dashboardTile("Time left", Panel.format.duration(progress.seconds_left),
      summary.active ? "training active" : `last activity ${Panel.format.ago(summary.last_activity)}`, {icon: "timer"}),
    Panel.dashboardTile("Checkpoints", String(overview.checkpoints.length),
      summary.last_checkpoint !== null ? `last ${Panel.format.integer(summary.last_checkpoint)}` : "", {icon: "save"}),
  ]);
  const sizeHolder = Panel.element("span", {}, [Panel.actionButton("Measure", async () => {
    const size = await Panel.api("/api/run/size", {query: {run}});
    sizeHolder.replaceChildren(`${Panel.format.megabytes(size.total_megabytes)} (` +
      size.parts.slice(0, 4).map((part) => `${part.name} ${Panel.format.megabytes(part.megabytes)}`).join(", ") + ")");
  }, {kind: "small"})]);
  panel.append(tiles,
    progress.fraction_done !== null ? Panel.element("div", {style: {margin: "12px 0"}},
      [Panel.progressBar(progress.fraction_done)]) : null,
    Panel.card("Run", [Panel.keyValues([
      ["Folder", run], ["Created", summary.created], ["Last activity", Panel.format.date(summary.last_activity)],
      ["Disk space", sizeHolder],
      summary.mlflow ? ["MLflow", `${summary.mlflow.tracking_uri} · run ${summary.mlflow.run_id}`] : null,
      ["Configuration", Panel.element("a", {href: Panel.href("configurations", {path: overview.configuration_path})},
        [overview.configuration_path])],
    ])]));

  // Classes of the data record with their images per split
  if (overview.data_record?.classes) {
    const splits = [...new Set(overview.data_record.classes.flatMap((item) => Object.keys(item.images || {})))];
    panel.append(Panel.card(`Classes (${overview.data_record.classes.length})`, [Panel.table({
      columns: [{title: "Index", value: (item) => item.class_index, class: "numeric"},
        {title: "Class", value: (item) => item.class_name},
        ...splits.map((split) => ({title: split, value: (item) => item.images?.[split] ?? null, class: "numeric",
          render: (item) => Panel.format.integer(item.images?.[split])}))],
      rows: overview.data_record.classes, filterPlaceholder: "Filter classes", pageSize: 50})]));
  }

  // Checkpoints with the actions on each
  panel.append(Panel.card("Checkpoints", [Panel.table({
    columns: [{title: "Iteration", value: (checkpoint) => checkpoint.iteration, class: "numeric",
      render: (checkpoint) => Panel.format.integer(checkpoint.iteration)},
      {title: "Size", value: (checkpoint) => checkpoint.megabytes, class: "numeric",
        render: (checkpoint) => Panel.format.megabytes(checkpoint.megabytes)},
      {title: "Saved", value: (checkpoint) => checkpoint.modified, render: (checkpoint) => Panel.format.date(checkpoint.modified)},
      {title: "", render: (checkpoint) => Panel.element("div", {class: "row"}, [
        Panel.element("a", {class: "button small", href: Panel.href("tools", {module: "scripts.evaluation.evaluate_checkpoint",
          experiment_folder: run, iteration: checkpoint.iteration})}, ["Evaluate"]),
        Panel.element("a", {class: "button small", href: Panel.href("tools", {module: "vision_training.deployment.export_model",
          experiment_folder: run, iteration: checkpoint.iteration})}, ["Export"]),
        Panel.element("a", {class: "button small", href: Panel.href("inference", {run, iteration: checkpoint.iteration})},
          ["Inference"])])}],
    rows: [...overview.checkpoints].reverse(), emptyText: "No checkpoint saved yet.", pageSize: 30})]));

  // Reports, exports and jobs of the run
  const files = overview.files;
  panel.append(Panel.card("Files", [
    files.reports.length ? Panel.element("div", {class: "row"}, files.reports.map((file) => file.name.endsWith(".png")
      ? Panel.element("button", {class: "small", onclick: () => Panel.showImage([file.path], 0)}, [file.name])
      : Panel.element("button", {class: "small", onclick: () => Panel.showTextFile(file.path)}, [file.name]))) : null,
    files.exports.length ? Panel.element("div", {}, [Panel.element("h3", {style: {margin: "10px 0 4px"}}, ["Exports"]),
      Panel.element("ul", {}, files.exports.map((item) => Panel.element("li", {}, [item.name,
        Panel.element("span", {class: "muted"}, [` · ${Panel.format.date(item.modified)}`])])))]) : null,
  ]));
  const jobs = (await Panel.api("/api/jobs/list")).jobs.filter((job) => job.related?.run_folder === run ||
    job.related?.configuration_path?.startsWith(run));
  if (jobs.length) panel.append(Panel.card("Jobs of this run", [Panel.jobsTable(jobs)]));
};

// Speed curve of a run from the wall times of its training loss, in iterations per second
Panel.speedCurve = function (curve) {
  const steps = [], values = [];
  for (let index = 1; index < curve.steps.length; index += 1) {
    const seconds = curve.wall_times[index] - curve.wall_times[index - 1];
    if (seconds > 0 && seconds < 3600) {
      steps.push(curve.steps[index]);
      values.push((curve.steps[index] - curve.steps[index - 1]) / seconds);
    }
  }
  return {steps, values};
};

// Curves tab: the charts of the training, validation and test curves, refreshed while the run is active
Panel.renderRunCurves = async function (panel, overview) {
  const run = overview.summary.run_folder;
  const tags = (await Panel.api("/api/run/scalars", {query: {run}})).tags;
  const groups = Panel.groupRunCurves(tags);
  const settings = {smoothing: 0.6, logarithmicLosses: false, ignoreOutliers: true};
  const trainingCharts = Panel.element("div", {class: "charts"});
  const testCharts = Panel.element("div", {class: "charts"});
  const perClass = Panel.element("div");
  const drawTraining = async () => {
    const requests = [];
    for (const tag of groups.training) {
      if ((tags.Train || []).includes(tag)) requests.push({run, folder: "Train", tag});
      if ((tags.Validation || []).includes(tag)) requests.push({run, folder: "Validation", tag});
    }
    const curves = (await Panel.api("/api/run/curves", {body: {curves: requests}})).curves;
    const charts = groups.training.map((tag) => Panel.lineChart({title: tag,
      series: curves.filter((curve) => curve.tag === tag).map((curve) => ({name: curve.folder, steps: curve.steps,
        values: curve.values})),
      smoothing: settings.smoothing, logarithmic: settings.logarithmicLosses && /Loss/.test(tag),
      percent: Panel.isPercentCurve(tag), ignoreOutliers: settings.ignoreOutliers, syncGroup: "run-training"}));
    const loss = curves.find((curve) => curve.folder === "Train" && curve.tag === "Total Loss");
    if (loss) {
      const speed = Panel.speedCurve(loss);
      charts.push(Panel.lineChart({title: "Speed (iterations per second)", series: [{name: "speed", ...speed}],
        smoothing: settings.smoothing, ignoreOutliers: settings.ignoreOutliers, syncGroup: "run-training"}));
    }
    trainingCharts.replaceChildren(...charts);
  };
  const drawTest = async () => {
    const requests = [];
    for (const tag of groups.test) {
      requests.push({run, folder: "Test", tag});
      if ((tags.Test_EMA || []).includes(tag)) requests.push({run, folder: "Test_EMA", tag});
    }
    const curves = requests.length ? (await Panel.api("/api/run/curves", {body: {curves: requests}})).curves : [];
    testCharts.replaceChildren(...groups.test.map((tag) => Panel.lineChart({title: tag,
      series: curves.filter((curve) => curve.tag === tag).map((curve) => ({
        name: curve.folder === "Test" ? "trained weights" : "averaged weights", steps: curve.steps,
        values: curve.values})), percent: Panel.isPercentCurve(tag), height: 200, syncGroup: "run-test"})));
    if (!groups.test.length) testCharts.replaceChildren(Panel.element("p", {class: "muted"}, ["No test evaluation yet."]));
  };
  const groupSelect = Panel.element("select", {onchange: () => drawPerClass()},
    groups.perClassGroups.map((group) => Panel.element("option", {value: group}, [group])));
  const drawPerClass = async () => {
    const group = groupSelect.value;
    if (!group) return;
    const groupTags = (tags.Test || []).filter((tag) => tag.startsWith(group + "/"));
    if (groupTags.length > 400) {
      perClass.replaceChildren(Panel.element("p", {class: "muted"}, [`${groupTags.length} classes: too many to chart; ` +
        "see the class metrics tables of the Evaluations tab."]));
      return;
    }
    const curves = (await Panel.api("/api/run/curves", {body: {curves: groupTags.map((tag) =>
      ({run, folder: "Test", tag}))}})).curves;
    const rows = curves.map((curve) => ({name: curve.tag.slice(group.length + 1), last: curve.values.at(-1) ?? null,
      best: curve.values.length ? Math.max(...curve.values) : null, curve}));
    const chartHolder = Panel.element("div", {class: "charts"});
    const selected = new Set(rows.slice().sort((first, second) => (first.last ?? 1) - (second.last ?? 1)).slice(0, 6)
      .map((row) => row.name));
    const drawChart = () => chartHolder.replaceChildren(Panel.lineChart({title: `${group}: chosen classes`,
      series: rows.filter((row) => selected.has(row.name)).map((row) => ({name: row.name, steps: row.curve.steps,
        values: row.curve.values})), percent: Panel.isPercentCurve(group), height: 260}));
    drawChart();
    perClass.replaceChildren(chartHolder, Panel.table({columns: [
      {title: "Chart", render: (row) => Panel.element("input", {type: "checkbox", checked: selected.has(row.name),
        onchange: (event) => { if (event.target.checked) selected.add(row.name); else selected.delete(row.name);
          drawChart(); }})},
      {title: "Class", value: (row) => row.name},
      {title: "Last", value: (row) => row.last, class: "numeric", render: (row) => Panel.formatHeadline(group, row.last)},
      {title: "Best", value: (row) => row.best, class: "numeric", render: (row) => Panel.formatHeadline(group, row.best)}],
    rows, filterPlaceholder: "Filter classes", initialSort: {column: 2, descending: false}, pageSize: 50}));
  };
  const controls = Panel.element("div", {class: "chart-controls"}, [
    Panel.element("label", {}, ["Smoothing ", Panel.element("input", {type: "range", min: 0, max: 0.99, step: 0.01,
      value: settings.smoothing, onchange: (event) => { settings.smoothing = Number(event.target.value); drawTraining(); }})]),
    Panel.element("label", {}, [Panel.element("input", {type: "checkbox", onchange: (event) => {
      settings.logarithmicLosses = event.target.checked; drawTraining(); }}), " logarithmic losses"]),
    Panel.element("label", {title: "Scale the charts on the 2nd to 98th percentiles of their points, so that the " +
      "spike of the first iterations no longer flattens the curve"}, [Panel.element("input", {type: "checkbox",
      checked: settings.ignoreOutliers, onchange: (event) => { settings.ignoreOutliers = event.target.checked;
        drawTraining(); }}), " ignore outliers in the scale"]),
    overview.summary.active ? Panel.element("span", {class: "muted"}, ["refreshed every 30 seconds while active"]) : null,
  ]);
  panel.append(controls, Panel.element("h3", {style: {margin: "4px 0 8px"}}, ["Training and validation"]), trainingCharts,
    Panel.element("h3", {style: {margin: "18px 0 8px"}}, ["Test evaluations"]), testCharts,
    groups.perClassGroups.length ? Panel.element("div", {}, [Panel.element("h3", {style: {margin: "18px 0 8px"}},
      ["Per-class test curves ", groupSelect]), perClass]) : null);
  await Promise.all([drawTraining(), drawTest(), drawPerClass()]);
  if (overview.summary.active) {
    Panel.every(30000, () => { if (document.body.contains(panel) && !panel.hidden) { drawTraining(); drawTest(); } },
      false);
  }
};

// Evaluations tab: the summary of every evaluation folder, then the content of one evaluated iteration
Panel.renderRunEvaluations = async function (panel, overview) {
  const run = overview.summary.run_folder;
  if (!overview.evaluations.length) {
    panel.append(Panel.element("p", {class: "muted"}, ["No evaluation yet."]));
    return;
  }
  const detail = Panel.element("div");
  const showIteration = async (folder) => {
    detail.replaceChildren(Panel.loading());
    const content = await Panel.api("/api/run/evaluation_iteration", {query: {run, folder}});
    const relative = folder;
    const explorerHolder = Panel.element("div");
    Panel.renderEvaluationExplorer(explorerHolder, run, folder).catch((error) =>
      explorerHolder.replaceChildren(Panel.errorBox(error)));
    detail.replaceChildren(explorerHolder, Panel.card(relative, [
      Panel.element("div", {class: "row"}, [
        ...content.texts.map((text) => Panel.element("button", {class: "small", onclick: () => Panel.showTextFile(text.path)},
          [text.name])),
        ...content.image_folders.map((item) => Panel.element("a", {class: "button small",
          href: Panel.href("run", {run, tab: "images", group: item.folder})}, [`${item.folder.split("/").pop()} ` +
          `(${item.count} images)`])),
      ]),
      content.figures.length ? Panel.element("div", {style: {marginTop: "12px"}}, [Panel.gallery(content.figures,
        {size: 300})]) : null,
      ...content.tables.map((table) => Panel.element("div", {style: {marginTop: "14px"}}, [
        Panel.element("h3", {}, [`${table.name} (${table.row_count} rows)`]),
        Panel.table({columns: table.columns.map((column, index) => ({title: column,
          value: (row) => Number.isFinite(Number(row[index])) && row[index] !== "" ? Number(row[index]) : row[index],
          render: (row) => Number.isFinite(Number(row[index])) && row[index] !== "" && !Number.isInteger(Number(row[index]))
            ? Panel.format.number(Number(row[index]), 4) : row[index]})),
        rows: table.rows, filterPlaceholder: "Filter rows", pageSize: 40})])),
    ]));
  };
  for (const evaluation of overview.evaluations) {
    const summaryHolder = Panel.element("div");
    // One evaluated iteration opened from a dropdown, newest first, with the weights evaluated beside it
    const iterations = evaluation.iterations.slice().reverse();
    const iterationSelect = Panel.element("select", {}, iterations.map((item) => Panel.element("option",
      {value: item.iteration}, [`Iteration ${Panel.format.integer(item.iteration)}`])));
    const weightsChoice = Panel.element("select", {}, [Panel.element("option", {value: ""}, ["trained weights"]),
      Panel.element("option", {value: "EMA"}, ["averaged weights (EMA)"])]);
    const drawWeightsChoice = () => {
      const item = iterations.find((entry) => String(entry.iteration) === iterationSelect.value);
      weightsChoice.disabled = !item?.has_averaged_weights;
      if (weightsChoice.disabled) weightsChoice.value = "";
    };
    iterationSelect.addEventListener("change", drawWeightsChoice);
    drawWeightsChoice();
    const iterationPicker = Panel.element("div", {class: "row", style: {marginTop: "14px"}}, [
      Panel.element("span", {class: "muted"}, ["Open the files of"]), iterationSelect, weightsChoice,
      Panel.element("button", {onclick: () => showIteration(`${evaluation.name}/Iteration_${iterationSelect.value}` +
        (weightsChoice.value ? "/EMA" : ""))}, [Panel.icon("folder-open"), "Open"])]);
    panel.append(Panel.card(`${evaluation.name} · ${evaluation.iterations.length} evaluated iterations`,
      [summaryHolder, iterations.length ? iterationPicker : null], [], {icon: "clipboard-check"}));
    if (evaluation.summary_path) {
      const summary = await Panel.api("/api/run/evaluation_summary", {query: {run, evaluation: evaluation.name}});
      const perClassPrefixes = Panel.groupRunCurves({Test: summary.columns.map((column) => column.replace(/^ema_/, ""))})
        .perClassGroups;
      const globalColumns = summary.columns.filter((column) => column !== "iteration" && !(column.includes("/") &&
        perClassPrefixes.includes(column.replace(/^ema_/, "").split("/")[0])));
      const trainedColumns = globalColumns.filter((column) => !column.startsWith("ema_"));
      const charts = Panel.element("div", {class: "charts"}, trainedColumns.slice(0, 8).map((column) => Panel.lineChart({
        title: column, percent: Panel.isPercentCurve(column), height: 180, series: [
          {name: "trained weights", steps: summary.rows.map((row) => Number(row.iteration)),
            values: summary.rows.map((row) => Number(row[column]))},
          ...(summary.columns.includes(`ema_${column}`) ? [{name: "averaged weights",
            steps: summary.rows.filter((row) => row[`ema_${column}`] !== "").map((row) => Number(row.iteration)),
            values: summary.rows.filter((row) => row[`ema_${column}`] !== "").map((row) => Number(row[`ema_${column}`]))}]
            : [])].map((series) => ({...series, steps: series.steps.filter((_, index) => Number.isFinite(series.values[index])),
            values: series.values.filter(Number.isFinite)}))})));
      summaryHolder.append(charts, Panel.element("details", {style: {marginTop: "8px"}}, [
        Panel.element("summary", {}, ["Summary table"]), Panel.table({columns: ["iteration", ...globalColumns].map((column) => ({
          title: column, value: (row) => row[column] === "" ? null : Number(row[column]), class: "numeric",
          render: (row) => row[column] === "" ? "–" : column === "iteration" ? Panel.format.integer(Number(row[column]))
            : Panel.formatHeadline(column.replace(/^ema_/, ""), Number(row[column]))})),
        rows: summary.rows, initialSort: {column: 0, descending: true}})]));
    }
  }
  panel.append(detail);
};

// Images tab: the image groups of the run, a paged gallery of one, and the progression of one evaluation sample
Panel.renderRunImages = async function (panel, overview, parameters) {
  const run = overview.summary.run_folder;
  const groups = (await Panel.api("/api/run/image_groups", {query: {run}})).groups;
  const galleryHolder = Panel.element("div");
  const showGroup = async (group, offset = 0) => {
    const page = await Panel.api("/api/run/image_group", {query: {run, group, offset, limit: 60}});
    const gallery = Panel.gallery(page.images, {size: 200});
    galleryHolder.replaceChildren(Panel.element("div", {class: "row", style: {marginBottom: "8px"}}, [
      Panel.element("strong", {}, [group]), Panel.element("span", {class: "muted"},
        [` ${offset + 1}-${Math.min(offset + 60, page.count)} of ${page.count}`]),
      offset > 0 ? Panel.element("button", {class: "small", onclick: () => showGroup(group, offset - 60)}, ["Previous"]) : null,
      offset + 60 < page.count ? Panel.element("button", {class: "small", onclick: () => showGroup(group, offset + 60)},
        ["Next"]) : null, Panel.element("span", {class: "spacer"}), Panel.thumbnailSizeSlider(gallery)]), gallery);
  };
  const groupList = Panel.table({columns: [
    {title: "Folder", value: (group) => group.group, class: "wrap"},
    {title: "Images", value: (group) => group.count, class: "numeric"}],
  rows: groups, onRowClick: (group) => showGroup(group.group), filterPlaceholder: "Filter folders", pageSize: 100,
  emptyText: "No image in the run folder."});

  // Progression of one sample over the evaluated iterations
  const progressionHolder = Panel.element("div");
  const evaluationSelect = Panel.element("select", {}, overview.evaluations.map((evaluation) =>
    Panel.element("option", {value: evaluation.name}, [evaluation.name])));
  const weightsSelect = Panel.element("select", {}, [Panel.element("option", {value: "trained"}, ["trained weights"]),
    Panel.element("option", {value: "ema"}, ["averaged weights"])]);
  const sampleSelect = Panel.element("select");
  let progression = null;
  const drawProgression = () => {
    const sample = sampleSelect.value;
    if (!progression || !sample) { progressionHolder.replaceChildren(); return; }
    const paths = progression.iterations.filter((iteration) => progression.images[sample]?.[iteration])
      .map((iteration) => ({iteration, path: progression.images[sample][iteration]}));
    progressionHolder.replaceChildren(Panel.element("div", {class: "progression-strip"}, paths.map((item, index) =>
      Panel.element("figure", {}, [Panel.element("img", {src: Panel.fileUrl(item.path), loading: "lazy",
        onclick: () => Panel.showImage(paths.map((entry) => entry.path), index)}),
        Panel.element("figcaption", {}, [`iteration ${Panel.format.integer(item.iteration)}`])]))));
  };
  const loadProgression = async () => {
    if (!evaluationSelect.value) return;
    progression = await Panel.api("/api/run/sample_progression", {query: {run, evaluation: evaluationSelect.value,
      weights: weightsSelect.value}});
    sampleSelect.replaceChildren(...progression.sample_names.map((name) => Panel.element("option", {value: name}, [name])));
    drawProgression();
  };
  evaluationSelect.addEventListener("change", loadProgression);
  weightsSelect.addEventListener("change", loadProgression);
  sampleSelect.addEventListener("change", drawProgression);
  panel.append(
    overview.evaluations.length ? Panel.card("Evaluation samples over the checkpoints", [
      Panel.element("div", {class: "row", style: {marginBottom: "8px"}}, [evaluationSelect, weightsSelect, sampleSelect]),
      progressionHolder]) : null,
    Panel.element("div", {class: "columns"}, [Panel.element("div", {class: "column-side"}, [groupList]),
      Panel.element("div", {class: "column-main"}, [galleryHolder])]));
  if (parameters.group) showGroup(parameters.group);
  else if (groups.length) showGroup(groups[0].group);
  await loadProgression();
};

// Configuration tab: the settings of the run, and the differences with its archived configurations or a launch file
Panel.renderRunConfiguration = async function (panel, overview) {
  const configuration = await Panel.api("/api/configurations/read", {query: {path: overview.configuration_path}});
  const differences = Panel.element("div");
  const compare = async (otherPath) => {
    const answer = await Panel.api("/api/configurations/compare", {query: {first: otherPath,
      second: overview.configuration_path}});
    differences.replaceChildren(Panel.element("p", {class: "muted"}, [`${otherPath} → the run configuration`]),
      Panel.table({columns: [{title: "Setting", value: (change) => change.key},
        {title: "Other file", value: (change) => change.first, class: "wrap"},
        {title: "Run configuration", value: (change) => change.second, class: "wrap"}],
      rows: answer.changes, emptyText: "The two configurations hold the same settings."}));
  };
  const launchFileField = Panel.pathInput({mode: "file", extensions: ".yaml,.yml", placeholder: "A launch file to compare"});
  panel.append(Panel.card("Compare", [
    overview.files.archived_configurations.length ? Panel.element("div", {class: "row"}, [Panel.element("span",
      {class: "muted"}, ["Archived at resumptions and conversions: "]),
      ...overview.files.archived_configurations.map((file) => Panel.element("button", {class: "small",
        onclick: () => compare(file.path)}, [file.name.replace("training_configuration_", "")]))]) : null,
    Panel.element("div", {class: "row", style: {marginTop: "8px"}}, [launchFileField,
      Panel.actionButton("Compare", () => compare(launchFileField.input.value))]), differences]),
  Panel.card("Settings", [Panel.settingsView(configuration)], [Panel.element("a", {class: "button small",
    href: Panel.href("configurations", {path: overview.configuration_path})}, ["Open in the editor"])]));
};

// Read-only view of the settings of a configuration with their comments
Panel.settingsView = function (configuration) {
  return Panel.element("div", {}, configuration.settings.map((setting) => setting.kind === "section"
    ? Panel.element("div", {class: "setting-section", style: {paddingLeft: `${setting.depth * 16}px`}}, [setting.key])
    : Panel.element("div", {class: "setting-row", style: {paddingLeft: `${setting.depth * 16}px`}, title: setting.comment}, [
      Panel.element("div", {class: "setting-name"}, [setting.name]),
      Panel.element("code", {}, [setting.kind === "block" ? "(block, see the text)" : setting.value_text])])));
};

// Notes tab: the note and star of the run, kept by the panel
Panel.renderRunNotes = function (panel, overview) {
  const notes = overview.notes || {};
  const textArea = Panel.element("textarea", {rows: 10}, [notes.note || ""]);
  const starBox = Panel.element("input", {type: "checkbox", checked: !!notes.starred});
  panel.append(Panel.card("Note", [textArea, Panel.element("div", {class: "row", style: {marginTop: "8px"}}, [
    Panel.element("label", {}, [starBox, " starred"]),
    Panel.actionButton("Save", async () => {
      await Panel.api("/api/run/notes", {body: {run: overview.summary.run_folder, note: textArea.value,
        starred: starBox.checked}});
      Panel.toast("Saved.", "success");
    }, {kind: "primary"})])]));
};

Panel.registerPage({
  id: "run", section: "explore", title: "Run", hidden: true, icon: "flask-conical",
  description: "Scores, curves, checkpoints, evaluations, samples and exports of one run.",
  async render(container, parameters) {
    if (!parameters.run) {
      container.append(Panel.element("p", {}, ["No run given: open one from the runs page."]));
      return;
    }
    const token = Panel.renderToken;
    const overview = await Panel.api("/api/run/overview", {query: {run: parameters.run}});
    if (!Panel.isCurrentRender(token)) return;
    const summary = overview.summary;
    const shortName = [summary.run_folder.split("/").slice(-3, -2)[0], summary.run_folder.split("/").slice(-2, -1)[0]]
      .join(" / ");
    document.getElementById("top-bar-title").replaceChildren(
      Panel.element("div", {class: "page-title"}, [Panel.element("span", {class: "breadcrumb"}, ["Analyse",
        Panel.icon("chevron-right"), Panel.element("a", {href: Panel.href("runs")}, ["Runs"]),
        Panel.icon("chevron-right")]), Panel.element("span", {class: `task-badge task-${summary.task_code}`,
        style: {marginRight: "8px"}}, [summary.task_code]), shortName,
        summary.active ? Panel.element("span", {style: {marginLeft: "8px"}}, [Panel.statusBadge("active")]) : null]),
      Panel.element("div", {class: "page-description", title: summary.run_folder}, [summary.run_name]));
    document.title = `${shortName} · Control Panel`;
    Panel.showActivityInTab(Panel.runningCount);
    container.append(Panel.runActions(overview), Panel.tabs([
      {id: "overview", title: "Overview", render: (panel) => Panel.renderRunOverview(panel, overview)},
      {id: "curves", title: "Curves", render: (panel) => Panel.renderRunCurves(panel, overview)},
      {id: "evaluations", title: "Evaluations", render: (panel) => Panel.renderRunEvaluations(panel, overview)},
      {id: "images", title: "Images", render: (panel) => Panel.renderRunImages(panel, overview, parameters)},
      {id: "configuration", title: "Configuration", render: (panel) => Panel.renderRunConfiguration(panel, overview)},
      {id: "notes", title: "Notes", render: (panel) => Panel.renderRunNotes(panel, overview)},
    ], parameters));
  },
});
