/*
Datasets page of the control panel (dataset_browser.py): the split folders of the machine named by the launch files,
the runs and the path picker, grouped by task and dataset with whether they exist (the ImageNet folders left out), and
one split ('#/datasets?split=<folder>'): the launch files and runs naming it, the buttons of the data scripts prefilled,
its statistics computed by the panel (counts, checks, the class distribution and the histograms drawn as bar charts,
the tables), a gallery of its samples drawn with their annotations, and the label mapping of a configuration as a table
of categories and class indexes.
*/
"use strict";

// Readable names of the tasks, in the order the list shows them
Panel.datasetTaskTitles = {
  classification: "Classification (CLS)", multi_label_classification: "Multi-Label Classification (CLS)",
  self_supervised: "Self-Supervised Learning (SSL)", object_detection: "Object Detection (DET)",
  instance_segmentation: "Instance Segmentation (INS)", keypoint_detection: "Keypoint Detection (KPT)",
  semantic_segmentation: "Semantic Segmentation (SEG)", sequence_classification: "Sequence Classification (M2O)",
  sequence_labelling: "Sequence Labelling (M2M)", sequence_comparison: "Sequence Comparison (CMP)",
  frame_selection: "Frame Selection (SEL)", unknown: "Task Unknown",
};

// Modules of the data scripts opened prefilled from the page, and the tasks the synthetic dataset script creates
Panel.datasetScripts = {
  synthetic: "vision_training.data.synthetic.create_synthetic_dataset",
  augmentations: "scripts.data.visualize_augmentation_strengths",
  sequenceSubset: "scripts.data.create_sequence_split_subset",
};
Panel.syntheticDatasetTasks = ["object_detection", "instance_segmentation", "keypoint_detection", "classification",
  "semantic_segmentation", "sequence_classification", "sequence_labelling", "sequence_comparison", "frame_selection",
  "self_supervised", "multi_label_classification"];

// Bar chart of a histogram or a distribution, single series: columns for a few ordered bins, rows for many named
// ones; every bar shows its value and share in a tooltip, the values in percent when 'percent' is set; 'width' is the
// width of the drawing in its own units, wider for a chart spanning the page so that its text keeps its size
Panel.barChart = function ({title, bars, orientation = "vertical", percent = false, unit = "", measured = "", note = "",
                            maximumBars = 40, width = 560}) {
  const container = Panel.element("div", {class: "chart"});
  const titleElement = Panel.element("div", {class: "chart-title", title}, [title]);
  if (!bars.length) {
    container.append(titleElement, Panel.element("p", {class: "muted empty"}, ["Nothing to count."]));
    return container;
  }
  const shownBars = bars.slice(0, maximumBars);
  const total = bars.reduce((sum, bar) => sum + bar.value, 0);
  const maximumValue = Math.max(...shownBars.map((bar) => bar.value), percent ? 0.0001 : 1);
  const formatValue = (value) => percent ? `${(value * 100).toFixed(2)} %` : Panel.format.integer(value);
  const svgNamespace = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNamespace, "svg");
  const add = (tag, attributes, text) => {
    const node = document.createElementNS(svgNamespace, tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    if (text !== undefined) node.textContent = text;
    svg.append(node);
    return node;
  };
  const tooltip = Panel.element("div", {class: "chart-tooltip", hidden: true});
  const showTooltip = (event, bar) => {
    const box = container.getBoundingClientRect();
    tooltip.replaceChildren(Panel.element("strong", {}, [bar.label]), Panel.element("div", {}, [
      `${formatValue(bar.value)}${unit && !percent ? " " + unit : ""}`,
      !percent && total ? ` · ${Panel.format.percent(bar.value / total)} of ${Panel.format.integer(total)}` : ""]),
      bar.detail ? Panel.element("div", {class: "muted"}, [bar.detail]) : null);
    tooltip.hidden = false;
    tooltip.style.left = `${Math.min(event.clientX - box.left + 12, box.width - 220)}px`;
    tooltip.style.top = `${event.clientY - box.top + 12}px`;
  };

  // Path of a bar with its data end rounded and its base square on the axis
  const barPath = (left, top, width, height, horizontal) => {
    const radius = Math.max(0, Math.min(4, width / 2, height / 2));
    if (horizontal) {
      return `M${left},${top} H${left + width - radius} Q${left + width},${top} ${left + width},${top + radius} ` +
        `V${top + height - radius} Q${left + width},${top + height} ${left + width - radius},${top + height} ` +
        `H${left} Z`;
    }
    return `M${left},${top + height} V${top + radius} Q${left},${top} ${left + radius},${top} ` +
      `H${left + width - radius} Q${left + width},${top} ${left + width},${top + radius} V${top + height} Z`;
  };
  const drawBar = (path, bar) => {
    const node = add("path", {d: path, style: "fill: var(--accent); cursor: default"});
    node.addEventListener("mousemove", (event) => { node.style.opacity = "0.75"; showTooltip(event, bar); });
    node.addEventListener("mouseleave", () => { node.style.opacity = "1"; tooltip.hidden = true; });
  };
  const shortLabel = (label, length) => label.length > length ? label.slice(0, length - 1) + "…" : label;

  if (orientation === "horizontal") {
    // Rows: the label on the left, the bar, its value at its end
    const rowHeight = 18, labelWidth = 190, valueWidth = 70;
    const height = shownBars.length * rowHeight + 6;
    const plotWidth = width - labelWidth - valueWidth;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    shownBars.forEach((bar, index) => {
      const top = 3 + index * rowHeight;
      const barWidth = Math.max(bar.value > 0 ? 1 : 0, bar.value / maximumValue * plotWidth);
      add("text", {x: labelWidth - 6, y: top + rowHeight / 2 + 4, class: "chart-axis-label", "text-anchor": "end"},
        shortLabel(bar.label, 30));
      drawBar(barPath(labelWidth, top + 2, barWidth, rowHeight - 4, true), bar);
      add("text", {x: labelWidth + barWidth + 4, y: top + rowHeight / 2 + 4, class: "chart-axis-label"},
        formatValue(bar.value));
    });
    add("line", {x1: labelWidth, x2: labelWidth, y1: 0, y2: height, class: "chart-grid"});
  } else {
    // Columns: a value grid on the left, the bin labels below: on one or two lines (the range in parentheses on the
    // second) when they fit their column, slanted otherwise, thinned when they would still overlap
    const plotWidth = width - 62;
    const slot = plotWidth / shownBars.length;
    const labelLines = shownBars.map((bar) => bar.label.includes(" (") ? [bar.label.split(" (")[0],
      "(" + bar.label.split(" (").slice(1).join(" (")] : [bar.label]);
    const fitsColumn = labelLines.every((lines) => lines.every((line) => line.length * 6.2 <= slot - 4));
    const twoLines = fitsColumn && labelLines.some((lines) => lines.length > 1);
    const margin = {left: 54, right: 8, top: 12, bottom: fitsColumn ? (twoLines ? 40 : 26) : 62};
    const height = 186 + margin.bottom;
    const plotHeight = height - margin.top - margin.bottom;
    const labelStep = fitsColumn ? 1 : Math.max(1, Math.ceil(shownBars.length /
      Math.max(1, Math.floor(plotWidth / 16))));
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    for (let tick = 0; tick <= 4; tick += 1) {
      const tickY = margin.top + (1 - tick / 4) * plotHeight;
      add("line", {x1: margin.left, x2: width - margin.right, y1: tickY, y2: tickY, class: "chart-grid"});
      add("text", {x: margin.left - 6, y: tickY + 4, class: "chart-axis-label", "text-anchor": "end"},
        formatValue(maximumValue * tick / 4));
    }
    shownBars.forEach((bar, index) => {
      const barHeight = bar.value / maximumValue * plotHeight;
      const left = margin.left + index * slot + 1;
      drawBar(barPath(left, margin.top + plotHeight - barHeight, Math.max(1, slot - 2), barHeight, false), bar);
      if (index % labelStep !== 0) return;
      const labelX = left + slot / 2 - 1, labelY = margin.top + plotHeight + 14;
      if (fitsColumn) {
        labelLines[index].forEach((line, lineIndex) => add("text", {x: labelX, y: labelY + lineIndex * 13,
          class: "chart-axis-label", "text-anchor": "middle", "pointer-events": "none"}, line));
      } else {
        add("text", {x: labelX, y: labelY, class: "chart-axis-label", "text-anchor": "end", "pointer-events": "none",
          transform: `rotate(-40 ${labelX} ${labelY})`}, shortLabel(bar.label, 16));
      }
    });
  }
  svg.setAttribute("class", "chart-svg");
  container.append(titleElement, svg, tooltip,
    Panel.element("div", {class: "muted", style: {fontSize: "12px"}}, [
      measured ? `Measured on ${measured}.` : "", bars.length > shownBars.length
        ? ` ${shownBars.length} of ${bars.length} bars shown.` : "", note ? ` ${note}` : ""]));
  return container;
};

// Readable name of a task
Panel.datasetTaskTitle = function (task) {
  return Panel.datasetTaskTitles[task] || task;
};

// Link of one split of the list: its name and samples, or marked missing
Panel.datasetSplitChip = function (split) {
  if (!split.exists) {
    return Panel.element("span", {class: "badge status-failed", title: `${split.split_folder}: no labels.json`},
      [`${split.split_name} missing`]);
  }
  return Panel.element("a", {class: "button small", href: Panel.href("datasets", {split: split.split_folder}),
    title: `${split.split_folder}\nlabels.json ${Panel.format.bytes(split.labels_size)}, ` +
      `${Panel.format.date(split.labels_modified)}`},
  [split.split_name, split.samples !== null ? Panel.element("span", {class: "muted"},
    [` · ${Panel.format.integer(split.samples)}`]) : ""]);
};

// Address of the form of a data script, prefilled
Panel.datasetScriptLink = function (label, module, values, title) {
  return Panel.element("a", {class: "button", href: Panel.href("tools", {module, ...values}), title}, [label]);
};

// List of the datasets: the path picker, then one card per task with its datasets and their splits
Panel.renderDatasetList = async function (container) {
  const token = Panel.renderToken;
  const listHolder = Panel.element("div", {}, [Panel.loading("Reading the launch files and the runs…")]);
  const splitField = Panel.pathInput({mode: "folder", placeholder: "Split folder holding data/ and labels.json"});
  const openSplit = async () => {
    const split = splitField.input.value.trim();
    if (!split) return;
    await Panel.api("/api/datasets/picked", {body: {action: "add", split}});
    Panel.navigate("datasets", {split});
  };
  container.append(Panel.card("Open a split", [
    Panel.element("p", {class: "muted"}, ["In order to browse a split no configuration names, pick its folder: it is " +
      "added to the list below."]),
    Panel.element("div", {class: "row"}, [Panel.element("div", {style: {flex: "1"}}, [splitField]),
      Panel.actionButton("Open the split", openSplit, {kind: "primary", icon: "folder-open"})])],
  [Panel.datasetScriptLink("Create a synthetic dataset", Panel.datasetScripts.synthetic, {},
    "Opens the form of create_synthetic_dataset.py"),
  Panel.actionButton("Search again", () => load(true), {kind: "ghost", icon: "refresh-cw"})], {icon: "folder-search"}),
  listHolder);

  const load = async (refresh) => {
    const answer = await Panel.api("/api/datasets/list", {query: {refresh: refresh ? 1 : 0}});
    if (!Panel.isCurrentRender(token)) return;
    const blocks = [Panel.element("div", {class: "information-box", title: answer.excluded_folders.join("\n")}, [
      Panel.icon("shield"), Panel.element("div", {}, [`${answer.excluded_folders.map((folder) =>
        folder.split("/").pop()).join(", ")} are never listed, read or computed on by this page, nor anything under ` +
      `them (${answer.excluded_references} references of the launch files and runs point there).`])])];
    if (answer.unreadable.length) {
      blocks.push(Panel.element("details", {class: "warning-box"}, [Panel.element("summary", {},
        [`${answer.unreadable.length} configuration files could not be read`]),
      Panel.element("ul", {}, answer.unreadable.map((entry) => Panel.element("li", {},
        [`${entry.path}: ${entry.error}`])))]));
    }

    // One card per task, its datasets in a table; a dataset of several tasks shows in each
    const tasks = Object.keys(Panel.datasetTaskTitles).filter((task) => answer.datasets.some((dataset) =>
      dataset.tasks.includes(task)));
    const otherTasks = [...new Set(answer.datasets.flatMap((dataset) => dataset.tasks))].filter((task) =>
      !tasks.includes(task)).sort();
    for (const task of [...tasks, ...otherTasks]) {
      const datasets = answer.datasets.filter((dataset) => dataset.tasks.includes(task));
      const presentCount = datasets.filter((dataset) => dataset.exists).length;
      blocks.push(Panel.card(`${Panel.datasetTaskTitle(task)}`, [Panel.element("p", {class: "muted",
        style: {marginTop: 0}}, [`${presentCount} of ${datasets.length} dataset${datasets.length === 1 ? "" : "s"} ` +
        "on this machine"]),
        Panel.table({rows: datasets, initialSort: null, emptyText: "No dataset.", columns: [
          {title: "Dataset", value: (dataset) => dataset.dataset_folder, class: "wrap", render: (dataset) =>
            Panel.element("div", {}, [Panel.element("strong", {}, [dataset.name]),
              Panel.element("div", {class: "muted", style: {fontSize: "12px"}}, [dataset.dataset_folder])])},
          {title: "Splits", render: (dataset) => Panel.element("div", {class: "row"},
            dataset.splits.map((split) => Panel.datasetSplitChip(split)))},
          {title: "Label mapping", value: (dataset) => dataset.mapping_files.join(" "), class: "wrap",
            render: (dataset) => Panel.element("div", {style: {fontSize: "12px"}}, dataset.mapping_files.length
              ? dataset.mapping_files.map((path) => Panel.element("div", {}, [Panel.element("a", {href: "#",
                onclick: (event) => { event.preventDefault(); Panel.showTextFile(path); }},
              [path.split("/").slice(-2).join("/")])])) : [Panel.element("span", {class: "muted"}, ["–"])])},
          {title: "Named by", value: (dataset) => dataset.configuration_count + dataset.run_count,
            render: (dataset) => Panel.element("span", {title: [...dataset.configurations, ...dataset.runs].join("\n")},
              [`${dataset.configuration_count} launch file${dataset.configuration_count === 1 ? "" : "s"} · ` +
               `${dataset.run_count} run${dataset.run_count === 1 ? "" : "s"}`])},
        ]})], [], {icon: "database"}));
    }

    // Splits opened from the path picker, with their removal
    if (answer.picked_splits.length) {
      blocks.push(Panel.card("Splits opened from the path picker", [Panel.element("ul", {},
        answer.picked_splits.map((split) => Panel.element("li", {}, [
          Panel.element("a", {href: Panel.href("datasets", {split})}, [split]), " ",
          Panel.element("button", {class: "small ghost", onclick: async () => {
            await Panel.api("/api/datasets/picked", {body: {action: "remove", split}});
            await load(false);
          }}, [Panel.icon("x"), "Remove from the list"])])))], [], {icon: "folder-open"}));
    }
    listHolder.replaceChildren(...blocks);
  };
  await load(false);
};

// Header of one split: its files, the launch files and runs naming it, the other splits of its dataset, the data
// scripts prefilled, and the state of its statistics
Panel.renderSplitHeader = function (holder, description, state) {
  const split = description.split_folder;
  const references = description.references;
  const tasks = [...new Set([...description.tasks, ...(state.statistics ? [state.statistics.inferred_task] : [])])];
  const scriptButtons = [Panel.datasetScriptLink("Create a synthetic dataset", Panel.datasetScripts.synthetic,
    Panel.syntheticDatasetTasks.includes(tasks[0]) ? {task: tasks[0]} : {},
    "Opens the form of create_synthetic_dataset.py")];
  // The augmentation figures choose their images among samples of one category ('category_id')
  if (state.statistics && state.statistics.inferred_task === "classification") {
    // Figures written next to the dataset kinds, as the example of the script (~/Data/augmentation_examples/<dataset>)
    const datasetParts = description.dataset_folder.split("/");
    scriptButtons.push(Panel.datasetScriptLink("Augmentation figures", Panel.datasetScripts.augmentations,
      {split_folder: split, output_folder: [...datasetParts.slice(0, -2), "augmentation_examples",
        datasetParts[datasetParts.length - 1]].join("/")},
      "Opens the form of visualize_augmentation_strengths.py with this split"));
  }
  if (state.statistics && state.statistics.format === "sequences") {
    scriptButtons.push(Panel.datasetScriptLink("Sequence subset", Panel.datasetScripts.sequenceSubset,
      {source_split_folder: split, output_split_folder: `${split}_subset`},
      "Opens the form of create_sequence_split_subset.py with this split"));
  }
  const referenceList = references.length ? Panel.element("ul", {style: {margin: "0", paddingLeft: "18px"}},
    references.map((reference) => Panel.element("li", {}, [
      reference.kind === "run"
        ? Panel.element("a", {href: Panel.href("run",
          {run: reference.path.replace(/\/training_configuration\.yaml$/, "")})}, [`run ${reference.name}`])
        : Panel.element("a", {href: Panel.href("configurations", {path: reference.path})}, [reference.name]),
      Panel.element("span", {class: "muted"}, [` · ${reference.split_name} split · ${reference.task}`])])))
    : Panel.element("span", {class: "muted"}, ["no launch file nor run"]);
  holder.replaceChildren(Panel.card(split.split("/").pop(), [
    Panel.keyValues([
      ["Split folder", split],
      ["Dataset", Panel.element("span", {}, [description.dataset_folder,
        ...description.sibling_splits.map((sibling) => Panel.element("span", {}, [" ",
          Panel.element("a", {class: "button small", href: Panel.href("datasets", {split: sibling})},
            [sibling.split("/").pop()])]))])],
      ["labels.json", description.exists ? `${Panel.format.bytes(description.labels_size)}, modified ` +
        `${Panel.format.date(description.labels_modified)}` : "missing"],
      ["Folders", `data/ ${description.has_data_folder ? "present" : "missing"}` +
        (description.has_masks_folder ? ", masks/ present" : "")],
      ["Tasks", tasks.length ? tasks.map((task) => Panel.datasetTaskTitle(task)).join(", ") : "unknown"],
      ["Named by", referenceList],
      ["Statistics", state.statusElement],
    ]),
    Panel.element("div", {class: "row", style: {marginTop: "10px"}}, scriptButtons)],
  [Panel.element("a", {class: "button small", href: Panel.href("datasets")}, ["All datasets"])]));
};

// State of the statistics in the header: computing with its step, waiting for a confirmation, failed, or ready
Panel.renderStatisticsStatus = function (state, answer, actions) {
  const element = state.statusElement;
  if (answer.status === "ready") {
    const statistics = answer.statistics;
    element.replaceChildren(`computed ${Panel.format.ago(statistics.computed)} in ` +
      `${Panel.format.duration(statistics.computation_seconds)} · ${statistics.format} manifest · `,
    Panel.element("button", {class: "small", onclick: actions.recompute}, ["Compute again"]));
  } else if (answer.status === "computing") {
    const progress = answer.progress;
    const phase = progress ? progress.phase : "Starting";
    const elapsed = answer.started ? ` (${Panel.format.duration(Date.now() / 1000 - answer.started)})` : "";
    element.replaceChildren(Panel.element("div", {style: {maxWidth: "420px"}}, [
      progress && progress.fraction !== null
        ? Panel.progressBar(progress.fraction, `${phase} ${Panel.format.percent(progress.fraction, 0)}${elapsed}`)
        : Panel.element("span", {}, [`${phase}…${elapsed}`]),
      Panel.element("div", {class: "muted", style: {fontSize: "12px"}}, [answer.in_thread
        ? "Computed by the panel."
        : `Computed in a separate process (about ${answer.estimated_gigabytes} GB of memory).`])]));
  } else if (answer.status === "needs_confirmation" ||
             (answer.status === "not_computed" && answer.needs_confirmation)) {
    element.replaceChildren(Panel.element("div", {class: "warning-box"}, [
      `The manifest weighs ${Panel.format.bytes(answer.labels_size)}: its statistics take about ` +
      `${answer.estimated_gigabytes} GB of memory in a separate process` +
      (answer.available_gigabytes !== undefined ? ` (${answer.available_gigabytes} GB available now)` : "") +
      ", and a few minutes. ",
      Panel.actionButton("Compute the statistics", actions.confirm, {kind: "primary"})]));
  } else if (answer.status === "failed") {
    element.replaceChildren(Panel.errorBox({message: answer.error, traceback: answer.traceback}),
      Panel.actionButton("Try again", actions.start));
  } else {
    element.replaceChildren(Panel.actionButton("Compute the statistics", actions.start, {kind: "primary"}));
  }
};

// Statistics tab: the counts, the checks, the class distribution, the histograms and the tables of the split
Panel.renderStatisticsTab = function (panel, statistics) {
  const categoryNames = Object.fromEntries(statistics.categories.map((category) =>
    [String(category.id), category.name]));
  const blocks = [];

  // Counts and description
  blocks.push(Panel.element("div", {class: "metric-tiles"}, statistics.counts.map((count) =>
    Panel.element("div", {class: "metric-tile"}, [Panel.element("div", {class: "metric-label"}, [count.label]),
      Panel.element("div", {class: "metric-value"}, [Number.isInteger(count.value) ? Panel.format.integer(count.value)
        : Panel.format.number(count.value, 2)])]))));
  if (statistics.description) blocks.push(Panel.element("p", {class: "muted"}, [statistics.description]));

  // Checks of the manifest and of a sample of its files, the warnings first
  const warnings = statistics.checks.filter((check) => check.warning);
  if (warnings.length) {
    blocks.push(Panel.element("div", {class: "warning-box"}, [Panel.element("strong", {}, ["To check: "]),
      Panel.element("ul", {style: {margin: "4px 0 0"}}, warnings.map((check) => Panel.element("li", {},
        [`${check.label}: ${Panel.format.integer(check.value)}`])))]));
  }
  blocks.push(Panel.element("details", {}, [Panel.element("summary", {}, [`Checks (${statistics.checks.length}, ` +
    `${warnings.length} to look at)`]), Panel.keyValues(statistics.checks.map((check) =>
    [check.label, Panel.format.integer(check.value)])),
  statistics.file_examples.length ? Panel.element("ul", {}, statistics.file_examples.map((example) =>
    Panel.element("li", {}, [example]))) : null]));

  // Class distribution in one unit, sorted by count or by identifier, the most frequent shown first
  const distributionHolder = Panel.element("div");
  const distributionSettings = {unit: statistics.class_units[0], sort: "count", all: false};
  const drawDistribution = () => {
    const counts = statistics.class_counts[distributionSettings.unit] || {};
    let bars = statistics.categories.map((category) => ({label: `${category.name} (${category.id})`,
      value: counts[String(category.id)] || 0, identifier: category.id}));
    bars.sort((first, second) => distributionSettings.sort === "count" ? second.value - first.value
      : String(first.identifier).localeCompare(String(second.identifier), undefined, {numeric: true}));
    const nonZero = bars.filter((bar) => bar.value > 0);
    const summary = nonZero.length ? `${statistics.categories.length} categories, ${statistics.categories.length -
      nonZero.length} without ${distributionSettings.unit}; most frequent ${Panel.format.integer(Math.max(
      ...nonZero.map((bar) => bar.value)))}, least frequent (above 0) ${Panel.format.integer(Math.min(
      ...nonZero.map((bar) => bar.value)))}.` : "No category counted.";
    distributionHolder.replaceChildren(Panel.element("div", {class: "chart-controls"}, [
      statistics.class_units.length > 1 ? Panel.element("select", {onchange: (event) => {
        distributionSettings.unit = event.target.value; drawDistribution(); }},
      statistics.class_units.map((unit) => Panel.element("option", {value: unit,
        selected: unit === distributionSettings.unit}, [`per ${unit}`]))) : Panel.element("span", {class: "muted"},
        [`per ${distributionSettings.unit}`]),
      Panel.element("select", {onchange: (event) => {
        distributionSettings.sort = event.target.value; drawDistribution(); }},
        [Panel.element("option", {value: "count", selected: distributionSettings.sort === "count"}, ["by count"]),
          Panel.element("option", {value: "identifier", selected: distributionSettings.sort === "identifier"},
            ["by identifier"])]),
      bars.length > 40 ? Panel.element("button", {class: "small", onclick: () => {
        distributionSettings.all = !distributionSettings.all; drawDistribution(); }},
      [distributionSettings.all ? "Show the first 40" : `Show all ${bars.length}`]) : null,
      Panel.element("span", {class: "muted"}, [summary])]),
    Panel.barChart({title: `Categories, counted in ${distributionSettings.unit}`, bars, orientation: "horizontal",
      unit: distributionSettings.unit, maximumBars: distributionSettings.all ? bars.length : 40, width: 1100,
      note: statistics.format === "images" ? "Objects of a category in 'annotations', images holding it in " +
        "'images'." : ""}));
  };
  if (statistics.class_units.length) {
    drawDistribution();
    blocks.push(Panel.element("h3", {style: {margin: "14px 0 8px"}}, ["Class distribution"]), distributionHolder);
  } else {
    blocks.push(Panel.element("p", {class: "muted"}, ["The manifest gives no category to count."]));
  }

  // Histograms of the format
  if (statistics.histograms.length) {
    blocks.push(Panel.element("h3", {style: {margin: "14px 0 8px"}}, ["Histograms"]),
      Panel.element("div", {class: "charts"}, statistics.histograms.map((histogram) => Panel.barChart({
        title: histogram.title, bars: histogram.bars, percent: Boolean(histogram.percent), unit: histogram.unit,
        measured: histogram.measured, note: histogram.note || "",
        orientation: histogram.bars.length > 14 && histogram.bars.some((bar) => bar.label.length > 12)
          ? "horizontal" : "vertical", maximumBars: 60}))));
  }

  // Tables: image sizes, keypoints, groups
  for (const table of statistics.tables) {
    const shareColumns = table.share_columns || [];
    blocks.push(Panel.element("h3", {style: {margin: "14px 0 8px"}}, [table.title]), Panel.table({rows: table.rows,
      columns: table.columns.map((column, columnIndex) => ({title: column, value: (row) => row[columnIndex],
        class: typeof table.rows[0]?.[columnIndex] === "number" ? "numeric" : "",
        render: (row) => shareColumns.includes(columnIndex) ? Panel.format.percent(row[columnIndex])
          : typeof row[columnIndex] === "number" ? Panel.format.integer(row[columnIndex]) : row[columnIndex]})),
      filterPlaceholder: table.rows.length > 20 ? "Filter the rows" : null}),
    table.note ? Panel.element("div", {class: "muted", style: {fontSize: "12px"}}, [table.note]) : null);
  }
  blocks.push(Panel.element("p", {class: "muted", style: {fontSize: "12px"}}, [`Categories named after ` +
    `${Object.keys(categoryNames).length} entries of the manifest; statistics of ${statistics.labels_path}.`]));
  panel.replaceChildren(...blocks);
};

// Enlarged drawing of a gallery sample, the arrow keys and buttons moving through the samples of the page
Panel.showDatasetSample = function (split, samples, startIndex, version) {
  let index = startIndex;
  const image = Panel.element("img", {class: "lightbox-image", draggable: false});
  const zoom = Panel.zoomableImage(image);
  const caption = Panel.element("div", {class: "muted lightbox-caption"});
  const errorHolder = Panel.element("div");
  const draw = () => {
    const sample = samples[index];
    zoom.reset();
    errorHolder.replaceChildren();
    image.hidden = false;
    image.src = Panel.datasetSampleUrl(split, sample.position, "large", version);
    caption.replaceChildren(`${index + 1} / ${samples.length} · #${sample.index} · ` +
      `${sample.name} · ${sample.detail}${sample.categories.length ? " · " + sample.categories.join(", ") : ""}`);
  };
  image.addEventListener("error", async () => {
    image.hidden = true;
    errorHolder.replaceChildren(await Panel.readDrawingError(image.src));
  });
  const move = (step) => { index = (index + step + samples.length) % samples.length; draw(); };
  const onKey = (event) => {
    if (event.key === "ArrowRight") move(1);
    if (event.key === "ArrowLeft") move(-1);
  };
  document.addEventListener("keydown", onKey);
  draw();
  const content = Panel.element("div", {class: "lightbox"}, [
    Panel.element("div", {class: "row", style: {justifyContent: "center", marginBottom: "8px"}}, [
      Panel.element("button", {onclick: () => move(-1)}, ["Previous"]), zoom.controls,
      Panel.element("button", {onclick: () => move(1)}, ["Next"])]),
    zoom.frame, errorHolder, caption]);
  Panel.modal({title: "Sample", content, wide: true}).then(() => document.removeEventListener("keydown", onKey));
};

// Address of the drawing of a gallery sample, the version changing with the manifest and the drawing code
Panel.datasetSampleUrl = function (split, position, size, version) {
  return "/api/datasets/sample_image?" + new URLSearchParams({split, position, size, version}).toString();
};

// Message of a drawing the server refused (a missing image file), read again as JSON
Panel.readDrawingError = async function (url) {
  try {
    const response = await fetch(url);
    const content = await response.json();
    return Panel.errorBox(new Error(content.error || `answer ${response.status}`));
  } catch (error) {
    return Panel.errorBox(new Error("The sample could not be drawn."));
  }
};

// Gallery tab: the samples of a page, filtered by category, in the order of the manifest or shuffled
Panel.renderGalleryTab = function (panel, split, statistics) {
  const token = Panel.renderToken;
  const settings = {order: "first", category: "", page: 0, pageSize: statistics.format === "images" ||
    statistics.format === "samples" ? 24 : 8, seed: 1};
  const wide = statistics.format === "sequences" || statistics.format === "pairs";
  const grid = Panel.element("div", {}, [Panel.loading()]);
  const pageLabel = Panel.element("span", {class: "muted"});
  const previousButton = Panel.element("button", {onclick: () => { settings.page -= 1; load(); }}, ["Previous page"]);
  const nextButton = Panel.element("button", {onclick: () => { settings.page += 1; load(); }}, ["Next page"]);
  // Hidden by the class of the style sheet, the 'hidden' attribute losing to its display of the buttons
  const shuffleButton = Panel.element("button", {class: "hidden", onclick: () => {
    settings.seed += 1; settings.page = 0; load(); }}, ["Shuffle"]);
  const primaryUnit = statistics.class_units[0];
  const counts = primaryUnit ? statistics.class_counts[primaryUnit] : {};
  const categorySelect = Panel.element("select", {onchange: (event) => {
    settings.category = event.target.value; settings.page = 0; load(); }},
  [Panel.element("option", {value: ""}, ["All categories"]),
    ...[...statistics.categories].sort((first, second) => first.name.localeCompare(second.name)).map((category) =>
      Panel.element("option", {value: String(category.id)}, [`${category.name} (${category.id})` +
        (counts[String(category.id)] !== undefined ? ` · ${Panel.format.integer(counts[String(category.id)])}`
          : "")]))]);
  const orderSelect = Panel.element("select", {onchange: (event) => {
    settings.order = event.target.value; settings.page = 0;
    shuffleButton.classList.toggle("hidden", settings.order !== "random"); load(); }},
  [Panel.element("option", {value: "first"}, ["In the order of the manifest"]),
    Panel.element("option", {value: "random"}, ["At random"])]);
  const sliderHolder = Panel.element("span");
  const sizeSelect = Panel.element("select", {onchange: (event) => {
    settings.pageSize = Number(event.target.value); settings.page = 0; load(); }},
  [8, 24, 48, 96].map((size) => Panel.element("option", {value: size, selected: size === settings.pageSize},
    [`${size} per page`])));
  const selectionNote = Panel.element("div", {class: "muted", style: {fontSize: "12px", margin: "0 0 10px"}});

  const load = async () => {
    grid.replaceChildren(Panel.loading());
    let answer;
    try {
      answer = await Panel.api("/api/datasets/samples", {query: {split, order: settings.order,
        category: settings.category, page: settings.page, page_size: settings.pageSize, seed: settings.seed}});
    } catch (error) {
      grid.replaceChildren(Panel.errorBox(error));
      return;
    }
    if (!Panel.isCurrentRender(token)) return;
    const pageCount = Math.max(1, Math.ceil(answer.filtered_count / answer.page_size));
    pageLabel.textContent = `Page ${answer.page + 1} of ${Panel.format.integer(pageCount)} · ` +
      `${Panel.format.integer(answer.filtered_count)} samples`;
    previousButton.disabled = answer.page === 0;
    nextButton.disabled = answer.page + 1 >= pageCount;
    selectionNote.textContent = `The gallery holds ${answer.selection}. Annotations drawn on the images resized ` +
      "and padded as the loaders do; click a sample to enlarge it with the category names.";
    if (!answer.samples.length) {
      grid.replaceChildren(Panel.element("p", {class: "muted empty"}, ["No sample holds this category."]));
      return;
    }
    const figures = answer.samples.map((sample, index) => {
      // A frame strip keeps its own width, a short sequence staying small
      const image = Panel.element("img", {src: Panel.datasetSampleUrl(split, sample.position, "small",
        answer.drawing_version), loading: "lazy", alt: sample.name, style: wide ? {width: "auto", maxWidth: "100%"}
        : null});
      image.addEventListener("error", async () => image.replaceWith(await Panel.readDrawingError(image.src)));
      const categoriesText = sample.categories.length > 4
        ? `${sample.categories.slice(0, 4).join(", ")} +${sample.categories.length - 4}` : sample.categories.join(", ");
      return Panel.element("figure", {class: "thumbnail", onclick: () => Panel.showDatasetSample(split, answer.samples,
        index, answer.drawing_version)}, [image, Panel.element("figcaption", {title: `${sample.name}\n` +
          sample.categories.join(", ")}, [`#${sample.index} ${sample.name}`,
          Panel.element("br"), `${sample.detail}${sample.detail && categoriesText ? " · " : ""}${categoriesText}`])]);
    });
    // Thumbnails on a grid, a sequence or a pair per row; the size is a custom property, set by setProperty
    const gallery = Panel.element("div", {class: "gallery"}, figures);
    gallery.style.setProperty("--thumbnail-size", "190px");
    if (wide) gallery.style.gridTemplateColumns = "1fr";
    else sliderHolder.replaceChildren(Panel.thumbnailSizeSlider(gallery));
    grid.replaceChildren(gallery);
  };
  panel.replaceChildren(Panel.element("div", {class: "chart-controls"}, [categorySelect, orderSelect, shuffleButton,
    sizeSelect, sliderHolder, Panel.element("span", {class: "spacer"}), previousButton, pageLabel, nextButton]),
    selectionNote, grid);
  load();
};

// Label mapping tab: the mapping of a configuration naming the split or of a mapping file, as a table of categories
// and class indexes, with the classes they form
Panel.renderLabelMappingTab = function (panel, description, state) {
  const sources = [];
  for (const reference of description.references) {
    if (reference.kind !== "configuration") continue;
    sources.push({label: `${reference.name} (${reference.task}, ${reference.label_mapping_mode})`,
      query: {configuration: reference.path, split: description.split_folder}});
  }
  for (const mappingFile of description.mapping_files) {
    sources.push({label: `${mappingFile.split("/").slice(-2).join("/")} (file, task from the configurations or the ` +
      "manifest)", query: {mapping_file: mappingFile, split: description.split_folder,
      task: description.tasks[0] || undefined}});
  }
  const resultHolder = Panel.element("div");
  const sourceSelect = Panel.element("select", {onchange: (event) => {
    if (event.target.value !== "") show(sources[Number(event.target.value)].query); }},
  sources.length ? sources.map((source, index) => Panel.element("option", {value: index}, [source.label]))
    : [Panel.element("option", {value: ""}, ["No configuration nor mapping file names this split"])]);
  const pathField = Panel.pathInput({extensions: ".json,.yaml,.yml",
    placeholder: "Another mapping file (.json) or configuration (.yaml)"});

  const show = async (query) => {
    resultHolder.replaceChildren(Panel.loading());
    let answer;
    try {
      answer = await Panel.api("/api/datasets/label_mapping", {query});
    } catch (error) {
      resultHolder.replaceChildren(Panel.errorBox(error));
      return;
    }
    const unit = answer.units[0];
    const leftOut = answer.rows.filter((row) => row.left_out);
    resultHolder.replaceChildren(
      Panel.keyValues([["Mode", answer.mode], ["Mapping file", answer.mapping_file
        ? Panel.element("a", {href: "#", onclick: (event) => {
          event.preventDefault(); Panel.showTextFile(answer.mapping_file); }}, [answer.mapping_file]) : "–"],
      ["Task", answer.task ? `${Panel.datasetTaskTitle(answer.task)}${answer.has_background
        ? " (class 0 is the background, categories mapped to 0 are left out)" : " (classes from 0)"}` : "unknown"],
      ["Categories read from", answer.categories_source],
      ["Classes", `${answer.classes.length}, ${answer.rows.length - leftOut.length} categories kept, ` +
        `${leftOut.length} left out`]]),
      answer.unknown_keys.length ? Panel.element("div", {class: "warning-box"}, [`${answer.unknown_keys.length} keys ` +
        `of the mapping name no category of the split: ${answer.unknown_keys.slice(0, 30).join(", ")}` +
        (answer.unknown_keys.length > 30 ? "…" : "")]) : null,
      Panel.element("h3", {style: {margin: "14px 0 8px"}}, ["Categories"]),
      Panel.table({rows: answer.rows, filterPlaceholder: "Filter the categories", emptyText:
        "No category: the split is not read yet.", columns: [
        {title: "Category", value: (row) => row.category_id, class: "numeric"},
        {title: "Name", value: (row) => row.category_name},
        ...(unit ? [{title: `${unit[0].toUpperCase()}${unit.slice(1)} in the split`, value: (row) => row.counts[unit],
          class: "numeric", render: (row) => Panel.format.integer(row.counts[unit])}] : []),
        {title: "Class index", value: (row) => row.class_index, class: "numeric", render: (row) =>
          row.class_index === null ? "–" : String(row.class_index)},
        {title: "Class name", value: (row) => row.class_name || "", render: (row) => row.left_out
          ? Panel.element("span", {class: "muted"}, [`left out (${row.reason})`]) : row.class_name},
      ]}),
      Panel.element("h3", {style: {margin: "14px 0 8px"}}, ["Classes"]),
      Panel.table({rows: answer.classes, columns: [
        {title: "Class index", value: (row) => row.class_index, class: "numeric"},
        {title: "Class name", value: (row) => row.class_name},
        {title: "Categories", value: (row) => row.categories.join(", "), class: "wrap"},
        ...(unit ? [{title: `${unit[0].toUpperCase()}${unit.slice(1)} in the split`, value: (row) => row.counts[unit],
          class: "numeric", render: (row) => Panel.format.integer(row.counts[unit])}] : []),
      ]}));
  };
  panel.replaceChildren(Panel.element("div", {class: "chart-controls"}, [sourceSelect,
    Panel.element("div", {style: {flex: "1", minWidth: "320px"}}, [pathField]),
    Panel.actionButton("Show this file", async () => {
      const path = pathField.input.value.trim();
      if (!path) return;
      await show(path.endsWith(".json") ? {mapping_file: path, split: description.split_folder,
        task: description.tasks[0] || (state.statistics ? state.statistics.inferred_task : undefined)}
        : {configuration: path, split: description.split_folder});
    })]), resultHolder);
  if (sources.length) show(sources[0].query);
};

// One split: its header with the state of the statistics, then the statistics, gallery and label mapping tabs
Panel.renderDatasetSplit = async function (container, parameters) {
  const token = Panel.renderToken;
  const split = parameters.split;
  const description = await Panel.api("/api/datasets/split", {query: {split}});
  if (!Panel.isCurrentRender(token)) return;
  const state = {statistics: null, statusElement: Panel.element("div", {}, [Panel.loading()]), waiters: [],
    recomputing: false};
  const header = Panel.element("div");
  Panel.renderSplitHeader(header, description, state);
  container.append(header);
  if (!description.exists) {
    state.statusElement.replaceChildren("none: the split has no labels.json on this machine");
    container.append(Panel.errorBox(new Error(`No labels.json in ${split}.`)));
    return;
  }

  // Tabs filled once the statistics are ready, the gallery and the mapping reading them
  const whenReady = (panel, render) => {
    if (state.statistics) { render(state.statistics); return; }
    panel.replaceChildren(Panel.element("p", {class: "muted"}, ["Waiting for the statistics of the split (see " +
      "above): the categories and the gallery come with them."]));
    state.waiters.push(render);
  };
  container.append(Panel.tabs([
    {id: "statistics", title: "Statistics", render: (panel) => whenReady(panel, (statistics) =>
      Panel.renderStatisticsTab(panel, statistics))},
    {id: "gallery", title: "Gallery", render: (panel) => whenReady(panel, (statistics) =>
      Panel.renderGalleryTab(panel, split, statistics))},
    {id: "mapping", title: "Label mapping", render: (panel) => Panel.renderLabelMappingTab(panel, description, state)},
  ], parameters));

  // Statistics read, started when small enough, followed every second and a half while computed
  let timer = null;
  const actions = {
    start: () => request({start: 1}),
    confirm: () => request({start: 1, confirmed: 1}),
    recompute: () => {
      state.recomputing = true;
      request({start: 1, recompute: 1, confirmed: 1});
    },
  };
  const request = async (query = {}) => {
    let answer;
    try {
      answer = await Panel.api("/api/datasets/statistics", {query: {split, ...query}});
    } catch (error) {
      state.statusElement.replaceChildren(Panel.errorBox(error));
      if (timer) { clearInterval(timer); timer = null; }
      return;
    }
    if (!Panel.isCurrentRender(token)) return;
    if (answer.status === "not_computed" && !answer.needs_confirmation && !query.start) {
      await request({start: 1});
      return;
    }
    Panel.renderStatisticsStatus(state, answer, actions);
    if (answer.status === "computing" && !timer) {
      timer = Panel.every(1500, () => request(), false);
    }
    if (answer.status !== "computing" && timer) { clearInterval(timer); timer = null; }
    // Statistics computed again: the page drawn again with them
    if (answer.status === "ready" && state.recomputing) {
      Panel.renderRoute();
      return;
    }
    if (answer.status === "ready" && !state.statistics) {
      state.statistics = answer.statistics;
      Panel.renderSplitHeader(header, description, state);
      const waiters = state.waiters;
      state.waiters = [];
      waiters.forEach((render) => render(state.statistics));
    }
  };
  await request();
};

Panel.registerPage({
  id: "datasets", section: "data", title: "Datasets", order: 1, icon: "database",
  description: "The splits of a dataset: its classes, statistics and sample images with their labels.",
  async render(container, parameters) {
    if (parameters.split) {
      await Panel.renderDatasetSplit(container, parameters);
    } else {
      await Panel.renderDatasetList(container);
    }
  },
});
