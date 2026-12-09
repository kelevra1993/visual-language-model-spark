/*
Evaluation explorer of the run page (Evaluations tab, an evaluated iteration opened): the confusion matrix drawn as a
heatmap in counts or shares of the true or predicted class, a click on a cell opening the images of that confusion; the
predictions of the iteration ('predictions.csv') as a gallery filtered by outcome, true and predicted class and
confidence (a histogram of the confidence whose bars set the range), sorted by confidence or by the probability of the
true class; and the precision, recall and F1 of one class at every threshold of its score, with the threshold saved by
the evaluation and the best F1 marked, its false positives and negatives opened in the gallery; and, for an object
detection run, the images of its 'predictions.jsonl' with their true and detected boxes drawn over them, each object
found or missed and each detection right or false at a chosen score.
*/
"use strict";

// Explorer of one evaluated iteration, drawn into a holder: nothing when the iteration has neither a confusion matrix
// nor a predictions file
Panel.renderEvaluationExplorer = async function (holder, run, folder) {
  const explorer = await Panel.api("/api/evaluation/explorer", {query: {run, folder}});
  const predictions = explorer.predictions && !explorer.predictions.error ? explorer.predictions : null;
  if (!explorer.confusion && !explorer.predictions && !explorer.detections) return;
  const state = {view: explorer.confusion ? "confusion" : explorer.detections ? "detections" : "predictions", offset: 0,
    detectionOffset: 0, detectionFilters: {class: "", minimum_score: 0.5, show: "all", sort: "evaluation",
      truth: true, detections: true, labels: false, opacity: 0.9},
    filters: {outcome: "wrong", true_class: "", predicted_class: "", minimum_confidence: 0, maximum_confidence: 1,
      sort: "confidence_descending", score_class: "", score_threshold: 0.5, score_outcome: ""}};
  const viewHolder = Panel.element("div", {class: "explorer-view"});
  const views = [
    explorer.confusion ? {value: "confusion", label: "Confusion matrix", icon: "grid-3x3"} : null,
    explorer.predictions ? {value: "predictions", label: "Predictions", icon: "image"} : null,
    predictions?.scores ? {value: "threshold", label: "Class threshold", icon: "sliders-horizontal"} : null,
    explorer.detections ? {value: "detections", label: "Detections", icon: "scan"} : null,
  ].filter(Boolean);
  const viewChoice = Panel.segmented(views, state.view, (value) => { state.view = value; draw(); });
  const draw = () => {
    viewChoice.setValue(state.view);
    if (state.view === "confusion") Panel.explorer.drawConfusion(viewHolder, explorer, state, draw);
    else if (state.view === "predictions") Panel.explorer.drawPredictions(viewHolder, run, folder, explorer, state, draw);
    else if (state.view === "detections") Panel.explorer.drawDetections(viewHolder, run, folder, state);
    else Panel.explorer.drawThreshold(viewHolder, run, folder, explorer, state, draw);
  };
  const note = explorer.predictions?.error ? Panel.element("div", {class: "warning-box"}, [explorer.predictions.error])
    : !explorer.predictions && explorer.predictions_supported ? Panel.informationBox("No predictions file in this " +
      "evaluation: the cells show their counts only. To open the images of a cell, evaluate the checkpoint again " +
      "with --save_predictions True (Evaluation Scripts, evaluate_checkpoint).") : null;
  holder.replaceChildren(Panel.card("Explore the predictions", [note, Panel.element("div", {class: "row",
    style: {marginBottom: "12px"}}, [viewChoice]), viewHolder], [], {icon: "scan-search",
    subtitle: predictions ? `${Panel.format.integer(predictions.count)} evaluated samples` : null}));
  draw();
};

Panel.explorer = {};

// Confusion matrix: a heatmap up to the class limit of the server, else the most frequent confusions as a table; a
// cell opens the predictions of its true and predicted class when the iteration has a predictions file
Panel.explorer.drawConfusion = function (holder, explorer, state, redraw) {
  const confusion = explorer.confusion;
  const detections = Boolean(explorer.detections && confusion.background);
  const clickable = Boolean(explorer.predictions && !explorer.predictions.error && !confusion.background) || detections;
  const openCell = (trueClass, predictedClass) => {
    if (!clickable) return;
    // A detection cell: the false detections of a class (true background), else the images missing the true class
    if (detections) {
      Object.assign(state.detectionFilters, trueClass === "background" ? {class: predictedClass,
        show: "false_detections", sort: "false_detections"} : {class: trueClass, show: "missed", sort: "missed"});
      state.detectionOffset = 0;
      state.view = "detections";
      redraw();
      return;
    }
    Object.assign(state.filters, {outcome: "all", true_class: trueClass, predicted_class: predictedClass,
      minimum_confidence: 0, maximum_confidence: 1, score_class: "", score_outcome: ""});
    state.offset = 0;
    state.view = "predictions";
    redraw();
  };
  // Confusions of a detection matrix between two classes first, the background ones (missed objects and false
  // detections) behind a checkbox
  let withBackground = !confusion.background;
  const pairsHolder = Panel.element("div");
  const backgroundChoice = confusion.background ? Panel.element("label", {class: "checkbox-label"}, [
    Panel.element("input", {type: "checkbox", onchange: (event) => { withBackground = event.target.checked;
      drawPairs(); }}), " with the background (missed objects and false detections)"]) : null;
  const drawPairs = () => pairsHolder.replaceChildren(backgroundChoice || "", Panel.table({columns: [
    {title: "True class", value: (pair) => pair.true_class},
    {title: "Predicted as", value: (pair) => pair.predicted_class},
    {title: "Samples", value: (pair) => pair.count, class: "numeric", render: (pair) => Panel.format.integer(pair.count)},
    {title: "Share of the true class", value: (pair) => pair.share, class: "numeric",
      render: (pair) => Panel.format.percent(pair.share)}],
  rows: withBackground ? confusion.confused_pairs : confusion.class_confused_pairs, onRowClick: clickable
    ? (pair) => openCell(pair.true_class, pair.predicted_class) : null, filterPlaceholder: "Filter classes", pageSize: 25,
  emptyText: "No confusion between these classes."}));
  drawPairs();
  if (!confusion.matrix) {
    holder.replaceChildren(Panel.element("p", {class: "muted"}, [`${Panel.format.integer(confusion.class_names.length)} ` +
      "classes: too many for a readable heatmap, the most frequent confusions are listed instead" +
      (clickable ? "; click a row to see its images." : ".")]), pairsHolder);
    return;
  }

  // Heatmap: counts, or shares of the true class (rows) or of the predicted class (columns)
  const names = confusion.class_names, matrix = confusion.matrix;
  const columnTotals = names.map((_, column) => matrix.reduce((total, row) => total + row[column], 0));
  const rowTotals = matrix.map((row) => row.reduce((total, count) => total + count, 0));
  let mode = state.confusionMode || "row";
  const grid = Panel.element("div", {class: "confusion-scroll"});
  const drawGrid = () => {
    const share = (row, column) => mode === "column" ? (columnTotals[column] ? matrix[row][column] / columnTotals[column]
      : 0) : (rowTotals[row] ? matrix[row][column] / rowTotals[row] : 0);
    // Shares in percent, a small share of a non-empty cell written as under the last shown digit
    const cellText = (row, column) => {
      if (mode === "count") return Panel.format.integer(matrix[row][column]);
      const decimals = names.length > 20 ? 0 : 1, percentValue = share(row, column) * 100;
      return percentValue > 0 && percentValue < 0.5 * 10 ** -decimals ? `<${(10 ** -decimals).toFixed(decimals)}`
        : percentValue.toFixed(decimals);
    };
    const header = Panel.element("tr", {}, [Panel.element("th", {class: "confusion-corner"}, ["true \\ predicted"]),
      ...names.map((name) => Panel.element("th", {class: "confusion-column-name", title: name},
        [Panel.element("span", {}, [name])]))]);
    const rows = names.map((name, row) => Panel.element("tr", {}, [
      Panel.element("th", {class: "confusion-row-name", title: `${name}: ${Panel.format.integer(rowTotals[row])} samples`},
        [name]),
      ...names.map((_, column) => {
        const value = share(row, column);
        const diagonal = row === column;
        const background = matrix[row][column] === 0 ? "transparent" : diagonal
          ? `rgba(173, 219, 103, ${0.12 + 0.7 * value})` : `rgba(239, 83, 80, ${0.12 + 0.75 * Math.sqrt(value)})`;
        return Panel.element("td", {class: "confusion-cell" + (clickable && matrix[row][column] ? " clickable" : "") +
          (diagonal ? " diagonal" : ""), style: {background},
          title: `${name} predicted as ${names[column]}: ${Panel.format.integer(matrix[row][column])} samples · ` +
            `${Panel.format.percent(rowTotals[row] ? matrix[row][column] / rowTotals[row] : 0)} of ${name} · ` +
            `${Panel.format.percent(columnTotals[column] ? matrix[row][column] / columnTotals[column] : 0)} of the ` +
            `predictions ${names[column]}` + (clickable && matrix[row][column] ? " · click to see the images" : ""),
          onclick: () => { if (matrix[row][column]) openCell(name, names[column]); }},
        [matrix[row][column] ? cellText(row, column) : ""]);
      })]));
    grid.replaceChildren(Panel.element("table", {class: "confusion-table" + (names.length > 20 ? " compact" : "")},
      [Panel.element("thead", {}, [header]), Panel.element("tbody", {}, rows)]));
  };
  const modeChoice = Panel.segmented([{value: "count", label: "Counts"}, {value: "row", label: "% of the true class",
    title: "Each row adds up to 100 %: the recall of a class on the diagonal"}, {value: "column",
    label: "% of the predicted class", title: "Each column adds up to 100 %: the precision of a class on the diagonal"}],
  mode, (value) => { mode = value; state.confusionMode = value; drawGrid(); });
  drawGrid();
  holder.replaceChildren(Panel.element("div", {class: "row", style: {marginBottom: "10px"}}, [modeChoice,
    Panel.element("span", {class: "muted"}, [detections ? "Click a cell to see the images missing its true " +
      "class, or the false detections of the background row." : clickable ? "Click a cell to see its images." :
      (confusion.background
      ? "Detection matrix: the background row and column count the missed objects and the false detections." :
      "")])]), grid, Panel.element("details", {style: {marginTop: "12px"}}, [Panel.element("summary", {},
    ["Most frequent confusions"]), pairsHolder]));
};

// Predictions: the filters, the confidence histogram, one page of the gallery and its paging
Panel.explorer.drawPredictions = async function (holder, run, folder, explorer, state, redraw) {
  const predictions = explorer.predictions;
  if (!predictions || predictions.error) {
    holder.replaceChildren(Panel.emptyState("image-off", "No predictions to show", predictions?.error ||
      "Evaluate the checkpoint with --save_predictions True to keep the prediction of every sample."));
    return;
  }
  const filters = state.filters;
  const reload = () => { state.offset = 0; Panel.explorer.drawPredictions(holder, run, folder, explorer, state, redraw); };
  const classOptions = (placeholder) => [Panel.element("option", {value: ""}, [placeholder]),
    ...predictions.class_names.map((name) => Panel.element("option", {value: name}, [name]))];
  const trueSelect = Panel.element("select", {onchange: (event) => { filters.true_class = event.target.value; reload(); }},
    classOptions("Any true class"));
  trueSelect.value = filters.true_class;
  const predictedSelect = Panel.element("select", {onchange: (event) => { filters.predicted_class = event.target.value;
    reload(); }}, classOptions("Any predicted class"));
  predictedSelect.value = filters.predicted_class;
  const sortSelect = Panel.element("select", {onchange: (event) => { filters.sort = event.target.value; reload(); }}, [
    ["confidence_descending", "Most confident first"], ["confidence_ascending", "Least confident first"],
    ["true_probability_ascending", "Lowest probability of the true class first"], ["name", "By name"]].map(([value,
    label]) => Panel.element("option", {value}, [label])));
  sortSelect.value = filters.sort;
  const outcomeChoice = Panel.segmented([{value: "all", label: "All"}, {value: "correct", label: "Right",
    icon: "circle-check"}, {value: "wrong", label: "Wrong", icon: "circle-x"}], filters.outcome, (value) => {
    filters.outcome = value; reload(); });
  const rangeText = Panel.element("span", {class: "muted"}, [filters.minimum_confidence > 0 ||
    filters.maximum_confidence < 1 ? `confidence ${Panel.format.percent(filters.minimum_confidence, 0)} to ` +
    `${Panel.format.percent(filters.maximum_confidence, 0)}` : ""]);
  const activeChips = [
    filters.score_class ? Panel.element("span", {class: "chip removable"}, [`${filters.score_outcome.replace(/_/g, " ")} ` +
      `of ${filters.score_class} at ${filters.score_threshold.toFixed(2)}`, Panel.element("button",
      {class: "icon-button", title: "Remove this filter", onclick: () => { filters.score_class = ""; reload(); }},
      [Panel.icon("x")])]) : null,
    filters.minimum_confidence > 0 || filters.maximum_confidence < 1 ? Panel.element("span", {class: "chip removable"},
      [rangeText, Panel.element("button", {class: "icon-button", title: "Any confidence", onclick: () => {
        filters.minimum_confidence = 0; filters.maximum_confidence = 1; reload(); }}, [Panel.icon("x")])]) : null,
  ].filter(Boolean);
  const toolbar = Panel.element("div", {class: "table-toolbar"}, [outcomeChoice, trueSelect, predictedSelect, sortSelect,
    Panel.element("button", {class: "small ghost", title: "Back to every prediction", onclick: () => {
      Object.assign(filters, {outcome: "all", true_class: "", predicted_class: "", minimum_confidence: 0,
        maximum_confidence: 1, score_class: "", score_outcome: ""});
      reload();
    }}, [Panel.icon("x"), "Clear the filters"])]);
  const histogramHolder = Panel.element("div", {class: "explorer-histogram"});
  const galleryHolder = Panel.element("div", {}, [Panel.loading("Reading the predictions…")]);
  holder.replaceChildren(toolbar, activeChips.length ? Panel.element("div", {class: "row",
    style: {marginBottom: "8px"}}, activeChips) : null, histogramHolder, galleryHolder);

  // One page of the matching predictions
  const query = {run, folder, outcome: filters.outcome, true_class: filters.true_class,
    predicted_class: filters.predicted_class, sort: filters.sort, minimum_confidence: filters.minimum_confidence,
    maximum_confidence: filters.maximum_confidence, offset: state.offset, limit: 60};
  if (filters.score_class) Object.assign(query, {score_class: filters.score_class,
    score_threshold: filters.score_threshold, score_outcome: filters.score_outcome});
  let answer;
  try {
    answer = await Panel.api("/api/evaluation/predictions", {query});
  } catch (error) {
    galleryHolder.replaceChildren(Panel.errorBox(error));
    return;
  }
  histogramHolder.replaceChildren(Panel.explorer.confidenceHistogram(answer.histogram, filters, reload));
  if (!answer.rows.length) {
    galleryHolder.replaceChildren(Panel.emptyState("search-x", "No prediction matches", "Widen the filters or clear " +
      "them."));
    return;
  }
  const page = Math.floor(state.offset / 60) + 1, pages = Math.ceil(answer.matched / 60);
  const move = (step) => { state.offset += step * 60; Panel.explorer.drawPredictions(holder, run, folder, explorer, state,
    redraw); };
  const paging = Panel.element("div", {class: "row", style: {margin: "4px 0 10px"}}, [
    Panel.element("strong", {}, [`${Panel.format.integer(answer.matched)}`]),
    Panel.element("span", {class: "muted"}, [` of ${Panel.format.integer(answer.total)} predictions match · page ` +
      `${page} of ${pages}`]), Panel.element("span", {class: "spacer"}),
    Panel.element("button", {class: "small", disabled: state.offset === 0, onclick: () => move(-1)},
      [Panel.icon("chevron-left"), "Previous"]),
    Panel.element("button", {class: "small", disabled: state.offset + 60 >= answer.matched, onclick: () => move(1)},
      ["Next", Panel.icon("chevron-right")])]);
  const captionOf = (row) => `${row.true.join(", ") || "no class"} → ${row.predicted.join(", ") || "no class"} · ` +
    `confidence ${Panel.format.percent(row.confidence, 1)} · true class ${Panel.format.percent(row.true_probability, 1)}` +
    ` · ${row.name}`;
  const shownPaths = answer.rows.filter((row) => row.image).map((row) => row.image);
  const shownCaptions = answer.rows.filter((row) => row.image).map(captionOf);
  const gallery = Panel.element("div", {class: "gallery", style: {"--thumbnail-size": "170px"}}, answer.rows.map((row) => {
    const imageIndex = shownPaths.indexOf(row.image);
    const image = row.image ? Panel.element("img", {src: Panel.fileUrl(row.image), loading: "lazy", alt: row.name})
      : Panel.element("div", {class: "thumbnail-missing"}, [Panel.icon("image-off"), "no image"]);
    if (row.image) image.addEventListener("error", () => image.replaceWith(Panel.element("div",
      {class: "thumbnail-missing", title: row.image}, [Panel.icon("image-off"), "image not found"])));
    return Panel.element("figure", {class: `thumbnail prediction-thumbnail ${row.correct ? "right" : "wrong"}`,
      title: captionOf(row), onclick: () => { if (row.image) Panel.showImage(shownPaths, imageIndex, shownCaptions); }}, [
      image, Panel.element("figcaption", {}, [
        Panel.element("div", {class: "prediction-classes"}, [Panel.element("span", {}, [row.true.join(", ") || "–"]),
          Panel.element("span", {class: "muted"}, [" → "]), Panel.element("span",
            {class: row.correct ? "delta-up" : "delta-down"}, [row.predicted.join(", ") || "–"])]),
        Panel.element("div", {class: "muted"}, [`${Panel.format.percent(row.confidence, 1)} · true ` +
          `${Panel.format.percent(row.true_probability, 1)}`])])]);
  }));
  const slider = Panel.thumbnailSizeSlider(gallery);
  paging.insertBefore(slider, paging.querySelector(".spacer").nextSibling);
  galleryHolder.replaceChildren(paging, gallery);
};

// Histogram of the confidence of the predictions matching the other filters, right and wrong stacked; a bar sets the
// confidence range to its tenth, the bar of the current range highlighted
Panel.explorer.confidenceHistogram = function (bins, filters, reload) {
  const highest = Math.max(1, ...bins.map((bin) => bin.correct + bin.wrong));
  const bars = bins.map((bin) => {
    const selected = filters.minimum_confidence === bin.minimum && filters.maximum_confidence === bin.maximum;
    return Panel.element("button", {class: "histogram-bar" + (selected ? " selected" : ""), title: `confidence ` +
      `${Panel.format.percent(bin.minimum, 0)} to ${Panel.format.percent(bin.maximum, 0)}: ` +
      `${Panel.format.integer(bin.correct)} right, ${Panel.format.integer(bin.wrong)} wrong · click to keep them only`,
    onclick: () => {
      if (selected) { filters.minimum_confidence = 0; filters.maximum_confidence = 1; }
      else { filters.minimum_confidence = bin.minimum; filters.maximum_confidence = bin.maximum; }
      reload();
    }}, [Panel.element("span", {class: "histogram-stack"}, [
      Panel.element("span", {class: "histogram-wrong", style: {height: `${bin.wrong / highest * 100}%`}}),
      Panel.element("span", {class: "histogram-right", style: {height: `${bin.correct / highest * 100}%`}})]),
    Panel.element("span", {class: "histogram-label"}, [`${Math.round(bin.minimum * 100)}`])]);
  });
  return Panel.element("div", {}, [Panel.element("div", {class: "histogram-title muted"}, [
    "Confidence of the predictions (probability of the predicted class, %) · ",
    Panel.element("span", {class: "swatch", style: {background: "#addb67"}}), "right ",
    Panel.element("span", {class: "swatch", style: {background: "#ef5350", marginLeft: "8px"}}), "wrong"]),
  Panel.element("div", {class: "histogram-bars"}, bars)]);
};

// Class threshold: the precision, recall and F1 of one class at every threshold of its score, the threshold chosen with
// a slider, the saved threshold and the best F1 marked, and the samples of the chosen threshold opened in the gallery
Panel.explorer.drawThreshold = async function (holder, run, folder, explorer, state, redraw) {
  const classNames = explorer.predictions.class_names;
  state.thresholdClass = state.thresholdClass || classNames[0];
  const classSelect = Panel.element("select", {onchange: (event) => { state.thresholdClass = event.target.value;
    Panel.explorer.drawThreshold(holder, run, folder, explorer, state, redraw); }}, classNames.map((name) =>
    Panel.element("option", {value: name}, [name])));
  classSelect.value = state.thresholdClass;
  const body = Panel.element("div", {}, [Panel.loading()]);
  holder.replaceChildren(Panel.element("div", {class: "row", style: {marginBottom: "10px"}}, [
    Panel.element("span", {class: "muted"}, ["Class"]), classSelect, Panel.element("span", {class: "muted"},
      ["A sample is given the class when its probability reaches the threshold, one class against the rest."])]), body);
  const curve = await Panel.api("/api/evaluation/class_threshold_curve", {query: {run, folder,
    class: state.thresholdClass}});

  // Precision, recall and F1 at every threshold, and the threshold of the best F1
  const metricsAt = (index) => {
    const truePositives = curve.true_positives[index], falsePositives = curve.false_positives[index];
    const falseNegatives = curve.false_negatives[index];
    const precision = truePositives + falsePositives ? truePositives / (truePositives + falsePositives) : null;
    const recall = curve.positives ? truePositives / curve.positives : null;
    const f1 = precision !== null && recall !== null && precision + recall > 0 ? 2 * precision * recall /
      (precision + recall) : null;
    return {truePositives, falsePositives, falseNegatives, precision, recall, f1};
  };
  const all = curve.thresholds.map((_, index) => metricsAt(index));
  const bestIndex = all.reduce((best, metrics, index) => (metrics.f1 ?? -1) > (all[best].f1 ?? -1) ? index : best, 0);
  const savedThreshold = explorer.class_thresholds?.[state.thresholdClass];
  let thresholdIndex = state.thresholdIndex ?? Math.round((savedThreshold ?? 0.5) * 100);
  const steps = curve.thresholds.map((threshold) => threshold * 100);
  const series = [["precision", (metrics) => metrics.precision, "#82aaff"], ["recall", (metrics) => metrics.recall,
    "#f78c6c"], ["F1", (metrics) => metrics.f1, "#addb67"]].map(([name, read, colour]) => {
    const kept = all.map((metrics, index) => [steps[index], read(metrics)]).filter(([, value]) => value !== null);
    return {name, colour, steps: kept.map(([step]) => step), values: kept.map(([, value]) => value)};
  });
  const chartHolder = Panel.element("div", {class: "charts"});
  const tiles = Panel.element("div", {class: "metric-tiles"});
  const actions = Panel.element("div", {class: "row", style: {marginTop: "10px"}});
  const slider = Panel.element("input", {type: "range", min: 0, max: 100, step: 1, value: thresholdIndex,
    class: "threshold-slider", oninput: (event) => { thresholdIndex = Number(event.target.value);
      state.thresholdIndex = thresholdIndex; drawState(); }});
  const drawState = () => {
    const metrics = all[thresholdIndex];
    chartHolder.replaceChildren(Panel.lineChart({title: `${state.thresholdClass}: precision, recall and F1 by threshold ` +
      "(%)", series, percent: true, height: 230, markers: [
      {step: thresholdIndex, label: "chosen", colour: "#ecc48d"},
      {step: bestIndex, label: "best F1", colour: "#addb67"},
      savedThreshold !== undefined ? {step: savedThreshold * 100, label: `saved (precision ` +
        `${Panel.format.percent(explorer.target_precision, 0)})`, colour: "#c792ea"} : null].filter(Boolean)}));
    tiles.replaceChildren(
      Panel.dashboardTile("Threshold", curve.thresholds[thresholdIndex].toFixed(2), "drag the slider", {icon: "sliders-horizontal"}),
      Panel.dashboardTile("Precision", Panel.format.percent(metrics.precision), `${Panel.format.integer(metrics.truePositives)}` +
        ` right of ${Panel.format.integer(metrics.truePositives + metrics.falsePositives)} given`, {icon: "crosshair"}),
      Panel.dashboardTile("Recall", Panel.format.percent(metrics.recall), `${Panel.format.integer(metrics.truePositives)} ` +
        `found of ${Panel.format.integer(curve.positives)}`, {icon: "scan-search"}),
      Panel.dashboardTile("F1", Panel.format.percent(metrics.f1), `best ${Panel.format.percent(all[bestIndex].f1)} at ` +
        `${curve.thresholds[bestIndex].toFixed(2)}`, {icon: "trending-up"}));
    const openSamples = (outcome) => {
      Object.assign(state.filters, {outcome: "all", true_class: "", predicted_class: "", minimum_confidence: 0,
        maximum_confidence: 1, score_class: state.thresholdClass, score_threshold: curve.thresholds[thresholdIndex],
        score_outcome: outcome, sort: outcome === "false_negatives" ? "true_probability_ascending"
          : "confidence_descending"});
      state.offset = 0;
      state.view = "predictions";
      redraw();
    };
    actions.replaceChildren(
      Panel.element("button", {class: "small", onclick: () => { thresholdIndex = bestIndex; state.thresholdIndex =
        bestIndex; slider.value = bestIndex; drawState(); }}, [Panel.icon("trending-up"), "Go to the best F1"]),
      savedThreshold !== undefined ? Panel.element("button", {class: "small", onclick: () => {
        thresholdIndex = Math.round(savedThreshold * 100); state.thresholdIndex = thresholdIndex;
        slider.value = thresholdIndex; drawState(); }}, [Panel.icon("history"), `Saved threshold ` +
        `${savedThreshold.toFixed(2)}`]) : null,
      Panel.element("span", {class: "toolbar-divider"}),
      Panel.element("button", {class: "small", disabled: !metrics.falsePositives, onclick: () => openSamples(
        "false_positives")}, [Panel.icon("circle-x"), `${Panel.format.integer(metrics.falsePositives)} false positives`]),
      Panel.element("button", {class: "small", disabled: !metrics.falseNegatives, onclick: () => openSamples(
        "false_negatives")}, [Panel.icon("eye-off"), `${Panel.format.integer(metrics.falseNegatives)} missed`]),
      Panel.element("button", {class: "small", disabled: !metrics.truePositives, onclick: () => openSamples(
        "true_positives")}, [Panel.icon("circle-check"), `${Panel.format.integer(metrics.truePositives)} found`]));
  };
  drawState();
  body.replaceChildren(tiles, Panel.element("div", {class: "row", style: {margin: "12px 0 6px"}}, [
    Panel.element("span", {class: "muted"}, ["Threshold"]), slider]), chartHolder, actions);
};

// Element of the SVG namespace, for the boxes drawn over the images of a detection iteration
Panel.explorer.svgElement = function (tag, attributes = {}, text = null) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));
  if (text !== null) node.textContent = text;
  return node;
};

// Boxes of one image in the pixels of the original image: its objects (found, missed or crowd) and its detections
// (right, false or on a crowd), the class and score written above them in the lightbox or when the labels are shown
Panel.explorer.detectionBoxes = function (row, filters, large) {
  const svg = Panel.explorer.svgElement("svg", {class: "detection-boxes", viewBox: `0 0 ${row.width} ${row.height}`,
    preserveAspectRatio: "none", opacity: filters.opacity});
  const fontSize = Math.max(row.width, row.height) / (large ? 70 : 40);
  const colours = {"object-found": "#addb67", "object-missed": "#ffcb6b", "object-crowd": "#9ca3af",
    "detection-found": "#82aaff", "detection-false": "#ef5350", "detection-crowd": "#9ca3af"};
  const drawBox = (box, kind, label) => {
    const [x1, y1, x2, y2] = box;
    svg.append(Panel.explorer.svgElement("rect", {x: x1, y: y1, width: Math.max(x2 - x1, 1), height: Math.max(y2 - y1, 1),
      class: kind}));
    if (large || filters.labels) svg.append(Panel.explorer.svgElement("text", {x: x1 + 2, y: Math.max(y1 - fontSize * 0.3,
      fontSize), "font-size": fontSize, fill: colours[kind]}, label));
  };
  if (filters.truth) row.objects.forEach((object) => drawBox(object.box, `object-${object.status}`,
    `${object.class_name}${object.status === "missed" ? " missed" : ""}`));
  if (filters.detections) row.detections.forEach((detection) => drawBox(detection.box, `detection-${detection.status}`,
    `${detection.class_name} ${detection.score.toFixed(2)}`));
  return svg;
};

// Detections of an object detection iteration: the class, score and image filters, the counts of the shown images,
// one page of the images with their objects and detections drawn over them, and the toggles of the boxes, which redraw
// the boxes without asking the server again
Panel.explorer.drawDetections = async function (holder, run, folder, state) {
  const filters = state.detectionFilters, pageSize = 48;
  const reload = () => { state.detectionOffset = 0; Panel.explorer.drawDetections(holder, run, folder, state); };
  if (!holder.querySelector(".detection-figure")) holder.replaceChildren(Panel.loading("Reading the detections…"));
  let answer;
  try {
    answer = await Panel.api("/api/evaluation/detections", {query: {run, folder, class: filters.class,
      minimum_score: filters.minimum_score, show: filters.show, sort: filters.sort, offset: state.detectionOffset,
      limit: pageSize}});
  } catch (error) {
    holder.replaceChildren(Panel.errorBox(error));
    return;
  }

  // Filters asking the server, then the toggles of the drawn boxes
  const choice = (options, value, onchange) => {
    const select = Panel.element("select", {onchange: (event) => onchange(event.target.value)},
      options.map(([optionValue, label]) => Panel.element("option", {value: optionValue}, [label])));
    select.value = value;
    return select;
  };
  const classSelect = choice([["", "Every class"], ...answer.class_names.map((name) => [name, name])], filters.class,
    (value) => { filters.class = value; reload(); });
  const showSelect = answer.has_truth ? choice([["all", "Every image"], ["errors", "Images with an error"],
    ["missed", "Images with a missed object"], ["false_detections", "Images with a false detection"],
    ["right", "Images without error"]], filters.show, (value) => { filters.show = value; reload(); }) : null;
  const sortSelect = choice([["evaluation", "Evaluation order"], ...(answer.has_truth ? [["errors",
    "Most errors first"], ["missed", "Most missed objects first"], ["false_detections", "Most false detections first"]]
    : []), ["name", "By name"]], filters.sort, (value) => { filters.sort = value; reload(); });
  const scoreLabel = Panel.element("span", {class: "muted"}, [`score from ${filters.minimum_score.toFixed(2)}`]);
  const scoreSlider = Panel.element("input", {type: "range", class: "score-slider", min: 0, max: 0.95, step: 0.05,
    value: filters.minimum_score, title: "Detections kept from this score, matched again when released",
    oninput: (event) => { scoreLabel.textContent = `score from ${Number(event.target.value).toFixed(2)}`; },
    onchange: (event) => { filters.minimum_score = Number(event.target.value); reload(); }});
  const overlays = [];
  const redrawBoxes = () => overlays.forEach(({holder: overlayHolder, row}) => overlayHolder.replaceChildren(
    Panel.explorer.detectionBoxes(row, filters, false)));
  const toggle = (key, label) => Panel.element("label", {class: "checkbox-label"}, [Panel.element("input",
    {type: "checkbox", checked: filters[key], onchange: (event) => { filters[key] = event.target.checked;
      redrawBoxes(); }}), ` ${label}`]);
  const opacitySlider = Panel.element("input", {type: "range", class: "score-slider", min: 0.2, max: 1, step: 0.1,
    value: filters.opacity, title: "Opacity of the boxes", oninput: (event) => {
      filters.opacity = Number(event.target.value); redrawBoxes(); }});
  const toolbar = Panel.element("div", {class: "table-toolbar"}, [classSelect, showSelect, sortSelect, scoreSlider,
    scoreLabel]);
  const toggles = Panel.element("div", {class: "row", style: {gap: "14px", margin: "6px 0"}}, [
    answer.has_truth ? toggle("truth", "objects") : null, toggle("detections", "detections"),
    toggle("labels", "labels"), Panel.element("span", {class: "muted"}, ["opacity"]), opacitySlider]);
  const legendItem = (colour, text) => Panel.element("span", {style: {"--legend-colour": colour}}, [text]);
  const legend = Panel.element("div", {class: "detection-legend"}, answer.has_truth ? [
    legendItem("#addb67", "object found"), legendItem("#ffcb6b", "object missed"),
    legendItem("#82aaff", "right detection"), legendItem("#ef5350", "false detection"),
    legendItem("#9ca3af", "crowd object, or a detection on one")] : [legendItem("#82aaff", "detection")]);
  const note = answer.has_truth ? null : Panel.informationBox("No labels.json found for the evaluated split: the " +
    "detections are drawn alone.");

  // Counts of the shown images at the chosen score
  const counts = answer.counts;
  const summary = Panel.element("div", {class: "row", style: {margin: "4px 0 10px"}}, [
    Panel.element("strong", {}, [Panel.format.integer(answer.matched)]),
    Panel.element("span", {class: "muted"}, [` of ${Panel.format.integer(answer.total)} images` + (answer.has_truth
      ? ` · ${Panel.format.integer(counts.found)} of ${Panel.format.integer(counts.objects)} objects found ` +
        `(${Panel.format.percent(counts.objects ? counts.found / counts.objects : 0, 1)}), ` +
        `${Panel.format.integer(counts.missed)} missed, ${Panel.format.integer(counts.false_detections)} false ` +
        `detections at an overlap of 0.5` : "")]), Panel.element("span", {class: "spacer"})]);
  if (!answer.rows.length) {
    holder.replaceChildren(toolbar, toggles, note || "", summary, Panel.emptyState("search-x", "No image matches",
      "Choose another class or image filter."));
    return;
  }

  // One page of images, each with its boxes; a click opens the lightbox with the boxes and their labels
  const page = Math.floor(state.detectionOffset / pageSize) + 1, pages = Math.ceil(answer.matched / pageSize);
  const move = (step) => { state.detectionOffset += step * pageSize; Panel.explorer.drawDetections(holder, run, folder,
    state); };
  summary.append(Panel.element("span", {class: "muted"}, [`page ${page} of ${pages}`]),
    Panel.element("button", {class: "small", disabled: state.detectionOffset === 0, onclick: () => move(-1)},
      [Panel.icon("chevron-left"), "Previous"]),
    Panel.element("button", {class: "small", disabled: state.detectionOffset + pageSize >= answer.matched,
      onclick: () => move(1)}, ["Next", Panel.icon("chevron-right")]));
  const shownRows = answer.rows.filter((row) => row.image);
  const captionOf = (row) => `${row.file_name} · ${row.detections.length} detections` + (answer.has_truth
    ? ` · ${row.objects.length} objects · ${row.missed} missed · ${row.false_detections} false` : "");
  const gallery = Panel.element("div", {class: "gallery", style: {"--thumbnail-size": "240px"}}, answer.rows.map((row) => {
    const overlayHolder = Panel.element("div", {class: "image-overlay"}, [Panel.explorer.detectionBoxes(row, filters,
      false)]);
    overlays.push({holder: overlayHolder, row});
    const image = row.image ? Panel.element("img", {src: Panel.fileUrl(row.image), loading: "lazy", alt: row.file_name})
      : null;
    if (image) image.addEventListener("error", () => image.replaceWith(Panel.element("div", {class: "thumbnail-missing",
      title: row.image, style: {position: "absolute", inset: 0}}, [Panel.icon("image-off"), "image not found"])));
    const errors = answer.has_truth ? [row.missed ? `${row.missed} missed` : null, row.false_detections
      ? `${row.false_detections} false` : null].filter(Boolean).join(" · ") : `${row.detections.length} detections`;
    return Panel.element("figure", {class: "thumbnail", title: captionOf(row), onclick: () => {
      if (row.image) Panel.showImage(shownRows.map((shown) => shown.image), shownRows.indexOf(row),
        shownRows.map(captionOf), {overlay: (index) => Panel.explorer.detectionBoxes(shownRows[index], filters, true)});
    }}, [
      Panel.element("div", {class: "detection-figure", style: {aspectRatio: `${row.width} / ${row.height}`}},
        [image, overlayHolder]),
      Panel.element("figcaption", {}, [Panel.element("div", {class: "prediction-classes"}, [row.file_name.split("/")
        .pop()]), Panel.element("div", {class: errors && answer.has_truth ? "delta-down" : "muted"},
        [errors || "no error"])])]);
  }));
  summary.insertBefore(Panel.thumbnailSizeSlider(gallery), summary.querySelector(".spacer").nextSibling);
  holder.replaceChildren(toolbar, toggles, legend, note || "", summary, gallery);
};
