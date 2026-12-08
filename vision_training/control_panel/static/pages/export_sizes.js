/*
Export Sizes page of the control panel: the size of every file the models of some configurations would be turned into
(PyTorch weights, TorchScript, ONNX, TensorRT engines, training checkpoint), estimated on the CPU before any training
by scripts/deployment/estimate_export_sizes.py (export_size_explorer.py): launch files chosen one by one, the model
size files of a task added at once, or variants of one launch file (other image sizes, widths), compared side by side
with a bar per size; the earlier estimates are listed below.
*/
"use strict";

// Size of one format as the Export Sizes panel prints it, in megabytes of 10^6 bytes, a range for the TensorRT engines
Panel.formatEstimatedSize = function (row) {
  if (row.lowest_bytes === null || row.lowest_bytes === undefined) return "failed";
  const megabytes = (bytes) => (bytes / 1e6).toFixed(2);
  return row.highest_bytes !== row.lowest_bytes
    ? `${megabytes(row.lowest_bytes)} – ${megabytes(row.highest_bytes)} MB` : `${megabytes(row.lowest_bytes)} MB`;
};

// Comparison of the estimated configurations: one column per configuration, one row per format with a bar scaled to
// the largest size of the row, then the errors of the configurations that could not be estimated
Panel.renderSizeComparison = function (estimate) {
  const records = estimate.records;
  const labels = estimate.configurations.map((configuration) => configuration.label);
  if (!records.length) return Panel.element("p", {class: "muted"}, ["No configuration estimated yet."]);
  const formats = [...new Set(records.flatMap((record) => record.rows.map((row) => row.label)))];
  const headerRows = [
    ["Task", (record) => record.task || "–"], ["Image size", (record) => record.image_size ?? "–"],
    ["Exported parameters", (record) => Panel.format.integer(record.exported_parameters)],
    ["Total parameters", (record) => Panel.format.integer(record.total_parameters)]];
  const table = Panel.element("table", {class: "data-table size-comparison"}, [
    Panel.element("thead", {}, [Panel.element("tr", {}, [Panel.element("th", {}, ["Format"]),
      ...records.map((record, index) => Panel.element("th", {title: record.configuration_path}, [labels[index]]))])]),
    Panel.element("tbody", {}, [
      ...headerRows.map(([title, value]) => Panel.element("tr", {class: "muted"}, [Panel.element("td", {}, [title]),
        ...records.map((record) => Panel.element("td", {class: "numeric"}, [String(value(record))]))])),
      ...formats.map((format) => {
        const rows = records.map((record) => record.rows.find((row) => row.label === format) || null);
        const largest = Math.max(...rows.map((row) => row?.highest_bytes || 0), 1);
        return Panel.element("tr", {}, [Panel.element("td", {}, [format]), ...rows.map((row) => Panel.element("td",
          {class: "numeric"}, row ? [Panel.formatEstimatedSize(row), Panel.element("div", {class: "size-bar"}, [
            Panel.element("span", {style: {width: `${100 * (row.highest_bytes || 0) / largest}%`}})]),
          Panel.element("div", {class: "muted small-text"}, [row.method])] : ["–"]))]);
      })])]);
  const errors = records.flatMap((record, index) => record.errors.map((error) => `${labels[index]}: ${error}`));
  return Panel.element("div", {}, [Panel.element("div", {class: "table-scroll"}, [table]),
    ...errors.map((error) => Panel.element("p", {class: "error-text"}, [error]))]);
};

// Result of an estimate, followed until its records are complete or its job ended
Panel.followEstimate = function (holder, identifier) {
  const render = async () => {
    const estimate = await Panel.api("/api/export_sizes/estimate", {query: {identifier}});
    const running = !estimate.complete && ["running", "starting"].includes(estimate.job_status);
    holder.replaceChildren(Panel.element("p", {class: "muted"}, [
      `${estimate.records.length} of ${estimate.configurations.length} configurations estimated · job ` +
      `${estimate.job_status}`]), Panel.renderSizeComparison(estimate));
    if (running) setTimeout(() => { if (document.body.contains(holder)) render(); }, 2000);
  };
  render().catch((error) => holder.replaceChildren(Panel.errorBox(error)));
};

Panel.registerPage({
  id: "export-sizes", section: "deploy", title: "Export Sizes", order: 2, icon: "ruler",
  description: "The size of a model in every export format, before training or exporting it.",
  async render(container, parameters) {
    // Configuration files, one path field each
    const pathsHolder = Panel.element("div");
    const pathFields = [];
    const addPath = (value = "") => {
      const field = Panel.pathInput({value, mode: "file", extensions: ".yaml,.yml", placeholder: "Configuration file"});
      const row = Panel.element("div", {class: "row", style: {marginBottom: "6px"}}, [field,
        Panel.element("button", {class: "small", onclick: () => { pathFields.splice(pathFields.indexOf(field), 1);
          row.remove(); }}, ["Remove"])]);
      field.style.flex = "1";
      pathFields.push(field);
      pathsHolder.append(row);
    };
    (parameters.path ? [parameters.path] : []).forEach((path) => addPath(path));
    if (!pathFields.length) addPath();

    // The model size files of a task (small, medium, large) added at once
    const files = (await Panel.api("/api/configurations/list")).files;
    const tasks = [...new Set(files.map((file) => file.task).filter(Boolean))].sort();
    const taskSelect = Panel.element("select", {}, tasks.map((task) => Panel.element("option", {value: task}, [task])));
    const addTaskFiles = () => {
      const taskFiles = files.filter((file) => file.task === taskSelect.value && /_model\.ya?ml$/.test(file.path));
      if (!taskFiles.length) { Panel.toast(`No *_model.yaml launch file for ${taskSelect.value}.`); return; }
      pathFields.filter((field) => !field.input.value).forEach((field) => field.closest(".row").remove());
      pathFields.splice(0, pathFields.length, ...pathFields.filter((field) => field.input.value));
      taskFiles.forEach((file) => addPath(file.path));
    };

    // Variants of one launch file
    const variantBase = Panel.pathInput({value: "", mode: "file", extensions: ".yaml,.yml",
      placeholder: "Launch file varied (optional)"});
    const variantMode = Panel.element("select", {}, [Panel.element("option", {value: "grid"}, ["every combination"]),
      Panel.element("option", {value: "paired"}, ["values taken together"])]);
    const variantRows = [];
    const variantHolder = Panel.element("div");
    const addVariantRow = (key = "", values = "") => {
      const keyInput = Panel.element("input", {type: "text", value: key, placeholder: "Setting, e.g. Data.image_settings.size"});
      const valuesInput = Panel.element("input", {type: "text", value: values,
        placeholder: "Values separated by commas, e.g. 256, 512, 1024"});
      const entry = {keyInput, valuesInput};
      const row = Panel.element("div", {class: "sweep-setting"}, [keyInput, valuesInput,
        Panel.element("button", {class: "small", onclick: () => { variantRows.splice(variantRows.indexOf(entry), 1);
          row.remove(); }}, ["Remove"])]);
      variantRows.push(entry);
      variantHolder.append(row);
    };
    addVariantRow("Data.image_settings.size", "");

    const resultHolder = Panel.element("div");
    const estimate = async () => {
      const settings = Object.fromEntries(variantRows.filter((row) => row.keyInput.value.trim() &&
        row.valuesInput.value.trim()).map((row) => [row.keyInput.value.trim(),
        row.valuesInput.value.split(",").map((value) => value.trim()).filter(Boolean)]));
      const answer = await Panel.api("/api/export_sizes/estimate", {body: {
        paths: pathFields.map((field) => field.input.value.trim()).filter(Boolean),
        variant_base_path: variantBase.input.value.trim() || null, settings, mode: variantMode.value}});
      const comparison = Panel.element("div");
      resultHolder.replaceChildren(Panel.jobConsole(answer.job.job_identifier, {height: "220px"}), comparison);
      Panel.followEstimate(comparison, answer.identifier);
      renderEarlier();
    };
    container.append(Panel.card("Configurations", [
      Panel.element("p", {class: "muted"}, ["The models are built on the CPU with random weights, which give the " +
        "sizes of the trained ones; nothing is trained nor written into the runs."]),
      pathsHolder,
      Panel.element("div", {class: "row", style: {marginTop: "6px"}}, [
        Panel.element("button", {class: "small", onclick: () => addPath()}, ["Add a file"]),
        Panel.element("span", {class: "muted"}, ["or the model size files of"]), taskSelect,
        Panel.element("button", {class: "small", onclick: addTaskFiles}, ["Add them"])]),
      Panel.element("h3", {}, ["Variants of one launch file"]),
      Panel.element("div", {class: "row", style: {marginBottom: "6px"}}, [variantBase, variantMode]),
      variantHolder,
      Panel.element("div", {class: "row", style: {marginTop: "6px"}}, [
        Panel.element("button", {class: "small", onclick: () => addVariantRow()}, ["Add a setting"]),
        Panel.element("span", {class: "spacer"}), Panel.actionButton("Estimate", estimate, {kind: "primary"})]),
    ]), Panel.card("Sizes", [resultHolder]));
    variantBase.style.flex = "1";
    if (parameters.estimate) Panel.followEstimate(resultHolder, parameters.estimate);
    else resultHolder.append(Panel.element("p", {class: "muted"}, ["Choose configurations, then Estimate."]));

    // Estimates made before
    const earlierHolder = Panel.element("div", {}, [Panel.loading()]);
    container.append(Panel.card("Earlier estimates", [earlierHolder]));
    const renderEarlier = async () => {
      const estimates = (await Panel.api("/api/export_sizes/list")).estimates;
      earlierHolder.replaceChildren(Panel.table({columns: [
        {title: "Created", value: (estimate) => estimate.created, render: (estimate) => Panel.format.date(estimate.created)},
        {title: "Configurations", class: "wrap", value: (estimate) => estimate.configurations.map((configuration) =>
          configuration.label).join(", ")},
      ], rows: estimates, emptyText: "No estimate yet.", onRowClick: (estimate) => {
        const comparison = Panel.element("div");
        resultHolder.replaceChildren(comparison);
        Panel.followEstimate(comparison, estimate.identifier);
        resultHolder.scrollIntoView({behavior: "smooth"});
      }}));
    };
    renderEarlier();
  },
});
