/*
Sweeps page of the control panel: a hyperparameter sweep built from one launch file (the settings swept and their
values, every combination or the values taken together), its launches previewed with the run each trains, its files
written into a sweep folder, and all of them added to the training queue; the sweeps written before are listed with
their launches and their results (the best test score of the run of every launch, the best first).
*/
"use strict";

// Table of the launches of a sweep: the values of every swept setting and the run trained
Panel.sweepLaunchesTable = function (launches) {
  const keys = launches.length ? Object.keys(launches[0].values) : [];
  return Panel.table({columns: [
    {title: "#", render: (launch) => String(launches.indexOf(launch) + 1)},
    ...keys.map((key) => ({title: key.split(".").pop(), value: (launch) => launch.values[key]})),
    {title: "Status", render: (launch) => launch.launch ? Panel.statusBadge(launch.launch.valid ? "valid" : "invalid") : ""},
    {title: "Run", value: (launch) => launch.launch?.run_name || launch.launch?.errors?.join(" | ") || launch.run_folder,
      class: "wrap", render: (launch) => launch.launch && !launch.launch.valid
        ? Panel.element("span", {class: "muted"}, [launch.launch.errors.join(" | ")])
        : Panel.element("span", {}, [(launch.launch?.run_name || launch.run_folder || "").split("/").pop(),
          launch.launch?.run_exists ? Panel.element("span", {class: "muted"}, [" (exists: resumes)"]) : ""])},
  ], rows: launches});
};

// Results of a sweep: the best test score of the run of every launch as bars sorted from the best, the values of its
// swept settings beside it, its last score, progress and activity; the launches whose run has no score yet after them
Panel.sweepResults = async function (holder, sweep) {
  holder.replaceChildren(Panel.loading("Reading the runs of the sweep…"));
  const answer = await Panel.api("/api/sweeps/results", {query: {folder: sweep.folder}});
  const scored = answer.results.filter((result) => result.summary?.headline.best_value != null)
    .sort((first, second) => second.summary.headline.best_value - first.summary.headline.best_value);
  const waiting = answer.results.filter((result) => !scored.includes(result));
  if (!scored.length) {
    holder.replaceChildren(Panel.emptyState("hourglass", "No score yet", `${answer.results.filter((result) =>
      result.summary).length} of ${answer.results.length} runs started. The test score of each run appears here ` +
      "after its first evaluation."));
    return;
  }
  const metric = scored[0].summary.headline.metric;
  const bestValues = scored.map((result) => result.summary.headline.best_value);
  const lowest = Math.min(...bestValues), highest = Math.max(...bestValues);
  // Bars from a floor under the lowest score, so that close scores stay apart
  const floor = Math.max(0, lowest - (highest - lowest || Math.abs(highest) * 0.1 || 1) * 0.5);
  const valuesText = (result) => Object.entries(result.values).map(([key, value]) =>
    `${key.split(".").pop()} ${value}`).join(" · ");
  const rows = [...scored, ...waiting].map((result, index) => {
    const summary = result.summary, best = summary?.headline.best_value;
    const share = best == null ? 0 : (best - floor) / ((highest - floor) || 1);
    return Panel.element("div", {class: "sweep-result" + (index === 0 ? " best" : "")}, [
      Panel.element("div", {class: "sweep-result-values", title: result.path}, [valuesText(result)]),
      Panel.element("div", {class: "sweep-result-bar"}, [best == null ? Panel.element("span", {class: "muted"},
        [summary ? "no evaluation yet" : "not started"]) : Panel.element("span", {class: "sweep-result-fill",
        style: {width: `${Math.max(2, share * 100)}%`}})]),
      Panel.element("strong", {class: "numeric"}, [best == null ? "" : Panel.formatHeadline(metric, best)]),
      Panel.element("span", {class: "muted numeric", title: "Last test score"}, [summary?.headline.last_value == null
        ? "" : `last ${Panel.formatHeadline(metric, summary.headline.last_value)}`]),
      Panel.element("span", {class: "muted"}, [!summary ? "" : summary.active ? Panel.statusBadge("active")
        : summary.number_iterations && summary.number_iterations < 1e9 ? `${Panel.format.integer(summary.last_checkpoint ||
          0)} / ${Panel.format.integer(summary.number_iterations)}` : Panel.format.integer(summary.last_checkpoint || 0)]),
      result.run_folder && summary ? Panel.element("a", {href: Panel.href("run", {run: result.run_folder})}, ["run"])
        : Panel.element("span")]);
  });
  const compared = scored.map((result) => result.run_folder);
  holder.replaceChildren(Panel.element("div", {class: "row", style: {marginBottom: "8px"}}, [
    Panel.element("span", {class: "muted"}, [`Best ${metric} of the test evaluations of every run, the best first; ` +
      `${scored.length} of ${answer.results.length} runs scored.`]), Panel.element("span", {class: "spacer"}),
    Panel.element("button", {class: "small", onclick: () => { Panel.writeComparedRuns(compared);
      Panel.navigate("compare"); }}, [Panel.icon("git-compare"), "Compare these runs"])]),
  Panel.element("div", {class: "sweep-results"}, rows));
};

// Queue of every launch of a sweep
Panel.queueSweep = async function (paths) {
  if (!await Panel.confirm("Queue the sweep", `Add the ${paths.length} launches to the training queue? They start a ` +
    "few at a time, as the queue settings allow.", "Queue", "primary")) return;
  for (const path of paths) await Panel.api("/api/configurations/launch", {body: {path, queue: true}});
  Panel.toast(`${paths.length} launches queued.`, "success");
};

Panel.registerPage({
  id: "sweeps", section: "build", title: "Sweeps", order: 2, icon: "sliders-horizontal",
  description: "One launch file per combination of setting values, queued in one go.",
  async render(container, parameters) {
    const baseField = Panel.pathInput({value: parameters.path || "", mode: "file", extensions: ".yaml,.yml",
      suggestions: "configurations", placeholder: "Choose the launch file the sweep starts from"});
    const nameInput = Panel.element("input", {type: "text", placeholder: "Sweep name (letters, digits, '-', '.')",
      value: `sweep-${new Date().toISOString().slice(0, 10)}`});
    const modeSelect = Panel.segmented([
      {value: "grid", label: "Every combination", icon: "grid-3x3", title: "One launch per combination of the values " +
        "of the settings (grid)"},
      {value: "paired", label: "Values taken together", icon: "link", title: "The n-th values of every setting in " +
        "the same launch (paired); every setting needs as many values"}], "grid", () => {});
    const settingsHolder = Panel.element("div");
    const settingRows = [];
    let keyOptions = [];

    // One row per swept setting: a dropdown of the settings of the base file (their current value shown) and the
    // values tried, as YAML separated by commas
    const addSettingRow = (key = "", values = "") => {
      const keyField = Panel.combobox({value: key, options: keyOptions, monospace: true, emptyText: "Choose the " +
        "base launch file first", placeholder: "Setting, e.g. ExperimentConfiguration.learning_rate"});
      const valuesInput = Panel.element("input", {type: "text", value: values,
        placeholder: "Values separated by commas, as YAML, e.g. 1e-3, 3e-4, 1e-4"});
      const describeCurrent = () => {
        const current = keyOptions.find((option) => option.value === keyField.input.value.trim());
        valuesInput.placeholder = current ? `Values separated by commas (now ${current.detail})`
          : "Values separated by commas, as YAML, e.g. 1e-3, 3e-4, 1e-4";
      };
      keyField.input.addEventListener("change", describeCurrent);
      const row = Panel.element("div", {class: "sweep-setting"}, [keyField, valuesInput,
        Panel.element("button", {class: "icon-button", title: "Remove this setting", onclick: () => {
          settingRows.splice(settingRows.indexOf(entry), 1); row.remove(); }}, [Panel.icon("trash-2")])]);
      const entry = {keyInput: keyField.input, valuesInput, keyField, describeCurrent};
      settingRows.push(entry);
      settingsHolder.append(row);
    };
    const loadKeys = async () => {
      if (!baseField.input.value) return;
      try {
        const configuration = await Panel.api("/api/configurations/read", {query: {path: baseField.input.value}});
        keyOptions = configuration.settings.filter((setting) => setting.kind === "value").map((setting) => ({
          value: setting.key, label: setting.key.split(".").slice(1).join("."), group: setting.key.split(".")[0],
          detail: setting.value_text}));
        for (const row of settingRows) { row.keyField.setOptions(keyOptions); row.describeCurrent(); }
      } catch (error) { Panel.toast(error.message, "error"); }
    };
    baseField.input.addEventListener("change", loadKeys);
    const readSweep = () => ({base_path: baseField.input.value, sweep_name: nameInput.value, mode: modeSelect.getValue(),
      settings: Object.fromEntries(settingRows.filter((row) => row.keyInput.value.trim()).map((row) => [
        row.keyInput.value.trim(), row.valuesInput.value.split(",").map((value) => value.trim()).filter(Boolean)]))});
    const resultHolder = Panel.element("div");
    addSettingRow("ExperimentConfiguration.learning_rate", "");
    container.append(Panel.card("New sweep", [
      Panel.informationBox("A sweep writes one launch file per combination of setting values into a folder of its " +
        "own, checks each one as a training would load it, and can add them all to the training queue."),
      Panel.element("div", {class: "form-row-grid"}, [
        Panel.element("label", {}, ["Base launch file"]), baseField,
        Panel.element("label", {}, ["Sweep name"]), nameInput,
        Panel.element("label", {}, ["Combinations"]), Panel.element("div", {}, [modeSelect]),
        Panel.element("label", {style: {alignSelf: "start", paddingTop: "8px"}}, ["Swept settings"]),
        Panel.element("div", {}, [settingsHolder, Panel.element("button", {class: "small ghost",
          onclick: () => addSettingRow()}, [Panel.icon("plus"), "Add a setting"])])]),
      Panel.element("div", {class: "launch-bar"}, [
        Panel.element("span", {class: "spacer"}),
        Panel.actionButton("Preview", async () => {
          resultHolder.replaceChildren(Panel.loading("Checking every launch as a training would load it…"));
          const answer = await Panel.api("/api/sweeps/preview", {body: readSweep()});
          resultHolder.replaceChildren(Panel.sweepLaunchesTable(answer.launches));
        }, {icon: "eye"}),
        Panel.actionButton("Write the files", async () => {
          const answer = await Panel.api("/api/sweeps/create", {body: readSweep()});
          resultHolder.replaceChildren(Panel.element("p", {}, [`Written into ${answer.output_folder}.`]),
            Panel.sweepLaunchesTable(answer.launches), Panel.element("div", {class: "row", style: {marginTop: "8px"}}, [
              Panel.actionButton("Queue them all", () => Panel.queueSweep(answer.launches.filter((launch) =>
                launch.launch.valid).map((launch) => launch.path)), {kind: "primary"})]));
          renderSweeps();
        }, {kind: "primary", icon: "file-plus"})]),
      resultHolder], [], {icon: "sliders-horizontal"}));
    await loadKeys();

    // Sweeps written before
    const sweepsHolder = Panel.element("div", {}, [Panel.loading()]);
    container.append(Panel.card("Sweeps written", [sweepsHolder], [], {icon: "folder-open"}));
    // Results of a sweep read when it is opened
    const resultsHolderOf = (sweep) => {
      const holder = Panel.element("div", {class: "sweep-results-holder"});
      holder.dataset.folder = sweep.folder;
      return holder;
    };
    sweepsHolder.addEventListener("toggle", (event) => {
      const holder = event.target.querySelector(".sweep-results-holder");
      if (event.target.open && holder && !holder.childElementCount) {
        Panel.sweepResults(holder, {folder: holder.dataset.folder}).catch((error) =>
          holder.replaceChildren(Panel.errorBox(error)));
      }
    }, true);
    const renderSweeps = async () => {
      const sweeps = (await Panel.api("/api/sweeps/list")).sweeps;
      sweepsHolder.replaceChildren(...(sweeps.length ? sweeps.map((sweep) => Panel.element("details", {class: "card"}, [
        Panel.element("summary", {class: "card-header"}, [Panel.element("h2", {}, [`${sweep.sweep_name} · ` +
          `${sweep.launches.length} launches · ${sweep.created}`])]),
        Panel.element("div", {class: "card-body"}, [Panel.element("p", {class: "muted"}, [`Base ${sweep.base_path}, ` +
          `folder ${sweep.folder}`]), Panel.element("h3", {}, ["Results"]), resultsHolderOf(sweep),
          Panel.element("h3", {}, ["Launches"]), Panel.sweepLaunchesTable(sweep.launches),
          Panel.element("div", {class: "row", style: {marginTop: "8px"}}, [Panel.actionButton("Queue them all", () =>
            Panel.queueSweep(sweep.launches.map((launch) => launch.path)), {kind: "small", icon: "list-plus"})])])]))
        : [Panel.emptyState("sliders-horizontal", "No sweep written yet", "Choose a base launch file above, the " +
          "settings to vary and their values, then preview and write the files.")]));
    };
    renderSweeps();
  },
});
