/*
Sweeps page of the control panel: a hyperparameter sweep built from one launch file (the settings swept and their
values, every combination or the values taken together), its launches previewed with the run each trains, its files
written into a sweep folder, and all of them added to the training queue; the sweeps written before are listed with
their launches.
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
      placeholder: "Base launch file"});
    const nameInput = Panel.element("input", {type: "text", placeholder: "Sweep name (letters, digits, '-', '.')",
      value: `sweep-${new Date().toISOString().slice(0, 10)}`});
    const modeSelect = Panel.element("select", {}, [
      Panel.element("option", {value: "grid"}, ["every combination (grid)"]),
      Panel.element("option", {value: "paired"}, ["values taken together (paired)"])]);
    const settingsHolder = Panel.element("div");
    const settingRows = [];
    let settingKeys = [];
    const addSettingRow = (key = "", values = "") => {
      const keyInput = Panel.element("input", {type: "text", value: key, list: "sweep-setting-keys",
        placeholder: "Setting, e.g. ExperimentConfiguration.learning_rate"});
      const valuesInput = Panel.element("input", {type: "text", value: values,
        placeholder: "Values separated by commas, as YAML, e.g. 1e-3, 3e-4, 1e-4"});
      const row = Panel.element("div", {class: "sweep-setting"}, [keyInput, valuesInput,
        Panel.element("button", {class: "small", onclick: () => {
          settingRows.splice(settingRows.indexOf(entry), 1); row.remove(); }}, ["Remove"])]);
      const entry = {keyInput, valuesInput};
      settingRows.push(entry);
      settingsHolder.append(row);
    };
    const keysList = Panel.element("datalist", {id: "sweep-setting-keys"});
    const loadKeys = async () => {
      if (!baseField.input.value) return;
      try {
        const configuration = await Panel.api("/api/configurations/read", {query: {path: baseField.input.value}});
        settingKeys = configuration.settings.filter((setting) => setting.kind === "value");
        keysList.replaceChildren(...settingKeys.map((setting) => Panel.element("option", {value: setting.key},
          [setting.value_text])));
      } catch (error) { Panel.toast(error.message, "error"); }
    };
    baseField.input.addEventListener("change", loadKeys);
    const readSweep = () => ({base_path: baseField.input.value, sweep_name: nameInput.value, mode: modeSelect.value,
      settings: Object.fromEntries(settingRows.filter((row) => row.keyInput.value.trim()).map((row) => [
        row.keyInput.value.trim(), row.valuesInput.value.split(",").map((value) => value.trim()).filter(Boolean)]))});
    const resultHolder = Panel.element("div");
    addSettingRow("ExperimentConfiguration.learning_rate", "");
    container.append(Panel.card("New sweep", [
      Panel.element("div", {class: "form-row-grid"}, [
        Panel.element("p", {class: "muted"}, ["Base launch file"]), baseField,
        Panel.element("p", {class: "muted"}, ["Name and combinations"]), Panel.element("div", {class: "row"},
          [nameInput, modeSelect]),
        Panel.element("p", {class: "muted"}, ["Swept settings"]), settingsHolder, keysList]),
      Panel.element("div", {class: "row", style: {marginTop: "10px"}}, [
        Panel.element("button", {class: "small", onclick: () => addSettingRow()}, ["Add a setting"]),
        Panel.element("span", {class: "spacer"}),
        Panel.actionButton("Preview", async () => {
          resultHolder.replaceChildren(Panel.loading("Checking every launch as a training would load it…"));
          const answer = await Panel.api("/api/sweeps/preview", {body: readSweep()});
          resultHolder.replaceChildren(Panel.sweepLaunchesTable(answer.launches));
        }),
        Panel.actionButton("Write the files", async () => {
          const answer = await Panel.api("/api/sweeps/create", {body: readSweep()});
          resultHolder.replaceChildren(Panel.element("p", {}, [`Written into ${answer.output_folder}.`]),
            Panel.sweepLaunchesTable(answer.launches), Panel.element("div", {class: "row", style: {marginTop: "8px"}}, [
              Panel.actionButton("Queue them all", () => Panel.queueSweep(answer.launches.filter((launch) =>
                launch.launch.valid).map((launch) => launch.path)), {kind: "primary"})]));
          renderSweeps();
        }, {kind: "primary"})]),
      resultHolder]));
    await loadKeys();

    // Sweeps written before
    const sweepsHolder = Panel.element("div", {}, [Panel.loading()]);
    container.append(Panel.card("Sweeps written", [sweepsHolder]));
    const renderSweeps = async () => {
      const sweeps = (await Panel.api("/api/sweeps/list")).sweeps;
      sweepsHolder.replaceChildren(...(sweeps.length ? sweeps.map((sweep) => Panel.element("details", {class: "card"}, [
        Panel.element("summary", {class: "card-header"}, [Panel.element("h2", {}, [`${sweep.sweep_name} · ` +
          `${sweep.launches.length} launches · ${sweep.created}`])]),
        Panel.element("div", {class: "card-body"}, [Panel.element("p", {class: "muted"}, [`Base ${sweep.base_path}, ` +
          `folder ${sweep.folder}`]), Panel.sweepLaunchesTable(sweep.launches),
          Panel.element("div", {class: "row", style: {marginTop: "8px"}}, [Panel.actionButton("Queue them all", () =>
            Panel.queueSweep(sweep.launches.map((launch) => launch.path)), {kind: "small"})])])]))
        : [Panel.element("p", {class: "muted"}, ["No sweep written yet."])]));
    };
    renderSweeps();
  },
});
