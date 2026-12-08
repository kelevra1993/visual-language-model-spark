/*
Configurations page of the control panel: the launch files of every task listed by task and folder, a new file made
from any of them, and the editor of one file: its settings with the comment written above each (a change replaces the
value on its line, every comment kept), its whole text, the check of the run it would train (run name and folder,
the checkpoint it resumes from, the problems of an invalid file, the paths a new training reads), the comparison with
another file, the backups of the overwritten versions, and its launch as a training at once or through the queue.
*/
"use strict";

// Value of a setting as shown in its field, and the YAML text written back from the field
Panel.settingFieldText = function (setting) {
  return typeof setting.value === "string" ? setting.value : setting.value_text;
};
Panel.settingYamlText = function (setting, fieldText) {
  if (typeof setting.value === "string") return fieldText === "null" ? "null" : JSON.stringify(fieldText);
  return fieldText.trim();
};

// Editor of the settings: one row per setting with its comment, filtered by a search box; the changed values kept in
// 'changes' (YAML text by dotted key)
Panel.settingsEditor = function (configuration, changes, onChange) {
  const rows = [];
  const filter = Panel.element("input", {type: "search", class: "table-filter",
    placeholder: "Filter settings (name, section, comment)"});
  const list = Panel.element("div");
  for (const setting of configuration.settings) {
    const indent = {paddingLeft: `${setting.depth * 16}px`};
    if (setting.kind === "section") {
      rows.push({setting, element: Panel.element("div", {class: "setting-section", style: indent}, [setting.key,
        setting.comment ? Panel.element("div", {class: "setting-comment"}, [setting.comment]) : null])});
      continue;
    }
    let field;
    if (setting.kind === "block") {
      field = Panel.element("span", {class: "muted"}, ["list or mapping on several lines: edit it in the Text tab"]);
    } else if (typeof setting.value === "boolean") {
      field = Panel.element("select", {}, ["True", "False"].map((option) => Panel.element("option",
        {value: option, selected: String(setting.value) === option.toLowerCase()}, [option])));
    } else if (/(folder|path|file)$/.test(setting.name) || /_folder|_path/.test(setting.name)) {
      field = Panel.pathInput({value: Panel.settingFieldText(setting) ?? "",
        mode: /folder/.test(setting.name) ? "folder" : "file"});
    } else {
      const listIdentifier = setting.choices.length ? `choices-${setting.key.replace(/\W/g, "-")}` : null;
      field = Panel.element("div", {}, [Panel.element("input", {type: "text", value: Panel.settingFieldText(setting) ?? "",
        list: listIdentifier}), listIdentifier ? Panel.element("datalist", {id: listIdentifier},
        setting.choices.map((choice) => Panel.element("option", {value: choice}))) : null]);
    }
    const input = field.input || field.querySelector?.("input") || (field.tagName === "SELECT" ? field : null);
    const row = Panel.element("div", {class: "setting-row", style: indent}, [
      Panel.element("div", {class: "setting-name", title: setting.key}, [setting.name]), field,
      setting.comment ? Panel.element("div", {class: "setting-comment"}, [setting.comment]) : null]);
    if (input) {
      const original = typeof setting.value === "boolean" ? (setting.value ? "True" : "False")
        : Panel.settingFieldText(setting) ?? "";
      const update = () => {
        if (input.value === original) delete changes[setting.key];
        else changes[setting.key] = typeof setting.value === "boolean" ? input.value
          : Panel.settingYamlText(setting, input.value);
        row.classList.toggle("changed", setting.key in changes);
        onChange();
      };
      input.addEventListener("input", update);
      input.addEventListener("change", update);
    }
    rows.push({setting, element: row});
  }
  const draw = () => {
    const words = filter.value.toLowerCase().split(/\s+/).filter(Boolean);
    list.replaceChildren(...rows.filter((row) => !words.length || words.every((word) =>
      `${row.setting.key} ${row.setting.comment}`.toLowerCase().includes(word))).map((row) => row.element));
  };
  filter.addEventListener("input", draw);
  draw();
  return Panel.element("div", {}, [filter, configuration.description ? Panel.element("p", {class: "muted"},
    [configuration.description]) : null, list]);
};

// Check of the run a configuration would train, shown in the Launch tab
Panel.renderLaunchDescription = function (holder, launch) {
  if (!launch.valid) {
    holder.replaceChildren(Panel.element("div", {class: "error-box"}, [Panel.element("strong", {},
      ["The configuration does not load:"]), Panel.element("ul", {}, launch.errors.map((error) =>
      Panel.element("li", {}, [error])))]));
    return;
  }
  holder.replaceChildren(Panel.keyValues([
    ["Status", Panel.statusBadge("valid")], ["Task", launch.task], ["Run name", Panel.element("code", {}, [launch.run_name])],
    ["Run folder", launch.run_exists ? Panel.element("a", {href: Panel.href("run", {run: launch.run_folder})},
      [launch.run_folder]) : `${launch.run_folder} (new run)`],
    ["Launch", launch.run_exists ? `resumes from checkpoint ${launch.last_checkpoint ?? "none"}` : "starts a new run"],
    ["Iterations", Panel.format.iterations(launch.number_iterations)],
    launch.active ? ["Warning", Panel.element("span", {class: "badge status-failed"},
      ["a training wrote to this run less than three minutes ago"])] : null,
  ]));
};

// Launch of a saved configuration, at once or through the queue, a run active being launched only after a confirmation
Panel.launchConfiguration = async function (path, queue) {
  try {
    const answer = await Panel.api("/api/configurations/launch", {body: {path, queue}});
    if (answer.job) Panel.showJob(answer.job);
    else Panel.toast(`Queued: ${answer.queued.title}`, "success");
  } catch (error) {
    if (error.status === 409 && await Panel.confirm("The run may be training", `${error.message} Launch anyway? Two ` +
      "trainings of one run overwrite each other's checkpoints.", "Launch anyway")) {
      const answer = await Panel.api("/api/configurations/launch", {body: {path, queue, force: true}});
      if (answer.job) Panel.showJob(answer.job);
      else Panel.toast(`Queued: ${answer.queued.title}`, "success");
    } else if (error.status !== 409) {
      Panel.toast(error.message, "error");
    }
  }
};

// Copy of a configuration under a new name in a folder, the pending changes applied to the copy
Panel.saveConfigurationAs = async function (configuration, changes) {
  const nameInput = Panel.element("input", {type: "text", value: configuration.path.split("/").pop()
    .replace(/\.yaml$/, "_copy.yaml"), style: {width: "100%"}});
  const folderField = Panel.pathInput({value: configuration.path.split("/").slice(0, -1).join("/"), mode: "folder"});
  const answer = await Panel.modal({title: "Save as a new file", content: Panel.element("div", {}, [
    Panel.element("p", {class: "muted"}, ["Folder"]), folderField, Panel.element("p", {class: "muted"}, ["File name"]),
    nameInput]), buttons: [{label: "Cancel", value: null}, {label: "Create", value: "create", kind: "primary"}]});
  if (answer !== "create") return null;
  const path = `${folderField.input.value.replace(/\/$/, "")}/${nameInput.value}`;
  const created = await Panel.api("/api/configurations/save", {body: {path, text: configuration.text, create: true}});
  if (Object.keys(changes).length) {
    await Panel.api("/api/configurations/update", {body: {path, changes, modified: created.modified}});
  }
  return path;
};

// Editor of one configuration file
Panel.renderConfigurationEditor = async function (holder, path, onSaved) {
  let configuration = await Panel.api("/api/configurations/read", {query: {path}});
  const changes = {};
  const saveButton = Panel.element("button", {class: "primary", disabled: true}, ["Save changes"]);
  const changeCount = Panel.element("span", {class: "muted"});
  const onChange = () => {
    const count = Object.keys(changes).length;
    saveButton.disabled = count === 0;
    changeCount.textContent = count ? `${count} unsaved change${count === 1 ? "" : "s"}` : "";
  };
  saveButton.addEventListener("click", async () => {
    try {
      configuration = await Panel.api("/api/configurations/update", {body: {path, changes,
        modified: configuration.modified}});
      Panel.toast(`Saved (backup ${configuration.backup.split("/").pop()}).`, "success");
      onSaved();
      Panel.renderConfigurationEditor(holder, path, onSaved);
    } catch (error) { Panel.toast(error.message, "error"); }
  });
  const launchHolder = Panel.element("div", {}, [Panel.loading("Loading the configuration as a training would…")]);
  const describe = async () => {
    try {
      Panel.renderLaunchDescription(launchHolder, await Panel.api("/api/configurations/describe", {query: {path}}));
    } catch (error) { launchHolder.replaceChildren(Panel.errorBox(error)); }
  };
  const requireSaved = () => {
    if (Object.keys(changes).length) throw new Error("Save the changes first.");
  };
  const header = Panel.element("div", {class: "row", style: {marginBottom: "10px"}}, [
    Panel.element("strong", {style: {overflowWrap: "anywhere"}}, [path]), Panel.element("span", {class: "spacer"}),
    changeCount, saveButton,
    Panel.actionButton("Save as…", async () => {
      const newPath = await Panel.saveConfigurationAs(configuration, changes);
      if (newPath) { onSaved(); Panel.navigate("configurations", {path: newPath}); }
    }),
    Panel.actionButton("Launch now", async () => { requireSaved(); await Panel.launchConfiguration(path, false); },
      {kind: "primary"}),
    Panel.actionButton("Add to queue", async () => { requireSaved(); await Panel.launchConfiguration(path, true); }),
    Panel.element("a", {class: "button", href: Panel.href("sweeps", {path})}, ["Sweep"]),
  ]);

  // Text editor of the whole file
  const textArea = Panel.element("textarea", {rows: 36, spellcheck: "false"}, [configuration.text]);
  const textTab = (panel) => panel.append(textArea, Panel.element("div", {class: "row", style: {marginTop: "8px"}}, [
    Panel.actionButton("Save the text", async () => {
      configuration = await Panel.api("/api/configurations/save", {body: {path, text: textArea.value,
        modified: configuration.modified}});
      Panel.toast("Saved.", "success");
      onSaved();
      Panel.renderConfigurationEditor(holder, path, onSaved);
    }, {kind: "primary"}), Panel.element("span", {class: "muted"}, ["The previous file is kept in the backups."])]));

  // Launch tab: the run the file trains and the check of its paths
  const pathsHolder = Panel.element("div");
  const launchTab = (panel) => {
    panel.append(Panel.card("Run trained by this file", [launchHolder], [Panel.actionButton("Check again", describe,
      {kind: "small"})]), Panel.card("Paths a new training reads", [pathsHolder], [Panel.actionButton("Check the paths",
      async () => {
        pathsHolder.replaceChildren(Panel.loading("Running check_configuration.py --check_paths…"));
        const answer = await Panel.api("/api/configurations/check_paths", {body: {path}});
        pathsHolder.replaceChildren(Panel.statusBadge(answer.valid ? "valid" : "invalid"),
          Panel.element("pre", {class: "console", html: Panel.consoleToHtml(answer.output)}));
      }, {kind: "small"})]));
    describe();
  };

  // Compare tab: the differences with another configuration or a run
  const compareHolder = Panel.element("div");
  const otherField = Panel.pathInput({mode: "file", extensions: ".yaml,.yml",
    placeholder: "Another configuration (a launch file or the training_configuration.yaml of a run)"});
  const compareTab = (panel) => panel.append(Panel.element("div", {class: "row"}, [otherField,
    Panel.actionButton("Compare", async () => {
      const answer = await Panel.api("/api/configurations/compare", {query: {first: path, second: otherField.input.value}});
      compareHolder.replaceChildren(Panel.table({columns: [{title: "Setting", value: (change) => change.key},
        {title: "This file", value: (change) => change.first, class: "wrap"},
        {title: "Other file", value: (change) => change.second, class: "wrap"}], rows: answer.changes,
      emptyText: "The two files hold the same settings."}));
    })]), compareHolder);

  // Backups tab: the versions overwritten from the panel
  const backupsTab = async (panel) => {
    const name = path.split("/").pop();
    const backups = (await Panel.api("/api/configurations/backups")).backups.filter((backup) => backup.name.endsWith(name));
    panel.append(Panel.table({columns: [{title: "Backup", value: (backup) => backup.name},
      {title: "Saved", value: (backup) => backup.modified, render: (backup) => Panel.format.date(backup.modified)},
      {title: "", render: (backup) => Panel.element("div", {class: "row"}, [
        Panel.element("button", {class: "small", onclick: () => Panel.showTextFile(backup.path)}, ["Open"]),
        Panel.actionButton("Differences", async () => {
          const answer = await Panel.api("/api/configurations/compare", {query: {first: backup.path, second: path}});
          Panel.modal({title: `${backup.name} → current file`, wide: true, content: Panel.table({columns: [
            {title: "Setting", value: (change) => change.key}, {title: "Backup", value: (change) => change.first},
            {title: "Current", value: (change) => change.second}], rows: answer.changes})});
        }, {kind: "small"})])}],
    rows: backups, emptyText: "No backup: the file was never overwritten from the panel."}));
  };
  holder.replaceChildren(header, Panel.tabs([
    {id: "settings", title: "Settings", render: (panel) => panel.append(Panel.settingsEditor(configuration, changes,
      onChange))},
    {id: "text", title: "Text", render: textTab},
    {id: "launch", title: "Check And Launch", render: launchTab},
    {id: "compare", title: "Compare", render: compareTab},
    {id: "backups", title: "Backups", render: backupsTab},
  ], Panel.readRoute().parameters));
};

Panel.registerPage({
  id: "configurations", section: "build", title: "Configurations", order: 1, icon: "file-cog",
  description: "Edit, check and launch the launch files of every task.",
  async render(container, parameters) {
    const listHolder = Panel.element("div", {class: "file-list"}, [Panel.loading()]);
    const editorHolder = Panel.element("div", {}, [Panel.element("p", {class: "muted"},
      ["Choose a configuration on the left, or make a new one from any of them."])]);
    const search = Panel.element("input", {type: "search", class: "table-filter", placeholder: "Filter files"});
    const taskSelect = Panel.element("select");
    let files = [];
    const drawList = () => {
      const words = search.value.toLowerCase().split(/\s+/).filter(Boolean);
      const shown = files.filter((file) => (!taskSelect.value || file.task === taskSelect.value) &&
        words.every((word) => `${file.folder}/${file.name} ${file.task}`.toLowerCase().includes(word)));
      const groups = {};
      for (const file of shown) (groups[`${file.task} · ${file.folder.replace("vision_training/configurations/", "")}`] ||= [])
        .push(file);
      listHolder.replaceChildren(...Object.keys(groups).sort().flatMap((group) => [
        Panel.element("div", {class: "file-group-title"}, [group]),
        ...groups[group].map((file) => Panel.element("div", {class: "file-entry" + (file.path === parameters.path
          ? " active" : ""), onclick: () => Panel.navigate("configurations", {path: file.path})}, [file.name,
          Panel.element("div", {class: "muted"}, [`modified ${Panel.format.ago(file.modified)}`])]))]));
    };
    const loadList = async () => {
      files = (await Panel.api("/api/configurations/list")).files;
      const tasks = [...new Set(files.map((file) => file.task))].sort();
      const chosenTask = taskSelect.value;
      taskSelect.replaceChildren(Panel.element("option", {value: ""}, ["All tasks"]), ...tasks.map((task) =>
        Panel.element("option", {value: task, selected: task === chosenTask}, [task])));
      drawList();
    };
    search.addEventListener("input", drawList);
    taskSelect.addEventListener("change", drawList);
    container.append(Panel.element("div", {class: "columns"}, [
      Panel.element("div", {class: "column-side"}, [Panel.card("Launch files", [
        Panel.element("div", {class: "row"}, [taskSelect]), search, listHolder])]),
      Panel.element("div", {class: "column-main"}, [Panel.card(null, [editorHolder])])]));
    await loadList();
    if (parameters.path) {
      try {
        await Panel.renderConfigurationEditor(editorHolder, parameters.path, loadList);
      } catch (error) {
        editorHolder.replaceChildren(Panel.errorBox(error));
      }
    }
  },
});
