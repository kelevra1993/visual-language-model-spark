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

// Editor of the settings: one row per setting with its comment, filtered by a search box, with a bar of the sections
// to jump to; a setting whose comment names its choices is a dropdown, the run folder a part starts from a dropdown of
// the runs and shared models, any other value still typed; the changed values kept in 'changes' (YAML text by key)
Panel.settingsEditor = function (configuration, changes, onChange) {
  const rows = [];
  const filter = Panel.searchField("Search the settings (name, section, comment)", () => draw(), {width: "420px"});
  const shownCount = Panel.element("span", {class: "muted", style: {fontSize: "12px"}});
  const changedOnly = Panel.element("input", {type: "checkbox", onchange: () => draw()});
  const changedOnlyLabel = Panel.element("label", {class: "checkbox-label", title: "Show only the settings changed " +
    "and not saved yet"}, [changedOnly, ` only changed (${Object.keys(changes).length})`]);
  const list = Panel.element("div");
  const sectionElements = {};
  for (const setting of configuration.settings) {
    const indent = {paddingLeft: `${setting.depth * 16}px`};
    if (setting.kind === "section") {
      const element = Panel.element("div", {class: "setting-section", style: indent}, [setting.key,
        setting.comment ? Panel.element("div", {class: "setting-comment"}, [setting.comment]) : null]);
      if (setting.depth === 0) sectionElements[setting.key] = element;
      rows.push({setting, element});
      continue;
    }
    let field;
    if (setting.kind === "block") {
      field = Panel.element("span", {class: "muted"}, ["list or mapping on several lines: edit it in the Text tab"]);
    } else if (typeof setting.value === "boolean") {
      field = Panel.element("select", {}, ["True", "False"].map((option) => Panel.element("option",
        {value: option, selected: String(setting.value) === option.toLowerCase()}, [option])));
    } else if (/(^|\.)pretrained\.experiment_folder$|teacher_experiment_folder$/.test(setting.key)) {
      field = Panel.pathInput({value: Panel.settingFieldText(setting) ?? "", mode: "folder", suggestions: "pretrained",
        placeholder: "null: no weights loaded; choose a run or a shared pretrained model"});
    } else if (/(folder|path|file)$/.test(setting.name) || /_folder|_path/.test(setting.name)) {
      field = Panel.pathInput({value: Panel.settingFieldText(setting) ?? "",
        mode: /folder/.test(setting.name) ? "folder" : "file"});
    } else if (setting.choices.length) {
      field = Panel.combobox({value: Panel.settingFieldText(setting) ?? "", options: setting.choices.map((choice) =>
        ({value: choice})), emptyText: "No choice named by the comment"});
    } else {
      field = Panel.element("div", {}, [Panel.element("input", {type: "text",
        value: Panel.settingFieldText(setting) ?? ""})]);
    }
    const input = field.input || field.querySelector?.("input") || (field.tagName === "SELECT" ? field : null);
    const resetButton = Panel.element("button", {type: "button", class: "small ghost setting-reset",
      title: "Put back the value of the file"}, [Panel.icon("rotate-ccw"), "Reset"]);
    const row = Panel.element("div", {class: "setting-row", style: indent}, [
      Panel.element("div", {class: "setting-name", title: setting.key}, [setting.name, resetButton]), field,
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
        changedOnlyLabel.lastChild.textContent = ` only changed (${Object.keys(changes).length})`;
      };
      input.addEventListener("input", update);
      input.addEventListener("change", update);
      resetButton.addEventListener("click", () => {
        input.value = original;
        update();
        if (changedOnly.checked) draw();
      });
    }
    rows.push({setting, element: row});
  }
  const draw = () => {
    const words = filter.input.value.toLowerCase().split(/\s+/).filter(Boolean);
    const shown = rows.filter((row) => (!changedOnly.checked || row.setting.key in changes) && (!words.length ||
      words.every((word) => `${row.setting.key} ${row.setting.comment}`.toLowerCase().includes(word))));
    list.replaceChildren(...(shown.length ? shown.map((row) => row.element) : [changedOnly.checked && !words.length
      ? Panel.emptyState("circle-check", "No unsaved change", "Every setting holds the value of the file.")
      : Panel.emptyState("search-x", "No setting matches", "Search another word of its name, section or comment.")]));
    const settingCount = shown.filter((row) => row.setting.kind !== "section").length;
    shownCount.textContent = `${settingCount} setting${settingCount === 1 ? "" : "s"}`;
  };

  // Bar of the top sections of the file, each scrolling its section into view (the search cleared first)
  const sectionBar = Panel.element("div", {class: "section-bar"}, Object.keys(sectionElements).map((section) =>
    Panel.element("button", {type: "button", class: "chip", onclick: () => {
      if (filter.input.value) { filter.input.value = ""; draw(); }
      sectionElements[section].scrollIntoView({behavior: "smooth", block: "start"});
    }}, [section])));
  draw();
  return Panel.element("div", {}, [
    configuration.description ? Panel.informationBox(configuration.description) : null,
    Panel.element("div", {class: "settings-toolbar"}, [filter, changedOnlyLabel, shownCount,
      Panel.element("span", {class: "spacer"})]),
    sectionBar, list]);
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
  const saveButton = Panel.element("button", {class: "primary", disabled: true, title: "Write the changed values " +
    "into the file, the previous version kept in the backups"}, [Panel.icon("save"), "Save changes"]);
  const changeCount = Panel.element("span", {class: "badge status-warning", hidden: true});
  const onChange = () => {
    const count = Object.keys(changes).length;
    saveButton.disabled = count === 0;
    changeCount.hidden = count === 0;
    changeCount.textContent = `${count} unsaved change${count === 1 ? "" : "s"}`;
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
  const folder = path.split("/").slice(0, -1).join("/");
  const header = Panel.element("div", {class: "editor-header"}, [
    Panel.element("div", {class: "editor-title"}, [
      Panel.element("h2", {}, [Panel.icon("file-cog"), path.split("/").pop(), changeCount]),
      Panel.element("div", {class: "editor-folder", title: path}, [folder, Panel.copyButton(path)])]),
    Panel.element("div", {class: "row"}, [
      saveButton,
      Panel.actionButton("Save as…", async () => {
        const newPath = await Panel.saveConfigurationAs(configuration, changes);
        if (newPath) { Panel.unsavedChangesCheck = null; onSaved(); Panel.navigate("configurations", {path: newPath}); }
      }, {kind: "ghost", icon: "file-plus", title: "Copy this file under a new name, with the unsaved changes"}),
      Panel.element("a", {class: "button ghost", href: Panel.href("sweeps", {path}), title: "Make one launch file per " +
        "combination of setting values from this file"}, [Panel.icon("sliders-horizontal"), "Sweep"]),
      Panel.element("span", {class: "toolbar-divider"}),
      Panel.actionButton("Add to queue", async () => { requireSaved(); await Panel.launchConfiguration(path, true); },
        {icon: "list-plus", title: "Start the training when the queue allows it (trainings at once, memory margin)"}),
      Panel.actionButton("Launch now", async () => { requireSaved(); await Panel.launchConfiguration(path, false); },
        {kind: "primary", icon: "play", title: "Start the training at once"})]),
  ]);

  // Text editor of the whole file
  const textArea = Panel.element("textarea", {rows: 36, spellcheck: "false"}, [configuration.text]);
  Panel.unsavedChangesCheck = () => Object.keys(changes).length > 0 || textArea.value !== configuration.text;
  const textTab = (panel) => panel.append(textArea, Panel.element("div", {class: "row", style: {marginTop: "8px"}}, [
    Panel.actionButton("Save the text", async () => {
      const pendingCount = Object.keys(changes).length;
      if (pendingCount && !await Panel.confirm("Settings changes not in the text", `${pendingCount} change` +
        `${pendingCount === 1 ? "" : "s"} of the Settings tab ${pendingCount === 1 ? "is" : "are"} not in this text ` +
        "and will be lost. Save the text anyway?", "Save the text")) return;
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
    const backups = (await Panel.api("/api/configurations/backups")).backups.filter((backup) => backup.source
      ? backup.source === configuration.path : backup.name.endsWith(`_${name}`));
    panel.append(Panel.informationBox("Each save from the panel keeps the previous file here. Restore writes a backup " +
      "back, the current file kept as a new backup so that the restore can be undone."), Panel.table({columns: [
      {title: "Backup", value: (backup) => backup.name, render: (backup) => Panel.element("span", {}, [backup.name,
        backup.source ? null : Panel.element("span", {class: "badge plain", title: "Made before the panel recorded " +
          "the folder of the copied file: it may come from another task folder holding a file of this name"},
        ["folder not recorded"])])},
      {title: "File modified", value: (backup) => backup.modified, render: (backup) => Panel.format.date(backup.modified)},
      {title: "", render: (backup) => Panel.element("div", {class: "row"}, [
        Panel.element("button", {class: "small", onclick: () => Panel.showTextFile(backup.path)}, ["Open"]),
        backup.source ? Panel.actionButton("Restore", async () => {
          if (Panel.unsavedChangesCheck && Panel.unsavedChangesCheck() && !await Panel.confirm("Unsaved changes",
            "The unsaved changes of this file are lost by the restore. Continue?", "Restore")) return;
          const restored = await Panel.api("/api/configurations/restore_backup", {body: {path, backup: backup.path}});
          Panel.toast(`Restored ${backup.name} (the replaced file kept as ${restored.backup.split("/").pop()}).`,
            "success");
          onSaved();
          Panel.unsavedChangesCheck = null;
          Panel.renderConfigurationEditor(holder, path, onSaved);
        }, {kind: "small", icon: "history"}) : null,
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
    const editorHolder = Panel.element("div", {}, [Panel.emptyState("file-cog", "Choose a launch file",
      "Pick a file on the left to edit its settings, check it, then launch it now or add it to the training queue. " +
      "Any file can also be the start of a new one (Save as).")]);
    const search = Panel.searchField("Search the launch files", () => drawList(), {width: "100%"});
    const taskSelect = Panel.element("select", {style: {width: "100%"}});
    const openedGroups = new Set();
    let files = [];

    // Files grouped by folder: the configurations of the tasks open, the other folders (tutorials, sweeps) folded
    // unless a search is typed or the open file is inside them
    const drawList = () => {
      const words = search.input.value.toLowerCase().split(/\s+/).filter(Boolean);
      const shown = files.filter((file) => (!taskSelect.value || file.task === taskSelect.value) &&
        words.every((word) => `${file.folder}/${file.name} ${file.task}`.toLowerCase().includes(word)));
      const groups = {};
      for (const file of shown) (groups[file.folder] ||= []).push(file);
      const groupTitle = (folder) => folder.startsWith("vision_training/configurations/")
        ? Panel.humanizeName(folder.split("/").pop()) : folder.split("/").slice(-2).join(" / ");
      const ordered = Object.keys(groups).sort((first, second) =>
        Number(!first.startsWith("vision_training/")) - Number(!second.startsWith("vision_training/")) ||
        groupTitle(first).localeCompare(groupTitle(second)));
      listHolder.replaceChildren(...(ordered.length ? ordered.map((folder) => {
        const holdsOpenFile = groups[folder].some((file) => file.path === parameters.path);
        const open = words.length > 0 || holdsOpenFile || openedGroups.has(folder) ||
          (folder.startsWith("vision_training/") && !openedGroups.has(`closed:${folder}`));
        const group = Panel.element("details", {class: "file-group", open, title: folder}, [
          Panel.element("summary", {class: "file-group-title"}, [Panel.icon("chevron-right"), groupTitle(folder),
            Panel.element("span", {class: "count"}, [String(groups[folder].length)])]),
          ...groups[folder].map((file) => Panel.element("div", {class: "file-entry" + (file.path === parameters.path
            ? " active" : ""), title: file.path, onclick: () => Panel.navigate("configurations", {path: file.path})}, [
            Panel.element("span", {class: "file-name"}, [file.name.replace(/\.ya?ml$/, "")]),
            Panel.element("span", {class: "file-age"}, [Panel.format.ago(file.modified)])]))]);
        group.addEventListener("toggle", () => {
          openedGroups.delete(group.open ? `closed:${folder}` : folder);
          openedGroups.add(group.open ? folder : `closed:${folder}`);
        });
        return group;
      }) : [Panel.emptyState("search-x", "No launch file matches", "Clear the search or choose all tasks.")]));
    };
    const loadList = async () => {
      files = (await Panel.api("/api/configurations/list")).files;
      const tasks = [...new Set(files.map((file) => file.task))].sort();
      const chosenTask = taskSelect.value;
      taskSelect.replaceChildren(Panel.element("option", {value: ""}, [`All tasks (${files.length} files)`]),
        ...tasks.map((task) => Panel.element("option", {value: task, selected: task === chosenTask},
          [`${Panel.humanizeName(task)} (${files.filter((file) => file.task === task).length})`])));
      drawList();
    };
    taskSelect.addEventListener("change", drawList);
    container.append(Panel.element("div", {class: "columns"}, [
      Panel.element("div", {class: "column-side"}, [Panel.card("Launch files", [
        Panel.element("div", {class: "stack"}, [taskSelect, search]), listHolder], [], {icon: "files"})]),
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
