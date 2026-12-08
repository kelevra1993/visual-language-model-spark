/*
Runs page of the control panel: every run of the experiments folders with its task, headline test metric (best and
last), checkpoints, progress and last activity, filtered by task, folder, activity and star, the runs picked for the
comparison page, and the experiments folders searched (those found and those added here).
*/
"use strict";

// Runs picked for the comparison, kept in the browser
Panel.readComparedRuns = function () {
  try { return JSON.parse(localStorage.getItem("comparedRuns") || "[]"); } catch (error) { return []; }
};
Panel.writeComparedRuns = function (runs) {
  localStorage.setItem("comparedRuns", JSON.stringify([...new Set(runs)]));
};

// Headline metric of a run, in percent for the rates
Panel.formatHeadline = function (metric, value) {
  if (value === null || value === undefined) return "–";
  return Panel.isPercentCurve(metric || "") ? Panel.format.percent(value) : Panel.format.number(value, 3);
};

// Score cell: the value, with a meter under it for the rates
Panel.scoreCell = function (metric, value, iteration) {
  if (value === null || value === undefined) return Panel.element("span", {class: "muted"}, ["–"]);
  const rate = Panel.isPercentCurve(metric || "");
  return Panel.element("div", {title: `${metric} at iteration ${Panel.format.integer(iteration)}`}, [
    Panel.formatHeadline(metric, value), rate ? Panel.element("div", {class: "meter", style: {marginTop: "4px",
      minWidth: "70px"}}, [Panel.element("span", {style: {width: `${Math.max(0, Math.min(1, value)) * 100}%`}})])
      : null]);
};

// Short name of a run: its experiments folder and group ('imagenet_experiments / large'), its folder name otherwise
Panel.runShortName = function (run) {
  return [run.experiments_root.split("/").pop(), run.group].filter(Boolean).join(" / ") || run.run_name;
};

// Table of runs, shared with the dashboard; with 'selectable', a checkbox per run for the comparison
Panel.runsTable = function (runs, {filter = true, selectable = false, notes = {}, onSelectionChange = null} = {}) {
  const compared = new Set(Panel.readComparedRuns());
  const columns = [];
  if (selectable) {
    columns.push({title: "", render: (run) => Panel.element("input", {type: "checkbox",
      checked: compared.has(run.run_folder), onchange: (event) => {
        if (event.target.checked) compared.add(run.run_folder); else compared.delete(run.run_folder);
        Panel.writeComparedRuns([...compared]);
        if (onSelectionChange) onSelectionChange([...compared]);
      }})});
    columns.push({title: "★", value: (run) => notes[run.run_folder]?.starred ? 1 : 0,
      render: (run) => Panel.element("span", {class: "star" + (notes[run.run_folder]?.starred ? " on" : ""),
        title: "Star the run", onclick: async (event) => {
          const starred = !notes[run.run_folder]?.starred;
          await Panel.api("/api/run/notes", {body: {run: run.run_folder, starred}});
          notes[run.run_folder] = {...(notes[run.run_folder] || {}), starred};
          event.target.classList.toggle("on", starred);
        }}, ["★"])});
  }
  columns.push(
    {title: "Task", value: (run) => run.task_code, render: (run) => Panel.element("span",
      {class: `task-badge task-${run.task_code}`, title: run.task}, [run.task_code])},
    {title: "Run", value: (run) => `${Panel.runShortName(run)} ${run.run_name}`, render: (run) => Panel.element("div",
      {style: {minWidth: 0}}, [
      Panel.element("a", {class: "run-name", href: Panel.href("run", {run: run.run_folder})}, [Panel.runShortName(run)]),
      notes[run.run_folder]?.note ? Panel.element("span", {class: "muted", style: {fontSize: "12px"}},
        [` · ${notes[run.run_folder].note.slice(0, 80)}`]) : null,
      Panel.element("div", {class: "run-name-detail", title: run.run_name}, [run.run_name])])},
    {title: "Best test", value: (run) => run.headline.best_value, class: "numeric",
      render: (run) => Panel.scoreCell(run.headline.metric, run.headline.best_value, run.headline.best_iteration)},
    {title: "Last test", value: (run) => run.headline.last_value, class: "numeric",
      render: (run) => Panel.scoreCell(run.headline.metric, run.headline.last_value, run.headline.last_iteration)},
    {title: "Metric", value: (run) => run.headline.metric || "", render: (run) => Panel.element("span",
      {class: "muted"}, [run.headline.metric || "–"])},
    {title: "Checkpoints", value: (run) => run.last_checkpoint, class: "numeric",
      render: (run) => run.last_checkpoint === null ? Panel.element("span", {class: "muted"}, ["none"])
        : Panel.element("div", {}, [Panel.format.integer(run.last_checkpoint), Panel.element("div",
          {class: "muted", style: {fontSize: "11.5px"}}, [`${run.checkpoint_count} saved`])])},
    {title: "Progress", value: (run) => run.number_iterations && run.number_iterations < 1e9 && run.last_checkpoint !== null
      ? run.last_checkpoint / run.number_iterations : null,
      render: (run) => run.number_iterations && run.number_iterations < 1e9
        ? Panel.progressBar((run.last_checkpoint || 0) / run.number_iterations,
          `${Panel.format.integer(run.last_checkpoint || 0)} / ${Panel.format.integer(run.number_iterations)}`)
        : Panel.element("span", {class: "muted", title: "Trains until stopped", style: {whiteSpace: "nowrap"}},
          ["until stopped"])},
    {title: "Activity", value: (run) => run.last_activity, render: (run) => run.active ? Panel.statusBadge("active")
      : Panel.element("span", {class: "muted", style: {whiteSpace: "nowrap"}}, [Panel.format.ago(run.last_activity)])},
  );
  return Panel.table({columns, rows: runs, filterPlaceholder: filter ? "Filter runs (name, task, folder, metric)" : null,
    emptyText: "No run found in the experiments folders."});
};

// Experiments folders searched, with the addition and removal of folders
Panel.renderExperimentsRoots = async function (container, onChange) {
  const answer = await Panel.api("/api/runs/roots");
  const folderField = Panel.pathInput({mode: "folder", placeholder: "Folder holding run folders"});
  container.replaceChildren(
    Panel.element("p", {class: "muted"}, ["Found at launch (the folders of the repository holding 'experiments' and " +
      "the experiment folders of the launch files):"]),
    Panel.element("ul", {}, answer.launch_roots.map((root) => Panel.element("li", {}, [root]))),
    Panel.element("p", {class: "muted"}, ["Added from this page:"]),
    Panel.element("ul", {}, answer.extra_roots.map((root) => Panel.element("li", {}, [root, " ",
      Panel.element("button", {class: "small", onclick: async () => {
        await Panel.api("/api/runs/roots", {body: {action: "remove", folder: root}});
        await Panel.renderExperimentsRoots(container, onChange);
        onChange();
      }}, ["Remove"])]))),
    Panel.element("div", {class: "row"}, [folderField, Panel.actionButton("Add the folder", async () => {
      await Panel.api("/api/runs/roots", {body: {action: "add", folder: folderField.input.value}});
      await Panel.renderExperimentsRoots(container, onChange);
      onChange();
    }, {kind: "primary"})]));
};

Panel.registerPage({
  id: "runs", section: "explore", title: "Runs", order: 1, activeFor: ["run"], icon: "flask-conical",
  description: "Every run of the experiments folders with its best and last test score.",
  async render(container, parameters) {
    const token = Panel.renderToken;
    const filters = {task: parameters.task || "", root: parameters.root || "", activeOnly: parameters.shown === "active",
      starredOnly: parameters.shown === "starred"};
    let runs = [], notes = {};
    const tableHolder = Panel.element("div", {}, [Panel.loading("Searching the experiments folders…")]);
    const compareButton = Panel.element("a", {class: "button primary", href: Panel.href("compare")}, []);
    const clearButton = Panel.element("button", {class: "ghost", onclick: () => {
      Panel.writeComparedRuns([]); updateCompareButton([]); draw(); }}, [Panel.icon("x"), "Clear"]);
    const updateCompareButton = (selection) => {
      compareButton.replaceChildren(Panel.icon("git-compare"), selection.length ? `Compare ${selection.length} ` +
        `run${selection.length === 1 ? "" : "s"}` : "Tick runs to compare them");
      compareButton.classList.toggle("primary", selection.length > 1);
      clearButton.hidden = !selection.length;
    };
    updateCompareButton(Panel.readComparedRuns());
    const taskSelect = Panel.element("select", {onchange: (event) => { filters.task = event.target.value; draw(); }});
    const rootSelect = Panel.element("select", {style: {maxWidth: "300px"}, onchange: (event) => {
      filters.root = event.target.value; draw(); }});
    const draw = () => {
      // The filters kept in the address, without a new history entry, so that a reload or a link shows the same list
      history.replaceState(null, "", Panel.href("runs", {task: filters.task || undefined, root: filters.root || undefined,
        shown: filters.activeOnly ? "active" : filters.starredOnly ? "starred" : undefined}));
      const shown = runs.filter((run) => (!filters.task || run.task === filters.task) &&
        (!filters.root || run.experiments_root === filters.root) && (!filters.activeOnly || run.active) &&
        (!filters.starredOnly || notes[run.run_folder]?.starred));
      tableHolder.replaceChildren(Panel.runsTable(shown, {selectable: true, notes,
        onSelectionChange: updateCompareButton}));
    };
    const load = async (refresh) => {
      const [answer, noteAnswer] = await Promise.all([Panel.api("/api/runs/list", {query: {refresh: refresh ? 1 : 0}}),
        Panel.api("/api/run/notes")]);
      if (!Panel.isCurrentRender(token)) return;
      runs = answer.runs;
      notes = noteAnswer.notes;
      const tasks = [...new Set(runs.map((run) => run.task))].sort();
      taskSelect.replaceChildren(Panel.element("option", {value: ""}, [`All tasks (${runs.length})`]),
        ...tasks.map((task) => Panel.element("option", {value: task, selected: task === filters.task},
          [`${task} (${runs.filter((run) => run.task === task).length})`])));
      const roots = answer.experiments_roots;
      rootSelect.replaceChildren(Panel.element("option", {value: ""}, ["All experiments folders"]),
        ...roots.map((root) => Panel.element("option", {value: root, selected: root === filters.root}, [root])));
      draw();
    };
    const rootsHolder = Panel.element("div", {}, [Panel.loading()]);
    const shownSelect = Panel.segmented([{value: "all", label: "All"}, {value: "active", label: "Active",
      icon: "activity"}, {value: "starred", label: "Starred", icon: "star"}], parameters.shown || "all", (value) => {
      filters.activeOnly = value === "active"; filters.starredOnly = value === "starred"; draw(); });
    container.append(Panel.card("Runs", [
      Panel.element("div", {class: "table-toolbar"}, [taskSelect, rootSelect, shownSelect,
        Panel.element("span", {class: "spacer"}),
        Panel.actionButton("Search again", () => load(true), {icon: "refresh-cw", kind: "ghost",
          title: "Search the experiments folders again for new runs"}), clearButton, compareButton]),
      tableHolder], [], {icon: "flask-conical"}),
    Panel.element("details", {class: "card"}, [Panel.element("summary", {class: "card-header"},
      [Panel.element("h2", {}, ["Experiments folders searched"])]), Panel.element("div", {class: "card-body"},
      [rootsHolder])]));
    await load(false);
    Panel.renderExperimentsRoots(rootsHolder, () => load(true)).catch((error) =>
      rootsHolder.replaceChildren(Panel.errorBox(error)));
  },
});
