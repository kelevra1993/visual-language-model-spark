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
    {title: "Task", value: (run) => run.task_code, render: (run) => Panel.element("span", {class: "task-badge",
      title: run.task}, [run.task_code])},
    {title: "Run", value: (run) => `${run.run_name} ${run.group}`, render: (run) => Panel.element("div", {}, [
      Panel.element("a", {href: Panel.href("run", {run: run.run_folder})}, [run.run_name]),
      Panel.element("div", {class: "muted", style: {fontSize: "12px"}}, [
        [run.experiments_root.split("/").pop(), run.group].filter(Boolean).join(" / "),
        notes[run.run_folder]?.note ? ` · ${notes[run.run_folder].note.slice(0, 80)}` : ""])]), class: "wrap"},
    {title: "Best test", value: (run) => run.headline.best_value, class: "numeric",
      render: (run) => run.headline.metric ? Panel.element("span", {title: `${run.headline.metric} at iteration ` +
        `${run.headline.best_iteration}`}, [Panel.formatHeadline(run.headline.metric, run.headline.best_value)]) : "–"},
    {title: "Last test", value: (run) => run.headline.last_value, class: "numeric",
      render: (run) => run.headline.metric ? Panel.element("span", {title: `${run.headline.metric} at iteration ` +
        `${run.headline.last_iteration}`}, [Panel.formatHeadline(run.headline.metric, run.headline.last_value)]) : "–"},
    {title: "Metric", value: (run) => run.headline.metric || "", render: (run) => Panel.element("span",
      {class: "muted"}, [run.headline.metric || "–"])},
    {title: "Last checkpoint", value: (run) => run.last_checkpoint, class: "numeric",
      render: (run) => run.last_checkpoint === null ? "–" : `${Panel.format.integer(run.last_checkpoint)} ` +
        `(${run.checkpoint_count})`},
    {title: "Progress", value: (run) => run.number_iterations && run.number_iterations < 1e9 && run.last_checkpoint !== null
      ? run.last_checkpoint / run.number_iterations : null,
      render: (run) => run.number_iterations && run.number_iterations < 1e9
        ? Panel.progressBar((run.last_checkpoint || 0) / run.number_iterations,
          `${Panel.format.integer(run.last_checkpoint || 0)} / ${Panel.format.integer(run.number_iterations)}`)
        : Panel.element("span", {class: "muted"}, ["unbounded"])},
    {title: "Activity", value: (run) => run.last_activity, render: (run) => Panel.element("span", {}, [
      run.active ? Panel.statusBadge("active") : "", " ", Panel.format.ago(run.last_activity)])},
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
  id: "runs", section: "explore", title: "Runs", order: 1, activeFor: ["run"],
  async render(container) {
    const token = Panel.renderToken;
    const filters = {task: "", root: "", activeOnly: false, starredOnly: false};
    let runs = [], notes = {};
    const tableHolder = Panel.element("div", {}, [Panel.loading("Searching the experiments folders…")]);
    const compareButton = Panel.element("a", {class: "button primary", href: Panel.href("compare")}, []);
    const updateCompareButton = (selection) => {
      compareButton.textContent = `Compare ${selection.length} selected run${selection.length === 1 ? "" : "s"}`;
    };
    updateCompareButton(Panel.readComparedRuns());
    const taskSelect = Panel.element("select", {onchange: (event) => { filters.task = event.target.value; draw(); }});
    const rootSelect = Panel.element("select", {onchange: (event) => { filters.root = event.target.value; draw(); }});
    const draw = () => {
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
    container.append(Panel.card("Runs", [
      Panel.element("div", {class: "row", style: {marginBottom: "10px"}}, [taskSelect, rootSelect,
        Panel.element("label", {}, [Panel.element("input", {type: "checkbox", onchange: (event) => {
          filters.activeOnly = event.target.checked; draw(); }}), " active"]),
        Panel.element("label", {}, [Panel.element("input", {type: "checkbox", onchange: (event) => {
          filters.starredOnly = event.target.checked; draw(); }}), " starred"]),
        Panel.element("span", {class: "spacer"}),
        Panel.actionButton("Search again", () => load(true)), compareButton,
        Panel.element("button", {onclick: () => { Panel.writeComparedRuns([]); updateCompareButton([]); draw(); }},
          ["Clear selection"])]),
      tableHolder]),
    Panel.element("details", {class: "card"}, [Panel.element("summary", {class: "card-header"},
      [Panel.element("h2", {}, ["Experiments folders searched"])]), Panel.element("div", {class: "card-body"},
      [rootsHolder])]));
    await load(false);
    Panel.renderExperimentsRoots(rootsHolder, () => load(true)).catch((error) =>
      rootsHolder.replaceChildren(Panel.errorBox(error)));
  },
});
