/*
Comparison page of the control panel: the runs picked on the runs page side by side, their headline test metrics and
progress, the settings that differ between their configurations (every run against the first), and any curve of
their training, validation or test overlaid in one chart per curve, one colour per run; TensorBoard opens on all of
them at once.
*/
"use strict";

Panel.registerPage({
  id: "compare", section: "explore", title: "Compare Runs", order: 2, icon: "git-compare",
  description: "The curves and scores of several runs side by side.",
  async render(container) {
    const token = Panel.renderToken;
    const runFolders = Panel.readComparedRuns();
    if (!runFolders.length) {
      container.append(Panel.card(null, [Panel.element("p", {}, ["No run picked: tick runs on the ",
        Panel.element("a", {href: Panel.href("runs")}, ["runs page"]), " to compare them."])]));
      return;
    }
    const allRuns = (await Panel.api("/api/runs/list")).runs;
    const runs = runFolders.map((folder) => allRuns.find((run) => run.run_folder === folder)).filter(Boolean);
    const colourOf = (run) => Panel.seriesColours[runs.indexOf(run) % Panel.seriesColours.length];
    const shortName = (run) => run.run_name.length > 48 ? `…${run.run_name.slice(-46)}` : run.run_name;

    // Runs with their colour, headline metric and removal
    container.append(Panel.card(`${runs.length} runs`, [Panel.table({columns: [
      {title: "", render: (run) => Panel.element("span", {class: "swatch", style: {background: colourOf(run)}})},
      {title: "Task", value: (run) => run.task_code},
      {title: "Run", value: (run) => run.run_name, render: (run) => Panel.element("a",
        {href: Panel.href("run", {run: run.run_folder})}, [run.run_name]), class: "wrap"},
      {title: "Metric", value: (run) => run.headline.metric || "–"},
      {title: "Best test", value: (run) => run.headline.best_value, class: "numeric",
        render: (run) => `${Panel.formatHeadline(run.headline.metric, run.headline.best_value)} @ ` +
          `${Panel.format.integer(run.headline.best_iteration)}`},
      {title: "Last test", value: (run) => run.headline.last_value, class: "numeric",
        render: (run) => Panel.formatHeadline(run.headline.metric, run.headline.last_value)},
      {title: "Last checkpoint", value: (run) => run.last_checkpoint, class: "numeric",
        render: (run) => Panel.format.integer(run.last_checkpoint)},
      {title: "", render: (run) => Panel.element("button", {class: "small", onclick: () => {
        Panel.writeComparedRuns(runFolders.filter((folder) => folder !== run.run_folder));
        Panel.renderRoute();
      }}, ["Remove"])}],
    rows: runs})], [Panel.actionButton("TensorBoard on all", () => Panel.openService("/api/services/start",
      {service: "tensorboard", options: {runs: runs.map((run) => run.run_folder)}}), {kind: "small"}),
      Panel.element("button", {class: "small", onclick: () => { Panel.writeComparedRuns([]); Panel.renderRoute(); }},
        ["Clear"])]));

    // Settings that differ from the first run
    const settingsHolder = Panel.element("div", {}, [Panel.loading()]);
    container.append(Panel.card("Settings that differ from the first run", [settingsHolder]));
    const chartsHolder = Panel.element("div", {class: "charts"});
    const tagPicker = Panel.element("div", {class: "row"});
    container.append(Panel.card("Curves", [tagPicker, Panel.element("div", {style: {marginTop: "10px"}},
      [chartsHolder])]));
    const differences = {};
    for (const run of runs.slice(1)) {
      const answer = await Panel.api("/api/configurations/compare", {query: {
        first: `${runs[0].run_folder}/training_configuration.yaml`, second: `${run.run_folder}/training_configuration.yaml`}});
      for (const change of answer.changes) {
        differences[change.key] = differences[change.key] || {[runs[0].run_folder]: change.first};
        differences[change.key][run.run_folder] = change.second;
      }
    }
    if (!Panel.isCurrentRender(token)) return;
    const differenceRows = Object.entries(differences).map(([key, values]) => ({key, values}));
    settingsHolder.replaceChildren(Panel.table({columns: [{title: "Setting", value: (row) => row.key},
      ...runs.map((run, index) => ({title: `${index + 1}`, value: (row) => row.values[run.run_folder] ??
        row.values[runs[0].run_folder], class: "wrap",
        render: (row) => Panel.element("span", {style: {color: colourOf(run)}},
          [String(row.values[run.run_folder] ?? row.values[runs[0].run_folder])])}))],
    rows: differenceRows, filterPlaceholder: "Filter settings",
    emptyText: runs.length < 2 ? "Pick a second run." : "The configurations hold the same settings."}));

    // Curves shared by the runs, the chosen ones overlaid
    const tagsByRun = await Promise.all(runs.map((run) => Panel.api("/api/run/scalars", {query: {run: run.run_folder}})));
    const available = new Map();
    tagsByRun.forEach((answer) => {
      for (const [folder, tags] of Object.entries(answer.tags)) {
        for (const tag of tags) {
          const key = `${folder}|${tag}`;
          available.set(key, (available.get(key) || 0) + 1);
        }
      }
    });
    const keys = [...available.keys()].filter((key) => !/\/.+/.test(key.split("|")[1]) || /\/(area|all)$/.test(key))
      .sort();
    const chosen = new Set(keys.filter((key) => ["Train|Total Loss", "Train|Learning Rate"].includes(key) ||
      runs.some((run) => key === `Test|${run.headline.metric}`)));
    const drawCharts = async () => {
      const requests = [];
      for (const key of chosen) {
        const [folder, tag] = key.split("|");
        for (const run of runs) requests.push({run: run.run_folder, folder, tag});
      }
      const curves = requests.length ? (await Panel.api("/api/run/curves", {body: {curves: requests}})).curves : [];
      chartsHolder.replaceChildren(...[...chosen].map((key) => {
        const [folder, tag] = key.split("|");
        return Panel.lineChart({title: `${folder} · ${tag}`, percent: Panel.isPercentCurve(tag),
          smoothing: folder === "Train" ? 0.6 : 0, series: runs.map((run) => {
            const curve = curves.find((item) => item.run === run.run_folder && item.folder === folder && item.tag === tag);
            return {name: shortName(run), colour: colourOf(run), steps: curve?.steps || [], values: curve?.values || []};
          })});
      }));
    };
    const select = Panel.element("select", {}, [Panel.element("option", {value: ""}, ["Add a curve…"]),
      ...keys.map((key) => Panel.element("option", {value: key}, [`${key.replace("|", " · ")} (${available.get(key)} runs)`]))]);
    select.addEventListener("change", () => {
      if (select.value) { chosen.add(select.value); drawTagChips(); drawCharts(); select.value = ""; }
    });
    const drawTagChips = () => tagPicker.replaceChildren(select, ...[...chosen].map((key) => Panel.element("span",
      {class: "badge"}, [key.replace("|", " · "), " ", Panel.element("button", {class: "link-button", onclick: () => {
        chosen.delete(key); drawTagChips(); drawCharts(); }}, ["×"])])));
    drawTagChips();
    await drawCharts();
  },
});
