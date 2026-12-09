/*
Comparison page of the control panel: the runs picked on the runs page side by side, their headline test metrics and
progress with the change of each from the baseline run (the first one, any other made the baseline from its row), the
settings that differ between their configurations (every run against the baseline), and any curve of
their training, validation or test overlaid in one chart per curve, one colour per run, and the same evaluation sample
of every run side by side; TensorBoard opens on all of them at once.
*/
"use strict";

// Same evaluation sample in every compared run, side by side: the sample image of the last or best evaluation of each
// run, the sample chosen among those of the same name in several runs; a click opens the lightbox, whose arrows move
// from one run to the next
Panel.renderCompareSamples = async function (holder, runs, shortName, colourOf) {
  const progressions = await Promise.all(runs.map((run) => Panel.api("/api/run/sample_progression",
    {query: {run: run.run_folder}}).catch(() => null)));
  const counts = new Map();
  progressions.forEach((progression) => (progression?.sample_names || []).forEach((name) =>
    counts.set(name, (counts.get(name) || 0) + 1)));
  const shared = [...counts.keys()].filter((name) => counts.get(name) > 1)
    .sort((first, second) => counts.get(second) - counts.get(first) || first.localeCompare(second, undefined,
      {numeric: true}));
  if (!shared.length) {
    holder.replaceChildren(Panel.emptyState("image-off", "No shared evaluation sample", "The compared runs have no " +
      "sample image of the same name in their Evaluation folders."));
    return;
  }
  let sampleIndex = 0, moment = "last";
  const sampleSelect = Panel.element("select", {onchange: (event) => { sampleIndex = Number(event.target.value);
    draw(); }}, shared.map((name, index) => Panel.element("option", {value: index},
    [`${name} (${counts.get(name)} runs)`])));
  const momentChoice = Panel.segmented([{value: "last", label: "Last evaluation"}, {value: "best",
    label: "Best evaluation", title: "The evaluation of the best test score of each run"}], moment, (value) => {
    moment = value; draw(); });
  const step = (change) => { sampleIndex = (sampleIndex + change + shared.length) % shared.length; draw(); };
  const gallery = Panel.element("div", {class: "gallery compare-samples", style: {"--thumbnail-size": "240px"}});
  const draw = () => {
    sampleSelect.value = String(sampleIndex);
    const sample = shared[sampleIndex];
    // Image of the sample at the chosen evaluation of every run holding it
    const shown = runs.map((run, index) => {
      const images = progressions[index]?.images[sample];
      if (!images) return null;
      const iterations = Object.keys(images).map(Number).sort((first, second) => first - second);
      const iteration = moment === "best" && images[run.headline.best_iteration] ? run.headline.best_iteration
        : iterations[iterations.length - 1];
      return {run, index, iteration, path: images[iteration]};
    }).filter(Boolean);
    const captions = shown.map((entry) => `${entry.index + 1} · ${shortName(entry.run)} · ${entry.run.run_name} · ` +
      `iteration ${Panel.format.integer(entry.iteration)}`);
    gallery.replaceChildren(...shown.map((entry, position) => Panel.element("figure", {class: "thumbnail",
      title: entry.run.run_name, onclick: () => Panel.showImage(shown.map((item) => item.path), position, captions)}, [
      Panel.element("img", {src: Panel.fileUrl(entry.path), loading: "lazy", alt: sample}),
      Panel.element("figcaption", {}, [Panel.element("div", {style: {color: colourOf(entry.run)}},
        [`${entry.index + 1} · ${shortName(entry.run)}`]), Panel.element("div", {class: "prediction-classes muted"},
        [entry.run.run_name]), Panel.element("div", {class: "muted"},
        [`iteration ${Panel.format.integer(entry.iteration)}`])])])));
  };
  holder.replaceChildren(Panel.element("div", {class: "table-toolbar"}, [
    Panel.element("button", {class: "small", title: "Previous sample", onclick: () => step(-1)},
      [Panel.icon("chevron-left")]), sampleSelect, Panel.element("button", {class: "small", title: "Next sample",
      onclick: () => step(1)}, [Panel.icon("chevron-right")]), momentChoice, Panel.thumbnailSizeSlider(gallery)]),
  gallery);
  draw();
};

Panel.registerPage({
  id: "compare", section: "explore", title: "Compare Runs", order: 2, icon: "git-compare",
  description: "The curves and scores of several runs side by side.",
  async render(container) {
    const token = Panel.renderToken;
    const runFolders = Panel.readComparedRuns();

    // Dropdown adding a run of the experiments folders to the comparison
    const runPicker = Panel.combobox({placeholder: "Add a run: type a part of its name", options: Panel.suggestRuns,
      emptyText: "No run found in the experiments folders"});
    runPicker.style.minWidth = "380px";
    runPicker.input.addEventListener("change", () => {
      const folder = runPicker.input.value.trim();
      if (!folder || runFolders.includes(folder)) return;
      Panel.writeComparedRuns([...runFolders, folder]);
      Panel.renderRoute();
    });
    if (!runFolders.length) {
      container.append(Panel.card(null, [Panel.emptyState("git-compare", "No run to compare yet", "Add runs with the " +
        "dropdown below, or tick them on the runs page: their scores, settings and curves are then shown side by side.",
      [runPicker, Panel.element("a", {class: "button ghost", href: Panel.href("runs")}, [Panel.icon("flask-conical"),
        "Open the runs"])])]));
      return;
    }
    const allRuns = (await Panel.api("/api/runs/list")).runs;
    const runs = runFolders.map((folder) => allRuns.find((run) => run.run_folder === folder)).filter(Boolean);
    const colourOf = (run) => Panel.seriesColours[runs.indexOf(run) % Panel.seriesColours.length];
    const shortName = (run) => Panel.runShortName(run);
    const baseline = runs[0];

    // Change of the best test score from the baseline: in points for the rates, a plain difference otherwise
    const changeFromBaseline = (run) => {
      if (run === baseline) return null;
      if (run.headline.metric !== baseline.headline.metric || run.headline.best_value === null ||
        baseline.headline.best_value === null || run.headline.best_value === undefined ||
        baseline.headline.best_value === undefined) return undefined;
      return run.headline.best_value - baseline.headline.best_value;
    };
    const changeCell = (run) => {
      const change = changeFromBaseline(run);
      if (change === null) return Panel.element("span", {class: "badge plain", title: "The runs are compared with " +
        "this one"}, [Panel.icon("pin"), "baseline"]);
      if (change === undefined) return Panel.element("span", {class: "muted", title: "Another metric or no test " +
        "evaluation"}, ["–"]);
      const rate = Panel.isPercentCurve(run.headline.metric || "");
      const text = rate ? `${change >= 0 ? "+" : "−"}${Math.abs(change * 100).toFixed(2)} points`
        : `${change >= 0 ? "+" : "−"}${Panel.format.number(Math.abs(change), 4)}`;
      return Panel.element("span", {class: change > 0 ? "delta-up" : change < 0 ? "delta-down" : "muted"}, [text]);
    };

    // Runs with their colour, headline metric and removal
    container.append(Panel.card(`${runs.length} runs`, [Panel.table({columns: [
      {title: "", render: (run) => Panel.element("span", {class: "swatch", style: {background: colourOf(run)}})},
      {title: "Task", value: (run) => run.task_code, render: (run) => Panel.element("span",
        {class: `task-badge task-${run.task_code}`}, [run.task_code])},
      {title: "Run", value: (run) => run.run_name, render: (run) => Panel.element("div", {}, [
        Panel.element("a", {class: "run-name", href: Panel.href("run", {run: run.run_folder})}, [shortName(run)]),
        Panel.element("div", {class: "run-name-detail", title: run.run_name}, [run.run_name])])},
      {title: "Metric", value: (run) => run.headline.metric || "–"},
      {title: "Best test", value: (run) => run.headline.best_value, class: "numeric",
        render: (run) => `${Panel.formatHeadline(run.headline.metric, run.headline.best_value)} @ ` +
          `${Panel.format.integer(run.headline.best_iteration)}`},
      {title: "Last test", value: (run) => run.headline.last_value, class: "numeric",
        render: (run) => Panel.formatHeadline(run.headline.metric, run.headline.last_value)},
      {title: "Best vs baseline", value: (run) => changeFromBaseline(run) ?? null, class: "numeric",
        render: changeCell},
      {title: "Last checkpoint", value: (run) => run.last_checkpoint, class: "numeric",
        render: (run) => Panel.format.integer(run.last_checkpoint)},
      {title: "", render: (run) => Panel.element("div", {class: "row", style: {gap: "2px", flexWrap: "nowrap"}}, [
        run === baseline ? null : Panel.element("button", {class: "icon-button", title: "Make this run the baseline: " +
          "the scores and settings of the others are compared with it", onclick: () => {
          Panel.writeComparedRuns([run.run_folder, ...runFolders.filter((folder) => folder !== run.run_folder)]);
          Panel.renderRoute();
        }}, [Panel.icon("pin")]),
        Panel.element("button", {class: "icon-button", title: "Remove from the comparison", onclick: () => {
          Panel.writeComparedRuns(runFolders.filter((folder) => folder !== run.run_folder));
          Panel.renderRoute();
        }}, [Panel.icon("x")])])}],
    rows: runs}), Panel.element("div", {class: "row", style: {marginTop: "12px"}}, [runPicker])],
    [Panel.actionButton("TensorBoard on all", () => Panel.openService("/api/services/start",
      {service: "tensorboard", options: {runs: runs.map((run) => run.run_folder)}}), {kind: "small ghost",
      icon: "chart-line"}),
    Panel.element("button", {class: "small ghost", onclick: () => { Panel.writeComparedRuns([]); Panel.renderRoute(); }},
      [Panel.icon("x"), "Clear"])], {icon: "git-compare"}));

    // Settings that differ from the baseline run
    const settingsHolder = Panel.element("div", {}, [Panel.loading()]);
    container.append(Panel.card("Settings that differ from the baseline", [settingsHolder], [],
      {icon: "sliders-horizontal", subtitle: shortName(baseline)}));
    const chartsHolder = Panel.element("div", {class: "charts"});
    const tagPicker = Panel.element("div", {class: "row"});
    container.append(Panel.card("Curves", [tagPicker, Panel.element("div", {style: {marginTop: "10px"}},
      [chartsHolder])], [], {icon: "chart-line"}));
    const samplesHolder = Panel.element("div", {}, [Panel.loading("Reading the evaluation samples…")]);
    container.append(Panel.card("Same evaluation sample", [samplesHolder], [], {icon: "images",
      subtitle: "the sample images of the compared runs side by side"}));
    Panel.renderCompareSamples(samplesHolder, runs, shortName, colourOf).catch((error) =>
      samplesHolder.replaceChildren(Panel.errorBox(error)));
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
      ...runs.map((run, index) => ({title: `${index + 1} · ${shortName(run)}`, value: (row) => row.values[run.run_folder] ??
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
          smoothing: folder === "Train" ? 0.6 : 0, ignoreOutliers: folder === "Train", syncGroup: "compare",
          series: runs.map((run) => {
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
      {class: "chip removable"}, [key.replace("|", " · "), Panel.element("button", {class: "icon-button",
        title: "Remove this curve", onclick: () => { chosen.delete(key); drawTagChips(); drawCharts(); }},
      [Panel.icon("x")])])));
    drawTagChips();
    await drawCharts();
  },
});
