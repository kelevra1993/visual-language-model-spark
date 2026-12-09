/*
Dashboard of the control panel: the machine (GPU, memory against the margin of the training queue, load, disks) as
tiles with their meters and its last hour as curves, the trainings running (from the panel or a terminal) as cards with
a stop button, the shortcuts to the main pages with what each is for, the most recently active runs and the jobs of the
panel.
*/
"use strict";

// Tile of a value (the machine, a run): a label with its optional icon, a value, a detail line and an optional meter of
// a fraction in [0, 1], coloured as a warning when asked
Panel.dashboardTile = function (label, value, detail = "", {icon = null, fraction = null, warning = false} = {}) {
  return Panel.element("div", {class: "metric-tile"}, [
    Panel.element("div", {class: "metric-label"}, [icon ? Panel.icon(icon) : null, label]),
    Panel.element("div", {class: "metric-value"}, [value]),
    Panel.element("div", {class: "metric-detail", title: detail}, [detail]),
    fraction === null ? null : Panel.element("div", {class: "meter" + (warning ? " warning" : "")}, [
      Panel.element("span", {style: {width: `${Math.max(0, Math.min(1, fraction)) * 100}%`}})])]);
};

// Trainings running on the machine as cards: their launch file, how long they run, their memory and a stop button
Panel.renderTrainingRows = function (trainings) {
  if (!trainings.length) {
    return Panel.emptyState("activity", "No training running", "Launch one from a launch file, at once or through " +
      "the queue.", [Panel.element("a", {class: "button primary small", href: Panel.href("configurations")},
      [Panel.icon("play"), "Configure and launch"])]);
  }
  return Panel.element("div", {class: "training-cards"}, trainings.map((training) => {
    const name = training.configuration_path ? training.configuration_path.split("/").pop().replace(/\.ya?ml$/, "")
      : training.command.join(" ");
    return Panel.element("div", {class: "training-card"}, [
      Panel.element("div", {style: {minWidth: 0}}, [
        Panel.element("div", {class: "training-card-title", title: training.configuration_path || ""}, [
          Panel.element("span", {class: "dot live", style: {display: "inline-block", marginRight: "9px"}}),
          training.configuration_path ? Panel.element("a", {href: Panel.href("configurations",
            {path: training.configuration_path})}, [name]) : name]),
        Panel.element("div", {class: "training-card-detail"}, [
          Panel.element("span", {}, [Panel.icon("timer"),
            `running for ${Panel.format.duration(Date.now() / 1000 - training.started)}`]),
          Panel.element("span", {}, [Panel.icon("memory-stick"),
            `${Panel.format.gigabytes(training.resident_gigabytes)} + ${training.worker_count} loader workers`]),
          Panel.element("span", {}, [Panel.icon("cpu"), `process ${training.process_identifier}`]),
          training.run_folder ? Panel.element("a", {href: Panel.href("run", {run: training.run_folder}),
            title: training.run_folder}, [Panel.icon("flask-conical"), "run"]) : null]),
        Panel.trainingProgress(training.progress)]),
      Panel.element("button", {class: "small", title: "Send Ctrl+C: the training saves a checkpoint, then exits",
        onclick: async () => {
          if (!await Panel.confirm("Stop the training", `Send Ctrl+C to process ${training.process_identifier}? ` +
            "The training saves a checkpoint, then exits.", "Stop")) return;
          try {
            await Panel.api("/api/jobs/stop_process", {body: {process_identifier: training.process_identifier}});
            Panel.toast("Interrupt sent: the training saves and stops.");
          } catch (error) { Panel.toast(error.message, "error"); }
        }}, [Panel.icon("circle-stop"), "Stop"])]);
  }));
};

// Progress of a training: its bar, its iteration and its time left at the speed of its last points; nothing when its
// run or speed is unknown
Panel.trainingProgress = function (progress) {
  if (!progress || progress.last_iteration === null) return null;
  const parts = [`iteration ${Panel.format.integer(progress.last_iteration)}`,
    progress.iterations_per_second ? `${Panel.format.number(progress.iterations_per_second, 2)} iterations per second`
      : null, progress.seconds_left !== null ? `${Panel.format.duration(progress.seconds_left)} left` : null];
  return Panel.element("div", {class: "training-progress"}, [
    progress.fraction_done !== null ? Panel.progressBar(progress.fraction_done) : null,
    Panel.element("div", {class: "muted"}, [parts.filter(Boolean).join(" · ")])]);
};

// Shortcuts to the main pages, each with what it is for
Panel.quickActions = function () {
  const actions = [
    ["play", "", "Launch a training", "Edit a launch file, check it, then run it or queue it.", "configurations"],
    ["flask-conical", "purple", "Browse the runs", "Scores, curves, checkpoints and samples of every run.", "runs"],
    ["clipboard-check", "green", "Evaluate a checkpoint", "Score a checkpoint on a split, compare evaluations.",
      "evaluation-scripts"],
    ["scan-eye", "cyan", "Try a model", "Run a checkpoint on images and see its predictions.", "inference"],
    ["server", "orange", "Export and serve", "Export a run, then serve it with Triton.", "serving"],
    ["database", "yellow", "Explore a dataset", "Classes, statistics and sample images of its splits.", "datasets"],
  ];
  return Panel.element("div", {class: "quick-actions"}, actions.map(([icon, colour, title, text, pageId]) =>
    Panel.element("a", {class: "quick-action", href: Panel.pages[pageId]?.href || Panel.href(pageId)}, [
      Panel.element("span", {class: `quick-action-icon ${colour}`}, [Panel.icon(icon, "large")]),
      Panel.element("div", {}, [Panel.element("div", {class: "quick-action-title"}, [title]),
        Panel.element("div", {class: "quick-action-text"}, [text])])])));
};

Panel.registerPage({
  id: "dashboard", section: "overview", title: "Dashboard", order: 1, icon: "layout-dashboard",
  description: "The machine, the trainings running and the latest runs at a glance.",
  async render(container) {
    const token = Panel.renderToken;
    const machine = Panel.element("div", {}, [Panel.loading()]);
    const history = Panel.element("div", {class: "charts", style: {marginTop: "16px"}});
    const trainings = Panel.element("div", {}, [Panel.loading()]);
    const activeRuns = Panel.element("div", {}, [Panel.loading()]);
    const jobs = Panel.element("div", {}, [Panel.loading()]);
    container.append(
      Panel.card("Machine", [machine, history], [Panel.element("a", {class: "button small ghost",
        href: Panel.href("machine")}, ["Details", Panel.icon("arrow-right")])], {icon: "cpu"}),
      Panel.element("div", {class: "grid", style: {gridTemplateColumns: "minmax(0, 1.1fr) minmax(0, 1fr)",
        marginBottom: "18px"}}, [
        Panel.card("Trainings running", [trainings], [], {icon: "activity"}),
        Panel.card("Start here", [Panel.quickActions()], [], {icon: "rocket"})]),
      Panel.card("Recently active runs", [activeRuns], [Panel.element("a", {class: "button small ghost",
        href: Panel.href("runs")}, ["All runs", Panel.icon("arrow-right")])], {icon: "flask-conical"}),
      Panel.card("Jobs of the panel", [jobs], [Panel.element("a", {class: "button small ghost",
        href: Panel.href("jobs")}, ["All jobs", Panel.icon("arrow-right")])], {icon: "list-checks"}));

    // Machine state and its last hour, every five seconds
    Panel.every(5000, async () => {
      try {
        const [system, samples] = await Promise.all([Panel.api("/api/system/status"),
          Panel.api("/api/system/history")]);
        if (!Panel.isCurrentRender(token)) return;
        const tiles = [];
        for (const gpu of system.gpus) {
          tiles.push(Panel.dashboardTile(`GPU ${gpu.index} · ${gpu.name.replace(/^NVIDIA /, "")}`,
            `${Panel.format.number(gpu.utilization_percent, 0)} %`,
            `${Panel.format.number(gpu.power_watts, 0)} W · ${Panel.format.number(gpu.temperature_celsius, 0)} °C` +
            (gpu.memory_total_megabytes ? ` · ${Panel.format.number(gpu.memory_used_megabytes / 1024, 1)} / ` +
              `${Panel.format.number(gpu.memory_total_megabytes / 1024, 1)} GB` : ""),
            {icon: "gauge", fraction: (gpu.utilization_percent || 0) / 100}));
        }
        const memory = system.memory;
        const lowMemory = memory.available_gigabytes < 25;
        tiles.push(Panel.dashboardTile("Available memory", Panel.format.gigabytes(memory.available_gigabytes),
          `of ${Panel.format.gigabytes(memory.total_gigabytes)}` +
          (lowMemory ? " · below the 25 GB margin of the queue" : " · the queue keeps 25 GB free"),
          {icon: "memory-stick", fraction: 1 - memory.available_gigabytes / memory.total_gigabytes, warning: lowMemory}));
        tiles.push(Panel.dashboardTile("Load", Panel.format.number(system.load.load_one_minute, 1),
          `last minute, ${system.load.processor_count} processors`,
          {icon: "activity", fraction: system.load.load_one_minute / system.load.processor_count}));
        for (const disk of system.disks) {
          tiles.push(Panel.dashboardTile(`Disk of ${disk.folder.split("/").pop()}`,
            `${Panel.format.number(disk.free_gigabytes, 0)} GB free`, `of ${Panel.format.number(disk.total_gigabytes,
              0)} GB · ${disk.folder}`, {icon: "hard-drive", fraction: 1 - disk.free_gigabytes / disk.total_gigabytes,
              warning: disk.free_gigabytes < 100}));
        }
        machine.replaceChildren(Panel.element("div", {class: "metric-tiles"}, tiles));
        trainings.replaceChildren(Panel.renderTrainingRows(system.trainings));
        const steps = samples.samples.map((sample) => Math.round((sample.time - Date.now() / 1000) / 60 * 10) / 10);
        const series = (name, key) => ({name, steps, values: samples.samples.map((sample) => sample[key] ?? NaN)});
        history.replaceChildren(
          Panel.lineChart({title: "GPU utilization (%), last hour in minutes", series: [
            series("GPU utilization", "gpu_utilization_percent")], height: 150}),
          Panel.lineChart({title: "Available memory (GB), last hour in minutes", series: [
            series("Available memory", "available_memory_gigabytes")], height: 150}));
      } catch (error) {
        machine.replaceChildren(Panel.errorBox(error));
      }
    });

    // Runs and jobs, every fifteen seconds
    Panel.every(15000, async () => {
      try {
        const [runs, jobList] = await Promise.all([Panel.api("/api/runs/list"), Panel.api("/api/jobs/list")]);
        if (!Panel.isCurrentRender(token)) return;
        activeRuns.replaceChildren(Panel.runsTable(runs.runs.slice(0, 8), {filter: false}));
        jobs.replaceChildren(Panel.jobsTable(jobList.jobs.slice(0, 8)));
      } catch (error) {
        activeRuns.replaceChildren(Panel.errorBox(error));
      }
    });
  },
});
