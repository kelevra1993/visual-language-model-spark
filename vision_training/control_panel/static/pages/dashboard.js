/*
Dashboard of the control panel: the machine (GPU, memory against the margin of the training queue, disks, load) with
its last hour, the trainings running (from the panel or a terminal) with their progress and a stop button, the jobs
and viewers of the panel, the most recently active runs, and the shortcuts to the main pages.
*/
"use strict";

Panel.dashboardTile = function (label, value, detail = "") {
  return Panel.element("div", {class: "metric-tile"}, [Panel.element("div", {class: "metric-label"}, [label]),
    Panel.element("div", {class: "metric-value"}, [value]), Panel.element("div", {class: "metric-detail"}, [detail])]);
};

// Run of the runs list matching a training process, by its configuration file's experiment folder and recent activity
Panel.renderTrainingRows = function (trainings, runs) {
  return Panel.table({
    columns: [
      {title: "Process", value: (training) => training.process_identifier},
      {title: "Configuration", value: (training) => training.configuration_path || training.command.join(" "),
        render: (training) => training.configuration_path
          ? Panel.element("a", {href: Panel.href("configurations", {path: training.configuration_path})},
            [training.configuration_path.split("/").slice(-2).join("/")]) : training.command.join(" "), class: "wrap"},
      {title: "Running for", value: (training) => training.started,
        render: (training) => Panel.format.duration(Date.now() / 1000 - training.started)},
      {title: "Memory", value: (training) => training.resident_gigabytes,
        render: (training) => `${Panel.format.gigabytes(training.resident_gigabytes)} + ${training.worker_count} workers`},
      {title: "", render: (training) => Panel.element("button", {class: "small", onclick: async () => {
        if (!await Panel.confirm("Stop the training", `Send Ctrl+C to process ${training.process_identifier}? ` +
          "The training saves a checkpoint, then exits.", "Stop")) return;
        try {
          await Panel.api("/api/jobs/stop_process", {body: {process_identifier: training.process_identifier}});
          Panel.toast("Interrupt sent.");
        } catch (error) { Panel.toast(error.message, "error"); }
      }}, ["Stop"])},
    ], rows: trainings, emptyText: "No training running."});
};

Panel.registerPage({
  id: "dashboard", section: "overview", title: "Dashboard", order: 1,
  async render(container) {
    const token = Panel.renderToken;
    const machine = Panel.element("div", {}, [Panel.loading()]);
    const history = Panel.element("div", {class: "charts"});
    const trainings = Panel.element("div", {}, [Panel.loading()]);
    const activeRuns = Panel.element("div", {}, [Panel.loading()]);
    const jobs = Panel.element("div", {}, [Panel.loading()]);
    const shortcuts = Panel.element("div", {class: "row"}, [
      Panel.element("a", {class: "button primary", href: Panel.href("configurations")}, ["Configure and launch"]),
      Panel.element("a", {class: "button", href: Panel.href("runs")}, ["Browse runs"]),
      Panel.element("a", {class: "button", href: Panel.href("services")}, ["TensorBoard and MLflow"]),
      Panel.element("a", {class: "button", href: Panel.href("tools")}, ["Scripts"]),
      window.Notification && Notification.permission === "default" ? Panel.element("button", {onclick: async () => {
        await Notification.requestPermission();
      }}, ["Notify me when jobs end"]) : null]);
    container.append(Panel.card("Machine", [machine, history]), Panel.card(null, [shortcuts]),
      Panel.card("Trainings running", [trainings]), Panel.card("Recently active runs", [activeRuns],
        [Panel.element("a", {class: "button small", href: Panel.href("runs")}, ["All runs"])]),
      Panel.card("Jobs of the panel", [jobs], [Panel.element("a", {class: "button small", href: Panel.href("jobs")},
        ["All jobs"])]));

    // Machine state and its last hour, every five seconds
    Panel.every(5000, async () => {
      try {
        const [system, samples] = await Promise.all([Panel.api("/api/system/status"),
          Panel.api("/api/system/history")]);
        if (!Panel.isCurrentRender(token)) return;
        const tiles = [];
        for (const gpu of system.gpus) {
          tiles.push(Panel.dashboardTile(`GPU ${gpu.index}`, `${Panel.format.number(gpu.utilization_percent, 0)} %`,
            `${gpu.name} · ${Panel.format.number(gpu.power_watts, 0)} W · ${Panel.format.number(gpu.temperature_celsius, 0)} °C` +
            (gpu.memory_total_megabytes ? ` · ${Panel.format.number(gpu.memory_used_megabytes / 1024, 1)} / ` +
              `${Panel.format.number(gpu.memory_total_megabytes / 1024, 1)} GB` : "")));
        }
        tiles.push(Panel.dashboardTile("Available memory", Panel.format.gigabytes(system.memory.available_gigabytes),
          `of ${Panel.format.gigabytes(system.memory.total_gigabytes)}` +
          (system.memory.available_gigabytes < 25 ? " · below the 25 GB margin" : "")));
        tiles.push(Panel.dashboardTile("Load", Panel.format.number(system.load.load_one_minute, 1),
          `${system.load.processor_count} processors`));
        for (const disk of system.disks) {
          tiles.push(Panel.dashboardTile(`Disk of ${disk.folder.split("/").slice(-2).join("/")}`,
            Panel.format.gigabytes(disk.free_gigabytes), `free of ${Panel.format.gigabytes(disk.total_gigabytes)}`));
        }
        machine.replaceChildren(Panel.element("div", {class: "metric-tiles"}, tiles));
        trainings.replaceChildren(Panel.renderTrainingRows(system.trainings));
        const steps = samples.samples.map((sample) => Math.round((sample.time - Date.now() / 1000) / 60 * 10) / 10);
        const series = (name, key) => ({name, steps, values: samples.samples.map((sample) => sample[key] ?? NaN)});
        history.replaceChildren(
          Panel.lineChart({title: "GPU utilization (%) over the last hour", series: [
            series("GPU utilization", "gpu_utilization_percent")], height: 150, xLabel: "minutes"}),
          Panel.lineChart({title: "Available memory (GB) over the last hour", series: [
            series("Available memory", "available_memory_gigabytes")], height: 150, xLabel: "minutes"}));
      } catch (error) {
        machine.replaceChildren(Panel.errorBox(error));
      }
    });

    // Runs and jobs, every fifteen seconds
    Panel.every(15000, async () => {
      try {
        const [runs, jobList] = await Promise.all([Panel.api("/api/runs/list"), Panel.api("/api/jobs/list")]);
        if (!Panel.isCurrentRender(token)) return;
        activeRuns.replaceChildren(Panel.runsTable(runs.runs.slice(0, 10), {filter: false}));
        jobs.replaceChildren(Panel.jobsTable(jobList.jobs.slice(0, 10)));
      } catch (error) {
        activeRuns.replaceChildren(Panel.errorBox(error));
      }
    });
  },
});
