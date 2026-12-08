/*
Machine page of the control panel (machine_resources.py): where the memory goes (the split of the kernel with the GPU
memory of the processes, the available memory against the margin of the training queue over the last hour, every
application with its resident, proportional and GPU memory, the trainings stopped from there), the GPU with its
processes, the Docker containers (Triton) with their memory, and the disk space of every run split by part.
*/
"use strict";

// Colours of the parts of the memory bar
Panel.memoryColours = {processes: "#82aaff", gpu: "#c792ea", cache: "#addb67", kernel: "#f78c6c", other: "#637777",
  free: "#1d3b53"};

// Bar of the memory of the machine split into its parts, with its legend
Panel.memoryBar = function (parts, total) {
  return Panel.element("div", {}, [
    Panel.element("div", {class: "memory-bar"}, parts.filter((part) => part.gigabytes > 0).map((part) =>
      Panel.element("span", {title: `${part.name}: ${Panel.format.gigabytes(part.gigabytes)}`,
        style: {width: `${100 * part.gigabytes / total}%`, background: part.colour}}))),
    Panel.element("div", {class: "chart-legend"}, parts.map((part) => Panel.element("span", {}, [
      Panel.element("span", {class: "swatch", style: {background: part.colour}}),
      `${part.name} ${Panel.format.gigabytes(part.gigabytes)}`])))]);
};

// Charts of the last hour of the machine: the given sample keys, one chart each
Panel.machineHistoryCharts = function (samples, charts) {
  const steps = samples.map((sample) => Math.round((sample.time - Date.now() / 1000) / 60 * 10) / 10);
  return Panel.element("div", {class: "charts"}, charts.map(({title, lines}) => Panel.lineChart({title, height: 170,
    xLabel: "minutes", series: lines.map(({name, key, constant}) => ({name, steps,
      values: samples.map((sample) => constant ?? sample[key] ?? NaN)}))})));
};

// Memory tab: the split, the last hour and the applications
Panel.renderMachineMemory = function (panel) {
  const summary = Panel.element("div", {}, [Panel.loading()]);
  const history = Panel.element("div");
  const groupsHolder = Panel.element("div");
  panel.append(Panel.card("Memory", [summary, history], [], {icon: "memory-stick"}), Panel.card("Applications by memory", [
    Panel.element("p", {class: "muted"}, ["Processes grouped with their loader workers and helpers. Resident memory " +
      "counts the pages a forked worker shares in every worker; proportional memory counts them once. On this " +
      "machine the GPU memory is taken from the same memory, without being counted as process memory."]),
    groupsHolder]));
  Panel.every(10000, async () => {
    if (panel.hidden || !document.body.contains(panel)) return;
    try {
      const [answer, samples] = await Promise.all([Panel.api("/api/machine/memory"), Panel.api("/api/system/history")]);
      const memory = answer.memory, gpu = answer.gpu_process_gigabytes || 0;
      const kernel = memory.reclaimable_kernel_gigabytes + memory.shared_gigabytes;
      const other = Math.max(0, memory.total_gigabytes - memory.free_gigabytes - memory.anonymous_gigabytes - gpu -
        memory.page_cache_gigabytes - kernel);
      const belowMargin = memory.available_gigabytes < answer.margin_gigabytes;
      summary.replaceChildren(Panel.element("div", {class: "metric-tiles"}, [
        Panel.dashboardTile("Available", Panel.format.gigabytes(memory.available_gigabytes),
          `margin of the queue ${Panel.format.gigabytes(answer.margin_gigabytes)}` + (belowMargin ? " · below" : ""),
          {icon: "memory-stick", fraction: 1 - memory.available_gigabytes / memory.total_gigabytes,
            warning: belowMargin}),
        Panel.dashboardTile("Processes", Panel.format.gigabytes(memory.anonymous_gigabytes), "anonymous memory",
          {icon: "cpu"}),
        Panel.dashboardTile("GPU memory", answer.gpu_process_gigabytes === null ? "–" : Panel.format.gigabytes(gpu),
          "of the processes on the GPU", {icon: "gauge"}),
        Panel.dashboardTile("Page cache", Panel.format.gigabytes(memory.page_cache_gigabytes),
          "files read, given back when needed", {icon: "file-text"}),
        Panel.dashboardTile("Swap used", Panel.format.gigabytes(memory.swap_used_gigabytes),
          `of ${Panel.format.gigabytes(memory.swap_total_gigabytes)}`, {icon: "hard-drive",
            fraction: memory.swap_total_gigabytes ? memory.swap_used_gigabytes / memory.swap_total_gigabytes : null}),
        Panel.dashboardTile("Total", Panel.format.gigabytes(memory.total_gigabytes), "", {icon: "layers"})]),
        Panel.memoryBar([
          {name: "Processes", gigabytes: memory.anonymous_gigabytes, colour: Panel.memoryColours.processes},
          {name: "GPU", gigabytes: gpu, colour: Panel.memoryColours.gpu},
          {name: "Page cache", gigabytes: memory.page_cache_gigabytes, colour: Panel.memoryColours.cache},
          {name: "Kernel caches and shared", gigabytes: kernel, colour: Panel.memoryColours.kernel},
          {name: "Other", gigabytes: other, colour: Panel.memoryColours.other},
          {name: "Free", gigabytes: memory.free_gigabytes, colour: Panel.memoryColours.free}],
        memory.total_gigabytes));
      history.replaceChildren(Panel.machineHistoryCharts(samples.samples, [
        {title: "Available memory (GB) over the last hour", lines: [
          {name: "Available", key: "available_memory_gigabytes"},
          {name: "Margin of the queue", constant: answer.margin_gigabytes}]},
        {title: "Page cache and swap used (GB) over the last hour", lines: [
          {name: "Page cache", key: "page_cache_gigabytes"}, {name: "Swap used", key: "swap_used_gigabytes"}]}]));
      const gigabytesColumn = (title, key) => ({title, class: "numeric", value: (group) => group[key] ?? -1,
        render: (group) => group[key] === null ? "–" : Panel.format.number(group[key], 2)});
      const filterInput = groupsHolder.querySelector("input");
      const filterText = filterInput ? filterInput.value : "";
      groupsHolder.replaceChildren(Panel.table({columns: [
        {title: "Kind", value: (group) => group.kind, render: (group) => Panel.element("span",
          {class: `badge kind-${group.kind}`}, [group.kind])},
        {title: "Application", class: "wrap", value: (group) => `${group.label} ${group.command}`,
          render: (group) => Panel.element("span", {title: group.command}, [group.label])},
        {title: "User", value: (group) => group.user},
        {title: "Processes", class: "numeric", value: (group) => group.process_count},
        gigabytesColumn("Resident GB", "resident_gigabytes"), gigabytesColumn("Proportional GB", "proportional_gigabytes"),
        gigabytesColumn("GPU GB", "gpu_gigabytes"),
        {title: "Started", value: (group) => group.started || 0, render: (group) => Panel.format.date(group.started)},
        {title: "", render: (group) => group.kind === "training" ? Panel.element("button", {class: "small", onclick:
          async () => {
            if (!await Panel.confirm("Stop the training", `Send Ctrl+C to process ${group.process_identifier}? The ` +
              "training saves its checkpoint and exits.", "Stop", "danger")) return;
            await Panel.api("/api/jobs/stop_process", {body: {process_identifier: group.process_identifier}});
            Panel.toast("Interrupt sent: the training saves and stops.");
          }}, ["Stop (Ctrl+C)"]) : ""},
      ], rows: answer.groups, filterPlaceholder: "Filter the applications"}));
      const newFilter = groupsHolder.querySelector("input");
      if (newFilter && filterText) { newFilter.value = filterText; newFilter.dispatchEvent(new Event("input")); }
    } catch (error) {
      summary.replaceChildren(Panel.errorBox(error));
    }
  });
};

// GPU tab: every GPU, its last hour and the applications holding GPU memory
Panel.renderMachineGpu = function (panel) {
  const tiles = Panel.element("div", {}, [Panel.loading()]);
  const history = Panel.element("div");
  const processes = Panel.element("div");
  panel.append(Panel.card("GPU", [tiles, history], [], {icon: "gauge"}), Panel.card("Applications on the GPU",
    [processes], [], {icon: "boxes"}));
  Panel.every(10000, async () => {
    if (panel.hidden || !document.body.contains(panel)) return;
    try {
      const [system, samples, memory] = await Promise.all([Panel.api("/api/system/status"),
        Panel.api("/api/system/history"), Panel.api("/api/machine/memory")]);
      tiles.replaceChildren(Panel.element("div", {class: "metric-tiles"}, system.gpus.flatMap((gpu) => [
        Panel.dashboardTile(`GPU ${gpu.index} utilization`, `${Panel.format.number(gpu.utilization_percent, 0)} %`,
          gpu.name, {icon: "gauge", fraction: (gpu.utilization_percent || 0) / 100}),
        Panel.dashboardTile("Power", `${Panel.format.number(gpu.power_watts, 0)} W`, "", {icon: "zap"}),
        Panel.dashboardTile("Temperature", `${Panel.format.number(gpu.temperature_celsius, 0)} °C`, "",
          {icon: "thermometer"}),
        Panel.dashboardTile("Memory", gpu.memory_total_megabytes ? `${Panel.format.number(
          gpu.memory_used_megabytes / 1024, 1)} GB` : Panel.format.gigabytes(memory.gpu_process_gigabytes),
          gpu.memory_total_megabytes ? `of ${Panel.format.number(gpu.memory_total_megabytes / 1024, 1)} GB`
            : "shared with the processor"),
      ])));
      history.replaceChildren(Panel.machineHistoryCharts(samples.samples, [
        {title: "GPU utilization (%) over the last hour", lines: [{name: "Utilization", key: "gpu_utilization_percent"}]},
        {title: "GPU power (W) over the last hour", lines: [{name: "Power", key: "gpu_power_watts"}]},
        {title: "GPU temperature (°C) over the last hour", lines: [{name: "Temperature", key: "gpu_temperature_celsius"}]},
        {title: "Load (one minute) over the last hour", lines: [{name: "Load", key: "load_one_minute"}]}]));
      processes.replaceChildren(Panel.table({columns: [
        {title: "Application", class: "wrap", value: (group) => group.label,
          render: (group) => Panel.element("span", {title: group.command}, [group.label])},
        {title: "Process", class: "numeric", value: (group) => group.process_identifier},
        {title: "GPU GB", class: "numeric", value: (group) => group.gpu_gigabytes,
          render: (group) => Panel.format.number(group.gpu_gigabytes, 2)},
        {title: "Proportional GB", class: "numeric", value: (group) => group.proportional_gigabytes ?? -1,
          render: (group) => Panel.format.number(group.proportional_gigabytes, 2)},
      ], rows: memory.groups.filter((group) => group.gpu_gigabytes !== null), emptyText: "No process on the GPU."}));
    } catch (error) {
      tiles.replaceChildren(Panel.errorBox(error));
    }
  });
};

// Containers tab: the Docker containers with their memory and processor use
Panel.renderMachineContainers = function (panel) {
  const holder = Panel.element("div", {}, [Panel.loading("Asking Docker…")]);
  panel.append(Panel.card("Docker containers", [holder], [Panel.element("a", {class: "button small",
    href: Panel.href("serving")}, ["Serving page"])]));
  Panel.every(15000, async () => {
    if (panel.hidden || !document.body.contains(panel)) return;
    try {
      const answer = await Panel.api("/api/machine/containers");
      holder.replaceChildren(answer.available ? Panel.table({columns: [
        {title: "Container", value: (container) => container.name},
        {title: "Memory", value: (container) => container.memory_usage},
        {title: "Memory %", class: "numeric", value: (container) => parseFloat(container.memory_percent),
          render: (container) => container.memory_percent},
        {title: "Processor %", class: "numeric", value: (container) => parseFloat(container.processor_percent),
          render: (container) => container.processor_percent},
        {title: "Processes", class: "numeric", value: (container) => Number(container.processes)},
        {title: "Network in / out", value: (container) => container.network},
        {title: "Disk read / written", value: (container) => container.disk},
      ], rows: answer.containers, emptyText: "No container running."})
        : Panel.element("p", {class: "error-text"}, [answer.error]));
    } catch (error) {
      holder.replaceChildren(Panel.errorBox(error));
    }
  });
};

// Storage tab: the disks, then the runs by disk space split by part, measured in the background
Panel.renderMachineStorage = async function (panel) {
  const disks = Panel.element("div", {}, [Panel.loading()]);
  const runsHolder = Panel.element("div", {}, [Panel.loading("Measuring the runs…")]);
  const refreshButton = Panel.actionButton("Measure again", async () => {
    await Panel.api("/api/machine/storage", {query: {refresh: "1"}});
    poll();
  }, {kind: "small"});
  panel.append(Panel.card("Disks", [disks], [], {icon: "hard-drive"}), Panel.card("Runs by disk space", [runsHolder],
    [refreshButton], {icon: "flask-conical"}));
  const system = await Panel.api("/api/system/status");
  disks.replaceChildren(...system.disks.map((disk) => Panel.element("div", {class: "disk-row"}, [
    Panel.element("span", {class: "disk-name"}, [disk.folder]),
    Panel.progressBar(1 - disk.free_gigabytes / disk.total_gigabytes, `${Panel.format.gigabytes(disk.free_gigabytes)} ` +
      `free of ${Panel.format.gigabytes(disk.total_gigabytes)}`)])));
  const categories = ["Checkpoints", "TensorBoard", "Evaluations", "Exports", "Other"];
  const poll = async () => {
    if (!document.body.contains(panel)) return;
    const state = await Panel.api("/api/machine/storage");
    const totals = Object.fromEntries(categories.map((category) => [category, state.runs.reduce((sum, run) =>
      sum + (run.categories[category] || 0), 0)]));
    const total = Object.values(totals).reduce((sum, value) => sum + value, 0);
    runsHolder.replaceChildren(
      Panel.element("p", {class: "muted"}, [state.measuring ? `Measuring ${state.progress} of ${state.total} runs…`
        : `${state.runs.length} runs measured ${Panel.format.date(state.measured)}, ${Panel.format.bytes(total)} in all.`]),
      Panel.element("div", {class: "metric-tiles"}, categories.map((category) => Panel.dashboardTile(category,
        Panel.format.bytes(totals[category]), total ? `${(100 * totals[category] / total).toFixed(1)} %` : ""))),
      Panel.table({columns: [
        {title: "Run", class: "wrap", value: (run) => run.run_name, render: (run) => Panel.element("a",
          {href: Panel.href("run", {run: run.run_folder})}, [run.run_name])},
        {title: "Folder", class: "wrap", value: (run) => run.experiments_root,
          render: (run) => run.experiments_root.split("/").pop()},
        {title: "Total", class: "numeric", value: (run) => run.total_bytes, render: (run) => Panel.format.bytes(run.total_bytes)},
        ...categories.map((category) => ({title: category, class: "numeric", value: (run) => run.categories[category] || 0,
          render: (run) => run.categories[category] ? Panel.format.bytes(run.categories[category]) : "–"})),
        {title: "Saved iterations", class: "numeric", value: (run) => run.checkpoint_count},
      ], rows: state.runs, filterPlaceholder: "Filter the runs", emptyText: state.measuring ? "Measuring…" : "No run."}));
    if (state.measuring) setTimeout(poll, 2000);
  };
  poll();
};

Panel.registerPage({
  id: "machine", section: "overview", title: "Machine", order: 3, icon: "cpu",
  description: "Memory by application, GPU, containers and disk space of the machine.",
  async render(container, parameters) {
    container.append(Panel.tabs([
      {id: "memory", title: "Memory", render: (panel) => Panel.renderMachineMemory(panel)},
      {id: "gpu", title: "GPU", render: (panel) => Panel.renderMachineGpu(panel)},
      {id: "containers", title: "Containers", render: (panel) => Panel.renderMachineContainers(panel)},
      {id: "storage", title: "Disk Space", render: (panel) => Panel.renderMachineStorage(panel)},
    ], parameters));
  },
});
