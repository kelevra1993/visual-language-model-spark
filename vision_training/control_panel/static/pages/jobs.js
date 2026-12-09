/*
Jobs page of the control panel: every job the panel launched (trainings, evaluations, exports, scripts, viewers) with
its status, the console of the chosen job followed live with its stop buttons, the training queue with its settings
(trainings launched at once at most, memory margin, pause) and the removal of the records of ended jobs, the removals
run after a few seconds during which a toast offers to undo them.
*/
"use strict";

// Table of jobs, shared with the dashboard
Panel.jobsTable = function (jobs, {filter = false} = {}) {
  return Panel.table({
    columns: [
      {title: "Status", value: (job) => job.status, render: (job) => Panel.statusBadge(job.status)},
      {title: "Kind", value: (job) => job.kind},
      {title: "Title", value: (job) => job.title, render: (job) => Panel.element("a",
        {href: Panel.href("jobs", {job: job.job_identifier})}, [job.title]), class: "wrap"},
      {title: "Started", value: (job) => job.started || job.created,
        render: (job) => Panel.format.ago(job.started || job.created)},
      {title: "Duration", value: (job) => job.started ? ((job.ended ? new Date(job.ended) : new Date()) -
        new Date(job.started)) / 1000 : null,
        render: (job) => job.started ? Panel.format.duration(((job.ended ? new Date(job.ended) : new Date()) -
          new Date(job.started)) / 1000) : "–"},
      {title: "Time left", value: (job) => job.training_progress?.seconds_left ?? null,
        render: (job) => job.training_progress?.seconds_left != null ? Panel.element("span",
          {title: `iteration ${Panel.format.integer(job.training_progress.last_iteration)}`},
          [Panel.format.duration(job.training_progress.seconds_left)]) : ""},
      {title: "Run", value: (job) => job.related?.run_folder || "",
        render: (job) => job.related?.run_folder ? Panel.element("a",
          {href: Panel.href("run", {run: job.related.run_folder})}, [job.related.run_folder.split("/").pop()]) : "",
        class: "wrap"},
    ], rows: jobs, onRowClick: (job) => Panel.navigate("jobs", {job: job.job_identifier}),
    filterPlaceholder: filter ? "Filter jobs (status, kind, title)" : null, emptyText: "No job yet."});
};

// Training queue: its entries with their order and removal, the reason the next one waits, and its settings
Panel.renderQueue = async function (container) {
  const answer = await Panel.api("/api/jobs/queue");
  const state = answer.state;
  const queue = answer.queue.filter((entry) => !Panel.pendingUndoKeys.has(`queue:${entry.queue_identifier}`));
  const change = async (entry, action) => {
    await Panel.api("/api/jobs/queue/change", {body: {queue_identifier: entry.queue_identifier, action}});
    await Panel.renderQueue(container);
  };
  const settingsForm = Panel.element("div", {class: "row"}, [
    Panel.element("label", {}, ["Trainings at once ",
      Panel.element("input", {type: "number", min: 1, max: 8, value: state.settings.maximum_parallel_trainings,
        style: {width: "64px"}, onchange: async (event) => {
          await Panel.api("/api/jobs/settings", {body: {maximum_parallel_trainings: Number(event.target.value)}});
          Panel.toast("Saved.");
        }})]),
    Panel.element("label", {}, ["Memory margin (GB) ",
      Panel.element("input", {type: "number", min: 0, step: 1, value: state.settings.minimum_available_memory_gigabytes,
        style: {width: "72px"}, onchange: async (event) => {
          await Panel.api("/api/jobs/settings", {body: {minimum_available_memory_gigabytes: Number(event.target.value)}});
          Panel.toast("Saved.");
        }})]),
    Panel.element("button", {onclick: async () => {
      await Panel.api("/api/jobs/settings", {body: {queue_paused: !state.settings.queue_paused}});
      await Panel.renderQueue(container);
    }}, [Panel.icon(state.settings.queue_paused ? "play" : "pause"),
      state.settings.queue_paused ? "Resume the queue" : "Pause the queue"])]);
  container.replaceChildren(
    state.can_launch ? Panel.informationBox(`Ready: the next queued training starts within ten seconds ` +
      `(${state.running_trainings} running, ${Panel.format.gigabytes(state.available_gigabytes)} available).`)
      : Panel.element("div", {class: "warning-box row"}, [Panel.icon("triangle-alert"), `Waiting: ${state.reason}`]),
    Panel.table({columns: [
      {title: "#", render: (entry) => String(queue.indexOf(entry) + 1)},
      {title: "Training", value: (entry) => entry.title, class: "wrap"},
      {title: "Configuration", value: (entry) => entry.configuration_path, render: (entry) => Panel.element("a",
        {href: Panel.href("configurations", {path: entry.configuration_path})},
        [entry.configuration_path.split("/").slice(-2).join("/")]), class: "wrap"},
      {title: "Queued", value: (entry) => entry.queued, render: (entry) => Panel.format.ago(entry.queued)},
      {title: "", render: (entry) => Panel.element("div", {class: "row"}, [
        Panel.element("button", {class: "small", onclick: () => change(entry, "up")}, ["↑"]),
        Panel.element("button", {class: "small", onclick: () => change(entry, "down")}, ["↓"]),
        Panel.element("button", {class: "small danger", onclick: () => {
          Panel.undoableAction(`${entry.title} removed from the queue.`, () => Panel.api("/api/jobs/queue/change",
            {body: {queue_identifier: entry.queue_identifier, action: "remove"}}), {keys: [`queue:${entry.queue_identifier}`],
            onSettled: () => Panel.renderQueue(container).catch((error) => Panel.toast(error.message, "error"))});
          Panel.renderQueue(container).catch((error) => Panel.toast(error.message, "error"));
        }}, ["Remove"])])},
    ], rows: queue, emptyText: Panel.emptyState("inbox", "The queue is empty", "Queue trainings from a " +
      "launch file: they start one after the other within the limits below.", [Panel.element("a",
      {class: "button small", href: Panel.href("configurations")}, [Panel.icon("file-cog"), "Open the launch files"])])}),
    Panel.element("div", {style: {marginTop: "14px"}}, [settingsForm]));
};

// Module of a script job ('python -m <module> ...'), null for a job the Scripts page cannot open (a service, a training)
Panel.jobModule = function (job) {
  const moduleIndex = job.command.indexOf("-m");
  if (job.kind === "training" || moduleIndex < 0) return null;
  const module = job.command[moduleIndex + 1];
  return /^(scripts|vision_training)\./.test(module || "") ? module : null;
};

// Opening of the Scripts form of a job filled with its arguments: each '--flag value', '--flag=value' or bare flag of
// the command is matched to the argument of the parser owning that flag, the positional values taken in order
Panel.openJobInForm = async function (job) {
  const module = Panel.jobModule(job);
  const tool = (await Panel.api("/api/tools/list")).tools.find((item) => item.module === module);
  if (!tool) throw new Error(`The Scripts page does not list ${module}.`);
  const byFlag = {};
  for (const argument of tool.parser.arguments) for (const flag of argument.option_strings) byFlag[flag] = argument;
  const positionals = tool.parser.arguments.filter((argument) => !argument.option_strings.length);
  const tokens = job.command.slice(job.command.indexOf("-m") + 2);
  const values = {};
  for (let index = 0; index < tokens.length; index += 1) {
    const token = tokens[index];
    if (!token.startsWith("-") || !(token.split("=")[0] in byFlag)) {
      const positional = positionals.shift();
      if (positional) values[positional.dest] = token;
      continue;
    }
    const [flag, ...inline] = token.split("=");
    const argument = byFlag[flag];
    if (["store_true", "store_false"].includes(argument.kind)) { values[argument.dest] = "true"; continue; }
    if (argument.kind === "boolean_optional") { values[argument.dest] = String(!flag.startsWith("--no-")); continue; }
    if (inline.length) { values[argument.dest] = inline.join("="); continue; }
    const collected = [];
    while (index + 1 < tokens.length && !(tokens[index + 1].split("=")[0] in byFlag)) {
      collected.push(tokens[index + 1]);
      index += 1;
      if (!(argument.nargs === "+" || argument.nargs === "*")) break;
    }
    values[argument.dest] = collected.join(" ");
  }
  Panel.navigate("tools", {module, ...values});
};

Panel.registerPage({
  id: "jobs", section: "overview", title: "Jobs And Queue", order: 2, icon: "list-checks",
  description: "Every job launched from the panel with its live console, and the training queue.",
  async render(container, parameters) {
    const token = Panel.renderToken;
    if (parameters.job) {
      const back = Panel.element("a", {class: "button small", href: Panel.href("jobs")}, ["← All jobs"]);
      const details = Panel.element("div");
      container.append(Panel.element("div", {class: "row", style: {marginBottom: "10px"}}, [back]), details,
        Panel.jobConsole(parameters.job, {height: "calc(100vh - 300px)", onStatus: (job) => {
          details.replaceChildren(Panel.card("Job", [Panel.keyValues([
            ["Kind", job.kind], ["Command", Panel.element("code", {}, [job.command.join(" ")])],
            ["Folder", job.working_folder], ["Job folder", job.job_folder],
            job.related?.run_folder ? ["Run", Panel.element("a", {href: Panel.href("run", {run: job.related.run_folder})},
              [job.related.run_folder])] : null,
            job.related?.configuration_path ? ["Configuration", Panel.element("a",
              {href: Panel.href("configurations", {path: job.related.configuration_path})},
              [job.related.configuration_path])] : null,
            job.related?.port ? ["Address", Panel.element("a", {href: `http://${location.hostname}:${job.related.port}/`,
              target: "_blank"}, [`http://${location.hostname}:${job.related.port}/`])] : null,
          ])], [Panel.jobModule(job) ? Panel.actionButton("Run again with changes", () => Panel.openJobInForm(job),
            {kind: "small", icon: "rotate-ccw", title: "Open the form of the script filled with the arguments of " +
            "this job"}) : null, ...(["running", "starting"].includes(job.status) ? [] : [Panel.actionButton(
            "Remove the record", async () => {
            Panel.undoableAction(`The record of ${job.title} removed.`, () => Panel.api("/api/jobs/remove",
              {body: {job: job.job_identifier}}), {keys: [`job:${job.job_identifier}`]});
            Panel.navigate("jobs");
          }, {kind: "small danger"})])].filter(Boolean)));
        }}));
      return;
    }
    const queue = Panel.element("div", {}, [Panel.loading()]);
    const jobList = Panel.element("div", {}, [Panel.loading()]);
    let statusFilter = "all";
    let lastJobs = [];
    const table = Panel.jobsTable([], {filter: true});
    const drawJobs = () => {
      const shown = lastJobs.filter((job) => !Panel.pendingUndoKeys.has(`job:${job.job_identifier}`) &&
        (statusFilter === "all" || job.status === statusFilter ||
        (statusFilter === "active" && ["running", "starting"].includes(job.status))));
      if (!jobList.contains(table)) jobList.replaceChildren(table);
      table.update(shown);
    };
    const filters = Panel.segmented(["all", "active", "finished", "failed", "stopped", "lost"].map((value) =>
      ({value, label: Panel.humanizeName(value)})), "all", (value) => { statusFilter = value; drawJobs(); });
    container.append(Panel.card("Training queue", [queue], [], {icon: "list-ordered"}),
      Panel.card("Jobs", [jobList], [filters,
      Panel.actionButton("Remove ended records", async () => {
        const ended = lastJobs.filter((job) => !["running", "starting"].includes(job.status) &&
          !Panel.pendingUndoKeys.has(`job:${job.job_identifier}`));
        if (!ended.length) { Panel.toast("No ended job to remove."); return; }
        Panel.undoableAction(`The console and record of ${ended.length} ended jobs removed; their outputs (runs, ` +
          "exports) are kept.", async () => {
          for (const job of ended) await Panel.api("/api/jobs/remove", {body: {job: job.job_identifier}});
        }, {keys: ended.map((job) => `job:${job.job_identifier}`), onSettled: () => drawJobs()});
        drawJobs();
      }, {kind: "small ghost", icon: "trash-2"})], {icon: "list-checks"}));
    Panel.every(5000, async () => {
      try {
        const answer = await Panel.api("/api/jobs/list");
        if (!Panel.isCurrentRender(token)) return;
        lastJobs = answer.jobs;
        drawJobs();
      } catch (error) {
        jobList.replaceChildren(Panel.errorBox(error));
      }
    });
    Panel.every(10000, () => Panel.renderQueue(queue).catch((error) => queue.replaceChildren(Panel.errorBox(error))));
  },
});
