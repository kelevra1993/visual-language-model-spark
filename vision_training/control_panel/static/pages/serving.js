/*
Serving page of the control panel (routes of serving.py): the Triton server of
vision_training/deployment/triton/docker-compose.yml (its container, health, models with their configuration, metadata
and statistics, its log, and its start, stop and restart after a confirmation), the model repositories written by
export_model.py with their files and the run every model came from, the exports and parity reports of the runs with
the forms of the export, the throughput measurement and the half precision trial, a test request sending images to a
served model, and the results of the serving benchmark as tables and charts. The address '#/serving?run=<folder>'
opens the exports of that run and proposes it for the test request; the Exports entry of the sidebar opens the
exports tab.
*/
"use strict";

Panel.serving = {};

// Badge of a state given by docker or Triton, coloured like the job statuses
Panel.serving.stateBadge = function (text, colour) {
  return Panel.element("span", {class: `badge status-${colour}`}, [text]);
};

// Colour of the state of a served model
Panel.serving.modelStateColour = function (state) {
  if (state === "READY") return "ready";
  if (state === "UNAVAILABLE") return "failed";
  if (state === "LOADING") return "starting";
  return "idle";
};

// Average time of a request step in milliseconds, or a dash before any request
Panel.serving.formatMilliseconds = function (value, decimals = 2) {
  return value === null || value === undefined ? "–" : `${Panel.format.number(value, decimals)} milliseconds`;
};

// Shape of a tensor as Triton writes it (dimensions as texts, -1 for a free dimension)
Panel.serving.formatShape = function (shape) {
  return `[${(shape || []).map((dimension) => String(dimension)).join(", ")}]`;
};

// Opening of the address of a script form prefilled with values
Panel.serving.toolLink = function (label, module, values, kind = "") {
  return Panel.element("a", {class: `button ${kind}`.trim(), href: Panel.href("tools", {module, ...values}),
    title: `Open the form of ${module}`}, [label]);
};

// Link to the page of a run
Panel.serving.runLink = function (runFolder) {
  return Panel.element("a", {href: Panel.href("run", {run: runFolder})}, [runFolder.split("/").pop()]);
};

// Text files of an export opened in a dialog, the others (models) only listed
Panel.serving.isTextFile = function (name) {
  return /\.(json|pbtxt|md|txt|py|csv|log|yaml)$/i.test(name);
};

// Server tab: the compose server (container, image, ports, repository, health) with its buttons, the models it serves
// with their statistics, the other Triton containers of the machine and the log of a container, read every five
// seconds while the tab is shown
Panel.serving.renderServer = async function (panel, state) {
  const addressInput = Panel.element("input", {type: "text", value: state.address, style: {width: "170px"},
    title: "gRPC address of the Triton server (the compose server by default)"});
  const addressLabel = Panel.element("label", {class: "muted"}, ["gRPC address"]);
  const statusHolder = Panel.element("div", {}, [Panel.loading("Asking docker and the server…")]);
  const modelsHolder = Panel.element("div", {}, [Panel.loading()]);
  const containersHolder = Panel.element("div", {}, [Panel.loading()]);
  const actionsHolder = Panel.element("div", {class: "row"});
  const buttonsHolder = Panel.element("div", {class: "row"});
  const logContainerSelect = Panel.element("select", {});
  const logLinesSelect = Panel.element("select", {}, [100, 300, 1000, 5000].map((lines) =>
    Panel.element("option", {value: lines, selected: lines === 300}, [`last ${lines} lines`])));
  const logAutomaticCheckbox = Panel.element("input", {type: "checkbox"});
  const logText = Panel.element("pre", {class: "console", style: {height: "45vh"}}, ["Choose a container."]);
  let lastStatus = null, refreshing = false;

  // Log of the chosen container, kept scrolled to its end unless the user scrolled up
  const loadLog = async () => {
    if (!logContainerSelect.value) return;
    try {
      const answer = await Panel.api("/api/serving/logs", {query: {container: logContainerSelect.value,
        lines: logLinesSelect.value}});
      const atBottom = logText.scrollTop + logText.clientHeight >= logText.scrollHeight - 30;
      logText.innerHTML = Panel.consoleToHtml(answer.text || "(empty log)");
      if (atBottom) logText.scrollTop = logText.scrollHeight;
    } catch (error) {
      logText.replaceChildren(Panel.errorBox(error));
    }
  };
  logContainerSelect.addEventListener("change", loadLog);
  logLinesSelect.addEventListener("change", loadLog);

  // Start, stop and restart of the compose server, each confirmed with its command and followed as a job
  const controlButton = (action, label, kind, explanation) => Panel.actionButton(label, async () => {
    const command = lastStatus.commands[action].join(" ");
    const confirmed = await Panel.confirm(label, Panel.element("div", {}, [
      Panel.element("p", {}, [explanation]),
      Panel.element("pre", {class: "command-preview"}, [command])]), label, kind);
    if (!confirmed) return;
    const job = await Panel.api("/api/serving/control", {body: {action, confirmed: true}});
    Panel.showJob(job);
  }, {kind});

  // Status card: the container and the server, with the buttons the state allows
  const drawStatus = (status) => {
    const compose = status.compose;
    const container = status.container;
    const server = status.server;
    const containerBadge = !compose ? Panel.serving.stateBadge("unknown", "idle")
      : container === null ? Panel.serving.stateBadge("not created", "idle")
        : Panel.serving.stateBadge(container.status, container.running ? "running" : "stopped");
    const serverBadge = !server.reachable ? Panel.serving.stateBadge("does not answer", "stopped")
      : Panel.serving.stateBadge(server.ready ? "ready" : (server.live ? "live, not ready" : "not live"),
        server.ready ? "ready" : "starting");
    const pairs = [
      ["Server", Panel.element("span", {}, [serverBadge, " ", server.reachable ? `Triton ${server.version} at ` +
        `${server.address}` : `${server.address}: ${server.error}`])],
      ["Container", compose ? Panel.element("span", {}, [containerBadge, " ", compose.container_name,
        container && container.running ? ` · started ${Panel.format.ago(container.started_at)}` : "",
        container && !container.running && container.finished_at && !container.finished_at.startsWith("0001")
          ? ` · stopped ${Panel.format.ago(container.finished_at)}, exit code ${container.exit_code}` : "",
        container && container.error ? ` · ${container.error}` : ""]) : "–"],
      compose ? ["Image", Panel.element("span", {}, [compose.image, " ", status.image_present
        ? Panel.serving.stateBadge("on the machine", "ready")
        : Panel.serving.stateBadge("not pulled: the start pulls it first", "failed")])] : null,
      compose ? ["Ports", `HTTP ${compose.http_port} · gRPC ${compose.grpc_port} · metrics ${compose.metrics_port}`]
        : null,
      compose ? ["Model repository", Panel.element("span", {}, [
        Panel.element("a", {href: "javascript:void(0)", onclick: () => state.openRepository(compose.repository)},
          [compose.repository]), " ", status.repository_exists ? "" :
          Panel.serving.stateBadge("missing: export a run first", "failed")])] : null,
      compose ? ["Compose file", compose.compose_file] : null,
    ];
    statusHolder.replaceChildren(
      status.docker_error ? Panel.element("div", {class: "warning-box"}, [`Docker: ${status.docker_error}`]) : "",
      Panel.keyValues(pairs),
      Panel.element("p", {class: "muted"}, ["Triton loads the models of its repository when it starts: restart it " +
        "after an export to serve the new models."]));
    const running = container && container.running;
    const startButton = controlButton("start", "Start", "primary", "Starts the Triton container of the compose file " +
      "on the GPU, serving every model of its repository. Trainings running now share the GPU with it." +
      (status.image_present ? "" : " The image is not on the machine: docker pulls it first (about 14 GB)."));
    if (!status.repository_exists) {
      startButton.disabled = true;
      startButton.title = "No model repository yet: export a run first (docker would create the folder owned by root).";
    }
    buttonsHolder.replaceChildren(...(compose ? [
      running ? null : startButton,
      running ? controlButton("restart", "Restart", "", "Restarts the Triton container, which loads the models of " +
        "its repository again (the TensorRT engines are built again at the first requests).") : null,
      running ? controlButton("stop", "Stop", "danger", "Stops the Triton container: its clients get no answer until " +
        "it starts again.") : null] : []));
  };

  // Models card: every model of the repository index with its state and statistics, a click opening its details
  const drawModels = (server) => {
    if (!server.reachable) {
      modelsHolder.replaceChildren(Panel.element("p", {class: "muted"}, [`Triton does not answer at ${server.address}` +
        ": start it to see its models."]));
      return;
    }
    modelsHolder.replaceChildren(Panel.table({columns: [
      {title: "Model", value: (model) => model.name},
      {title: "Version", value: (model) => model.version},
      {title: "State", value: (model) => model.state, render: (model) => Panel.serving.stateBadge(model.state,
        Panel.serving.modelStateColour(model.state))},
      {title: "Task", value: (model) => model.task || "", render: (model) => model.task || "–"},
      {title: "Requests", value: (model) => model.statistics?.inference_count ?? null, class: "numeric",
        render: (model) => model.statistics ? Panel.format.integer(model.statistics.inference_count) : "–"},
      {title: "Batches run", value: (model) => model.statistics?.execution_count ?? null, class: "numeric",
        render: (model) => model.statistics ? Panel.format.integer(model.statistics.execution_count) : "–"},
      {title: "Average request", value: (model) => model.statistics?.steps.success.average_milliseconds ?? null,
        class: "numeric", render: (model) => Panel.serving.formatMilliseconds(
          model.statistics?.steps.success.average_milliseconds)},
      {title: "Last request", value: (model) => model.statistics?.last_inference ?? null,
        render: (model) => model.statistics?.last_inference ? Panel.format.ago(model.statistics.last_inference) : "–"},
      {title: "Reason", value: (model) => model.reason, class: "wrap", render: (model) => Panel.element("span",
        {class: "muted"}, [model.reason || ""])},
    ], rows: server.models, onRowClick: (model) => Panel.serving.showModel(model, state),
    emptyText: "The server serves no model: its repository is empty."}));
  };

  // Other containers card: every container of the Triton image, the deployed server and the temporary ones of an
  // export check or a benchmark
  const drawContainers = (status) => {
    const names = status.triton_containers.map((container) => container.name);
    const chosen = logContainerSelect.value || (names.includes(status.compose?.container_name)
      ? status.compose.container_name : names[0]);
    logContainerSelect.replaceChildren(...(names.length ? names.map((name) => Panel.element("option", {value: name,
      selected: name === chosen}, [name])) : [Panel.element("option", {value: ""}, ["No Triton container"])]));
    containersHolder.replaceChildren(Panel.table({columns: [
      {title: "Container", value: (container) => container.name},
      {title: "State", value: (container) => container.state, render: (container) => Panel.serving.stateBadge(
        container.state, container.state === "running" ? "running" : "stopped")},
      {title: "Status", value: (container) => container.status},
      {title: "Ports", value: (container) => container.ports, class: "wrap"},
      {title: "", render: (container) => Panel.element("button", {class: "small", onclick: () => {
        logContainerSelect.value = container.name; loadLog();
      }}, ["Log"])},
    ], rows: status.triton_containers, emptyText: "No container of the Triton image on the machine."}));
  };

  // Reading of the state, skipped while the tab is hidden or a reading is still running
  const refresh = async () => {
    if (refreshing || panel.hidden || !document.body.contains(panel)) return;
    refreshing = true;
    try {
      state.address = addressInput.value.trim() || state.defaults.address;
      lastStatus = await Panel.api("/api/serving/status", {query: {address: state.address}});
      drawStatus(lastStatus);
      drawModels(lastStatus.server);
      drawContainers(lastStatus);
      if (logAutomaticCheckbox.checked) await loadLog();
    } catch (error) {
      statusHolder.replaceChildren(Panel.errorBox(error));
    } finally {
      refreshing = false;
    }
  };
  addressInput.addEventListener("change", refresh);

  actionsHolder.append(addressLabel, addressInput, buttonsHolder);
  panel.append(
    Panel.card("Triton server", [statusHolder], [actionsHolder], {icon: "server"}),
    Panel.card("Served models", [Panel.element("p", {class: "muted"}, ["Click a model for its inputs, outputs, " +
      "configuration and statistics."]), modelsHolder], [Panel.actionButton("Refresh", refresh, {kind: "small ghost",
      icon: "refresh-cw"})], {icon: "boxes"}),
    Panel.card("Triton containers of the machine", [containersHolder], [], {icon: "box"}),
    Panel.card("Container log", [logText], [logContainerSelect, logLinesSelect,
      Panel.element("label", {}, [logAutomaticCheckbox, " follow"]),
      Panel.actionButton("Read", loadLog, {kind: "small", icon: "file-text"})], {icon: "terminal"}));
  Panel.every(5000, refresh, false);
  await refresh();
  await loadLog();
};

// Dialog of a served model: its inputs and outputs, the statistics of its versions and its configuration
Panel.serving.showModel = async function (model, state) {
  const content = Panel.element("div", {}, [Panel.loading()]);
  Panel.modal({title: model.name, content, wide: true});
  try {
    const answer = await Panel.api("/api/serving/model", {query: {model: model.name, address: state.address}});
    const tensorTable = (tensors) => Panel.table({columns: [
      {title: "Name", value: (tensor) => tensor.name},
      {title: "Type", value: (tensor) => tensor.datatype},
      {title: "Shape", value: (tensor) => Panel.serving.formatShape(tensor.shape)},
    ], rows: tensors || []});
    const parts = [
      Object.keys(answer.errors).length ? Panel.element("div", {class: "warning-box"}, Object.entries(answer.errors)
        .map(([part, error]) => Panel.element("div", {}, [`${part}: ${error}`]))) : null,
      Panel.keyValues([["Ready", answer.ready === null ? "–" : (answer.ready ? "yes" : "no")],
        ["Platform", answer.metadata?.platform || answer.configuration?.platform || answer.configuration?.backend],
        ["Versions", (answer.metadata?.versions || []).join(", ") || "–"],
        ["Largest batch", answer.configuration?.max_batch_size ?? "–"]]),
    ];
    if (answer.metadata) {
      parts.push(Panel.element("h3", {}, ["Inputs"]), tensorTable(answer.metadata.inputs),
        Panel.element("h3", {}, ["Outputs"]), tensorTable(answer.metadata.outputs),
        Panel.serving.codeSnippets(model.name, answer.metadata, state.address));
    }
    for (const statistics of answer.statistics || []) {
      parts.push(Panel.element("h3", {}, [`Statistics of version ${statistics.version}`]),
        Panel.keyValues([["Requests", Panel.format.integer(statistics.inference_count)],
          ["Batches run", Panel.format.integer(statistics.execution_count)],
          ["Last request", statistics.last_inference ? Panel.format.date(statistics.last_inference) : "–"]]),
        Panel.table({columns: [
          {title: "Step", value: (row) => row.step},
          {title: "Count", value: (row) => row.count, class: "numeric",
            render: (row) => Panel.format.integer(row.count)},
          {title: "Average", value: (row) => row.average_milliseconds, class: "numeric",
            render: (row) => Panel.serving.formatMilliseconds(row.average_milliseconds, 3)},
        ], rows: Object.entries(statistics.steps).map(([step, value]) => ({step: step.replace(/_/g, " "), ...value}))}),
        statistics.batches.length ? Panel.table({columns: [
          {title: "Batch size", value: (row) => row.batch_size, class: "numeric"},
          {title: "Batches", value: (row) => row.compute_infer.count, class: "numeric"},
          {title: "Average compute", value: (row) => row.compute_infer.average_milliseconds, class: "numeric",
            render: (row) => Panel.serving.formatMilliseconds(row.compute_infer.average_milliseconds, 3)},
        ], rows: statistics.batches}) : null);
    }
    if (answer.configuration) {
      parts.push(Panel.element("details", {}, [Panel.element("summary", {}, ["Configuration loaded by Triton"]),
        Panel.element("pre", {class: "console text-file"}, [JSON.stringify(answer.configuration, null, 2)])]));
    }
    parts.push(model.task ? Panel.element("p", {}, [Panel.element("button", {class: "primary", onclick: () => {
      content.closest(".modal")?.querySelector(".modal-header .icon-button")?.click();
      state.openTestRequest({model: model.name});
    }}, ["Send a test request"])]) : null);
    content.replaceChildren(...parts);
  } catch (error) {
    content.replaceChildren(Panel.errorBox(error));
  }
};

// Code calling a served model, filled with its tensors: the helpers of the repository (the requests preprocessed like
// the training loaders), tritonclient alone with an input of the right shape and type, and curl on the HTTP routes
Panel.serving.numpyTypes = {FP32: "np.float32", FP16: "np.float16", FP64: "np.float64", INT64: "np.int64",
  INT32: "np.int32", INT16: "np.int16", INT8: "np.int8", UINT8: "np.uint8", BOOL: "np.bool_", BYTES: "np.object_"};
Panel.serving.codeSnippets = function (modelName, metadata, address) {
  const host = (address || "localhost:8001").split(":")[0];
  const outputNames = (metadata.outputs || []).map((tensor) => `"${tensor.name}"`).join(", ");
  const inputLines = (metadata.inputs || []).flatMap((tensor) => {
    const shape = tensor.shape.map((dimension) => Number(dimension) < 0 ? 1 : Number(dimension));
    const variable = tensor.name.replace(/\W+/g, "_");
    const numpyType = Panel.serving.numpyTypes[tensor.datatype];
    return [`# ${tensor.name}: ${tensor.datatype} [${tensor.shape.join(", ")}], the -1 dimensions given 1 here`,
      numpyType ? `${variable} = np.zeros((${shape.join(", ")}${shape.length === 1 ? "," : ""}), dtype=${numpyType})`
        : `${variable} = ...  # ${tensor.datatype} has no NumPy type`,
      `inputs.append(triton_client.InferInput("${tensor.name}", list(${variable}.shape), "${tensor.datatype}"))`,
      `inputs[-1].set_data_from_numpy(${variable})`];
  });
  const snippets = {
    repository: ["from pathlib import Path", "", "import tritonclient.grpc as triton_client", "",
      "from vision_training.deployment.deployment_utilities import load_inference_inputs, run_triton_inference", "",
      `client = triton_client.InferenceServerClient(url="${address}")`,
      "# Requests preprocessed like the training loaders: resize, padding, the windows of the detectors",
      "requests = load_inference_inputs(image_folder=Path(\"<image folder>\"), experiment_folder=Path(\"<run folder>\"))",
      `outputs = run_triton_inference(inputs=requests[0], client=client, model_name="${modelName}",`,
      `                               output_names=[${outputNames}], shared_memory_handle=None, region_name=None)`].join("\n"),
    python: ["import numpy as np", "import tritonclient.grpc as triton_client", "",
      `client = triton_client.InferenceServerClient(url="${address}")`, "inputs = []", ...inputLines,
      `result = client.infer(model_name="${modelName}", inputs=inputs)`,
      ...(metadata.outputs || []).map((tensor) => `${tensor.name.replace(/\W+/g, "_")} = result.as_numpy("${tensor.name}")`)]
      .join("\n"),
    curl: ["# HTTP port of the server: 8000 for the compose server", `curl -s http://${host}:8000/v2/models/${modelName}/ready -o /dev/null -w "%{http_code}\\n"`,
      `curl -s http://${host}:8000/v2/models/${modelName}`, `curl -s http://${host}:8000/v2/models/${modelName}/stats`]
      .join("\n"),
  };
  const descriptions = {repository: "Inside this repository: the images of a folder preprocessed as the run was trained.",
    python: "Anywhere tritonclient is installed: an input of zeros of the right shape and type, to replace by yours.",
    curl: "Readiness, metadata and statistics of the model from a shell."};
  const code = Panel.element("pre", {class: "command-preview code-snippet"});
  const note = Panel.element("p", {class: "muted", style: {margin: "0 0 8px"}});
  const show = (language) => {
    code.replaceChildren(document.createTextNode(snippets[language]), Panel.element("span", {class: "copy-button"},
      [Panel.copyButton(() => snippets[language])]));
    note.textContent = descriptions[language];
  };
  const choice = Panel.segmented([{value: "repository", label: "Repository helpers"}, {value: "python",
    label: "tritonclient"}, {value: "curl", label: "curl"}], "repository", show);
  show("repository");
  return Panel.element("div", {}, [Panel.element("h3", {}, [Panel.icon("code-xml"), " Use from code"]),
    Panel.element("div", {style: {marginBottom: "8px"}}, [choice]), note, code]);
};

// Provenance of an exported model: the run, iteration and weights when an export recorded them
Panel.serving.renderProvenance = function (provenance) {
  if (!provenance) return Panel.element("span", {class: "muted"}, ["not recorded (exported without test split " +
    "parity)"]);
  if (!provenance.run) return Panel.element("span", {class: "muted"}, [`class thresholds from ` +
    `${provenance.class_thresholds_file}`]);
  return Panel.element("span", {}, [Panel.serving.runLink(provenance.run),
    ` · iteration ${Panel.format.integer(provenance.iteration)}, ${provenance.weights}`,
    provenance.date ? ` · ${Panel.format.date(provenance.date)}` : "",
    Panel.element("span", {class: "muted"}, [` (${provenance.source.split("/").pop()})`])]);
};

// Model repository tab: a repository (the compose one by default, or an export of a run) with its models, their
// versions, files, input contract and provenance
Panel.serving.renderRepository = async function (panel, state) {
  const repositorySelect = Panel.element("select", {style: {maxWidth: "520px"}});
  const pathField = Panel.pathInput({mode: "folder", placeholder: "Model repository folder"});
  pathField.style.flex = "1";
  const holder = Panel.element("div", {}, [Panel.loading()]);

  // One model: its configuration settings, then every version with its files, input contract and provenance
  const renderModel = (model, served) => {
    const describeInput = (contract) => contract ? `${contract.input_resize}, ${contract.input_size} pixels, ` +
      `${contract.input_color_order} ${contract.input_layout}, contract version ${contract.input_contract_version}`
      : "no preprocessing.json (exported before the input contract)";
    const versions = model.versions.map((version) => Panel.element("div", {style: {marginBottom: "12px"}}, [
      Panel.element("h3", {}, [`Version ${version.version} · ${Panel.format.bytes(version.size)}`,
        version.modified ? Panel.element("span", {class: "muted"},
          [` · written ${Panel.format.date(version.modified)}`]) : ""]),
      Panel.keyValues([["Exported from", Panel.serving.renderProvenance(version.provenance)],
        ["Input", describeInput(version.preprocessing)]]),
      Panel.table({columns: [
        {title: "File", value: (file) => file.name, render: (file) => Panel.serving.isTextFile(file.name)
          ? Panel.element("a", {href: "javascript:void(0)", onclick: () => Panel.showTextFile(file.path)}, [file.name])
          : file.name},
        {title: "Size", value: (file) => file.size, class: "numeric", render: (file) => Panel.format.bytes(file.size)},
        {title: "Written", value: (file) => file.modified, render: (file) => Panel.format.date(file.modified)},
      ], rows: version.files, emptyText: "Empty version folder."})]));
    return Panel.element("details", {class: "card"}, [
      Panel.element("summary", {class: "card-header"}, [Panel.element("h2", {}, [model.name]),
        Panel.element("div", {class: "card-actions muted"}, [
          [model.task, model.settings.platform || model.settings.backend,
            model.settings.max_batch_size ? `largest batch ${model.settings.max_batch_size}` : null,
            `${model.versions.length} version${model.versions.length === 1 ? "" : "s"}`, Panel.format.bytes(model.size)]
            .filter(Boolean).join(" · ")])]),
      Panel.element("div", {class: "card-body"}, [
        served && model.task ? Panel.element("p", {}, [Panel.element("button", {class: "small", onclick: () =>
          state.openTestRequest({model: model.name, run: model.versions.at(-1)?.provenance?.run})},
          ["Send a test request"])]) : null,
        ...versions,
        Panel.element("details", {}, [Panel.element("summary", {}, ["config.pbtxt"]),
          Panel.element("pre", {class: "console text-file"}, [model.configuration_text])])])]);
  };

  // Reading of a repository, the known repositories kept in the choice list
  const load = async (path) => {
    holder.replaceChildren(Panel.loading());
    try {
      const answer = await Panel.api("/api/serving/repository", {query: {path}});
      state.repositoryPath = answer.path;
      pathField.input.value = answer.path;
      repositorySelect.replaceChildren(...answer.known_repositories.map((repository) => Panel.element("option",
        {value: repository.path, selected: repository.path === answer.path}, [repository.title])),
      answer.known_repositories.some((repository) => repository.path === answer.path) ? null
        : Panel.element("option", {value: answer.path, selected: true}, [answer.path]));
      const record = answer.export_record;
      holder.replaceChildren(
        Panel.keyValues([["Folder", answer.path],
          ["Served", answer.served ? "yes, mounted by docker-compose.yml" : "no (a repository of its own)"],
          ["Models", answer.exists ? `${answer.models.length} · ${Panel.format.bytes(answer.size)}` : "–"],
          record ? ["Export", Panel.element("span", {}, [Panel.serving.runLink(record.run_folder),
            ` · iteration ${record.iteration}${record.use_averaged_weights ? " (EMA weights)" : ""}, temperature ` +
            `${record.logit_temperature}, TensorRT ${record.tensorrt_precision ?? "none"}, TorchScript ` +
            `${record.torchscript_precision} · ${Panel.format.date(record.exported_at)}`])] : null]),
        answer.staging_folders.length ? Panel.element("div", {class: "warning-box"}, [
          `Export staging folders next to the repository (an export running, or stopped halfway): ` +
          answer.staging_folders.join(", ")]) : "",
        !answer.exists ? Panel.element("div", {class: "warning-box"}, ["No model repository here yet: export a run " +
          "(the Exports tab) to create it."]) : "",
        ...answer.models.map((model) => renderModel(model, answer.served)),
        answer.exists && !answer.models.length ? Panel.element("p", {class: "muted"}, ["No model folder (with a " +
          "config.pbtxt) in this repository."]) : "");
    } catch (error) {
      holder.replaceChildren(Panel.errorBox(error));
    }
  };
  state.loadRepository = load;
  repositorySelect.addEventListener("change", () => load(repositorySelect.value));
  panel.append(Panel.card("Model repository", [
    Panel.element("div", {class: "row", style: {marginBottom: "10px"}}, [repositorySelect, pathField,
      Panel.actionButton("Show", () => load(pathField.input.value), {icon: "eye"})]),
    holder], [], {icon: "folder-open"}));
  await load(state.repositoryPath || state.defaults.repository);
};

// Report of a parity check: its Markdown summary rendered when opened, its other files listed
Panel.serving.renderReport = function (report) {
  const body = Panel.element("div", {class: "card-body"});
  let loaded = false;
  const details = Panel.element("details", {class: "card"}, [
    Panel.element("summary", {class: "card-header"}, [Panel.element("h2", {}, [`${report.kind} · ${report.name}`]),
      Panel.element("div", {class: "card-actions muted"}, [Panel.format.date(report.modified)])]), body]);
  details.addEventListener("toggle", async () => {
    if (!details.open || loaded) return;
    loaded = true;
    body.replaceChildren(Panel.loading());
    const parts = [];
    for (const markdownPath of report.markdown_files) {
      try {
        const answer = await Panel.api("/api/panel/text", {query: {path: markdownPath}});
        parts.push(Panel.renderMarkdown
          ? Panel.element("div", {class: "markdown-document", html: Panel.renderMarkdown(answer.text, "", report.path)})
          : Panel.element("pre", {class: "console text-file"}, [answer.text]));
      } catch (error) {
        parts.push(Panel.errorBox(error));
      }
    }
    parts.push(Panel.element("p", {class: "muted"}, ["Files: ", ...report.files.flatMap((file, index) => [
      index ? " · " : "", Panel.serving.isTextFile(file.name) ? Panel.element("a", {href: "javascript:void(0)",
        onclick: () => Panel.showTextFile(file.path)}, [file.name]) : file.name,
      ` (${Panel.format.bytes(file.size)})`]), " · ", Panel.element("code", {}, [report.path])]));
    body.replaceChildren(...parts);
  });
  return details;
};

// Exports of one run: the export forms (with the checkpoint chosen for a focused run), the repositories of Exports/
// and the parity reports
Panel.serving.renderRunExports = function (run, state, focused) {
  const checkpoints = run.checkpoints || [];
  const iterationSelect = Panel.element("select", {}, checkpoints.length
    ? [...checkpoints].reverse().map((checkpoint) => Panel.element("option", {value: checkpoint.iteration},
      [`iteration ${Panel.format.integer(checkpoint.iteration)}`]))
    : [Panel.element("option", {value: ""}, [run.last_checkpoint !== null && run.last_checkpoint !== undefined
      ? `last checkpoint (${Panel.format.integer(run.last_checkpoint)})` : "last checkpoint"])]);
  const averagedCheckbox = Panel.element("input", {type: "checkbox"});
  const formsHolder = Panel.element("div", {class: "row"});

  // Links to the forms of the scripts, prefilled with the run, the checkpoint and the weights chosen
  const drawForms = () => {
    const values = {experiment_folder: run.run_folder, iteration: iterationSelect.value || undefined,
      use_averaged_weights: averagedCheckbox.checked ? "true" : undefined};
    formsHolder.replaceChildren(
      Panel.serving.toolLink("Export", "vision_training.deployment.export_model", values, "primary"),
      Panel.serving.toolLink("Measure the throughput", "vision_training.deployment.run_inference",
        {experiment_folder: run.run_folder, iteration: values.iteration}),
      run.task === "classification" ? Panel.serving.toolLink("Half precision trial",
        "scripts.deployment.check_half_precision_parity", values) : null,
      Panel.element("button", {onclick: () => state.openTestRequest({run: run.run_folder})}, ["Test request"]));
  };
  iterationSelect.addEventListener("change", drawForms);
  averagedCheckbox.addEventListener("change", drawForms);
  drawForms();

  // Repositories of Exports/, each with its record and files
  const exportsTable = Panel.table({columns: [
    {title: "Export", value: (item) => item.name, render: (item) => Panel.element("span", {}, [item.name,
      item.partial ? Panel.element("span", {}, [" ", Panel.serving.stateBadge("unfinished", "failed")]) : ""])},
    {title: "Written", value: (item) => item.record?.exported_at || item.modified,
      render: (item) => Panel.format.date(item.record?.exported_at || item.modified)},
    {title: "Iteration", value: (item) => item.record?.iteration ?? null, class: "numeric",
      render: (item) => item.record ? `${Panel.format.integer(item.record.iteration)}` +
        `${item.record.use_averaged_weights ? " EMA" : ""}` : "–"},
    {title: "Temperature", value: (item) => item.record?.logit_temperature ?? null, class: "numeric"},
    {title: "Precisions", value: (item) => item.record ? `TensorRT ${item.record.tensorrt_precision ?? "none"}, ` +
      `TorchScript ${item.record.torchscript_precision}` : ""},
    {title: "Models", value: (item) => item.models.join(" "), class: "wrap"},
    {title: "Size", value: (item) => item.size, class: "numeric", render: (item) => Panel.format.bytes(item.size)},
    {title: "", render: (item) => Panel.element("div", {class: "row"}, [
      Panel.element("button", {class: "small", onclick: () => state.openRepository(item.path)}, ["Models"]),
      item.log_path ? Panel.element("button", {class: "small", onclick: () => Panel.showTextFile(item.log_path)},
        ["Log"]) : null,
      item.record ? Panel.element("button", {class: "small", onclick: () =>
        Panel.showTextFile(`${item.path}/export_record.json`)}, ["Record"]) : null])},
  ], rows: run.exports, emptyText: "No export in Exports/ (the exports of export_model.py go to the served " +
    "repository; the temperature explorer writes here)."});
  return Panel.card(null, [
    Panel.element("div", {class: "row", style: {marginBottom: "8px"}}, [
      Panel.element("span", {class: "task-badge", title: run.task}, [run.task_code || run.task]),
      Panel.element("strong", {}, [Panel.serving.runLink(run.run_folder)]),
      Panel.element("span", {class: "muted"}, [run.group || ""]),
      Panel.element("span", {class: "spacer"}),
      focused ? null : Panel.element("a", {class: "button small", href: Panel.href("serving",
        {run: run.run_folder, tab: "exports"})}, ["Focus"])]),
    Panel.element("div", {class: "row", style: {marginBottom: "10px"}}, [iterationSelect,
      Panel.element("label", {}, [averagedCheckbox, " EMA weights"]), formsHolder]),
    exportsTable,
    run.reports.length ? Panel.element("h3", {}, ["Parity reports"]) : null,
    ...run.reports.map((report) => Panel.serving.renderReport(report))]);
};

// Exports tab: the exports of the focused run, or of every run holding one, with the choice of a run to focus
Panel.serving.renderExports = async function (panel, state) {
  const runSelect = Panel.element("select", {style: {maxWidth: "640px"}});
  const holder = Panel.element("div", {}, [Panel.loading("Reading the exports of the runs…")]);
  const load = async () => {
    holder.replaceChildren(Panel.loading("Reading the exports of the runs…"));
    try {
      const [answer, runList] = await Promise.all([
        Panel.api("/api/serving/exports", {query: {run: state.focusRun || undefined}}),
        Panel.api("/api/runs/list")]);
      runSelect.replaceChildren(Panel.element("option", {value: ""}, ["Every run with an export or a report"]),
        ...runList.runs.map((run) => Panel.element("option", {value: run.run_folder,
          selected: run.run_folder === state.focusRun}, [`${run.task_code} · ${run.run_name}`])));
      if (state.focusRun && !runList.runs.some((run) => run.run_folder === state.focusRun)) {
        runSelect.append(Panel.element("option", {value: state.focusRun, selected: true}, [state.focusRun]));
      }
      holder.replaceChildren(...(answer.runs.length ? answer.runs.map((run) =>
        Panel.serving.renderRunExports(run, state, answer.focused)) : [Panel.element("p", {class: "muted"},
        ["No run of the experiments folders holds an export or a parity report. Focus a run to export it."])]));
    } catch (error) {
      holder.replaceChildren(Panel.errorBox(error));
    }
  };
  runSelect.addEventListener("change", () => {
    state.focusRun = runSelect.value;
    const route = Panel.readRoute();
    history.replaceState(null, "", Panel.href(route.pageId, {...route.parameters, run: state.focusRun || undefined}));
    load();
  });
  panel.append(
    Panel.element("div", {class: "row", style: {marginBottom: "10px"}}, [runSelect,
      Panel.actionButton("Read again", load, {kind: "ghost", icon: "refresh-cw"}),
      Panel.serving.toolLink("Export another run", "vision_training.deployment.export_model", {})]),
    holder);
  await load();
};

// Output tables of a test request: one card per request, with its inputs, its time and every output
Panel.serving.renderTestResult = function (answer) {
  if (!answer.model_ready) {
    return Panel.element("div", {class: "warning-box"}, [answer.message]);
  }
  const cards = answer.requests.map((request, index) => Panel.card(
    `Request ${index + 1} · ${Panel.serving.formatMilliseconds(request.milliseconds, 1)}` +
    `${index === 0 && answer.platform === "onnxruntime_onnx" ? " (with TensorRT, the first request builds the " +
      "engine)" : ""}`, [
      Panel.element("p", {class: "muted"}, ["Inputs: ", Object.entries(request.inputs).map(([name, shape]) =>
        `${name} ${Panel.serving.formatShape(shape)}`).join(", ")]),
      Panel.table({columns: [
        {title: "Output", value: (output) => output.name},
        {title: "Type", value: (output) => output.datatype},
        {title: "Shape", value: (output) => Panel.serving.formatShape(output.shape)},
        {title: "First values", class: "wrap",
          render: (output) => Panel.element("code", {}, [output.first_values.map((value) => typeof value === "number"
            ? Panel.format.number(value, 4) : String(value)).join(", ") + (output.size > output.first_values.length
            ? ", …" : "")])},
        {title: "Smallest", value: (output) => output.minimum, class: "numeric",
          render: (output) => typeof output.minimum === "number" ? Panel.format.number(output.minimum, 4)
            : String(output.minimum ?? "–")},
        {title: "Largest", value: (output) => output.maximum, class: "numeric",
          render: (output) => typeof output.maximum === "number" ? Panel.format.number(output.maximum, 4)
            : String(output.maximum ?? "–")},
        {title: "Mean", value: (output) => output.mean, class: "numeric",
          render: (output) => typeof output.mean === "number" ? Panel.format.number(output.mean, 4)
            : String(output.mean ?? "–")},
      ], rows: request.outputs})]));
  return Panel.element("div", {}, [
    Panel.keyValues([["Model", `${answer.model} (${answer.platform || "platform unknown"}) at ${answer.address}`],
      ["Run", Panel.serving.runLink(answer.run)],
      ["Requests", `${answer.requests.length} sent of ${answer.request_count}`],
      ["Preprocessing", Panel.serving.formatMilliseconds(answer.preprocessing_milliseconds, 1)]]),
    ...cards]);
};

// Test request tab: a served model, the run it was exported from (its preprocessing settings) and images, sent to
// Triton over gRPC, the outputs shown with their shapes and first values
Panel.serving.renderTestRequest = async function (panel, state) {
  const modelInput = Panel.element("input", {type: "text", list: "serving-model-names", placeholder: "Served model",
    style: {width: "320px"}});
  const modelList = Panel.element("datalist", {id: "serving-model-names"});
  const serverNote = Panel.element("div", {});
  const runField = Panel.pathInput({mode: "folder", placeholder: "Run folder the model was exported from"});
  runField.style.flex = "1";
  const runSelect = Panel.element("select", {style: {maxWidth: "420px"}}, [Panel.element("option", {value: ""},
    ["Runs of the task…"])]);
  const sourceSelect = Panel.element("select", {}, [
    Panel.element("option", {value: "path"}, ["An image or a folder of the machine"]),
    Panel.element("option", {value: "upload"}, ["An image of this computer"])]);
  const imagePathField = Panel.pathInput({mode: "file", value: state.defaults.image_folder,
    placeholder: "Image file, or a folder (one request per image, one sequence for the sequence tasks)"});
  const uploadInput = Panel.element("input", {type: "file", accept: "image/*"});
  const preview = Panel.element("div", {});
  const resultHolder = Panel.element("div", {});
  let runs = [], models = [];

  // Runs proposed for the model: those of its task, the run recorded for it first
  const drawRunChoices = () => {
    const task = models.find((model) => model.name === modelInput.value)?.task;
    const shownRuns = task ? runs.filter((run) => run.task === task) : runs;
    runSelect.replaceChildren(Panel.element("option", {value: ""}, [task ? `Runs of the ${task} task ` +
      `(${shownRuns.length})` : `Every run (${shownRuns.length})`]),
    ...shownRuns.map((run) => Panel.element("option", {value: run.run_folder},
      [`${run.task_code} · ${run.run_name}`])));
  };
  runSelect.addEventListener("change", () => { if (runSelect.value) runField.input.value = runSelect.value; });
  modelInput.addEventListener("change", drawRunChoices);

  // Image source: a path of the machine, or a file uploaded from the browser with its preview
  const drawSource = () => {
    imagePathField.style.display = sourceSelect.value === "path" ? "" : "none";
    uploadInput.style.display = sourceSelect.value === "upload" ? "" : "none";
    preview.replaceChildren();
  };
  sourceSelect.addEventListener("change", drawSource);
  uploadInput.addEventListener("change", () => {
    const file = uploadInput.files[0];
    preview.replaceChildren(file ? Panel.element("img", {src: URL.createObjectURL(file), style: {maxHeight: "160px",
      marginTop: "8px", borderRadius: "6px"}}) : "");
  });

  // The served models of the server, those ready proposed
  const loadServer = async () => {
    try {
      const status = await Panel.api("/api/serving/status", {query: {address: state.address}});
      models = status.server.reachable ? status.server.models : [];
      modelList.replaceChildren(...models.map((model) => Panel.element("option", {value: model.name},
        [`${model.state}${model.task ? " · " + model.task : ""}`])));
      serverNote.replaceChildren(status.server.reachable
        ? Panel.element("p", {class: "muted"}, [`Triton ${status.server.version} at ${state.address}: ` +
          `${models.filter((model) => model.state === "READY").length} of ${models.length} models ready.`])
        : Panel.element("div", {class: "warning-box"}, [`Triton does not answer at ${state.address}: start it on the ` +
          "Server tab before sending a request."]));
      if (!modelInput.value) {
        modelInput.value = models.find((model) => model.state === "READY" && model.task)?.name || "";
      }
      drawRunChoices();
    } catch (error) {
      serverNote.replaceChildren(Panel.errorBox(error));
    }
  };

  // Reading of an uploaded file as base64, the form of the JSON body
  const readUpload = (file) => new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });

  // Sending of the request, the images read on the machine of the panel
  const send = async () => {
    const body = {model: modelInput.value.trim(), run: runField.input.value.trim(), address: state.address};
    if (!body.model || !body.run) {
      Panel.toast("Choose a served model and the run it was exported from.", "warning");
      return;
    }
    if (sourceSelect.value === "upload") {
      const file = uploadInput.files[0];
      if (!file) { Panel.toast("Choose an image to upload.", "warning"); return; }
      body.image_base64 = await readUpload(file);
      body.image_name = file.name;
    } else {
      body.image_path = imagePathField.input.value.trim();
      if (/\.(png|jpe?g|bmp|tiff?)$/i.test(body.image_path)) {
        preview.replaceChildren(Panel.element("img", {src: Panel.fileUrl(body.image_path), style: {maxHeight: "160px",
          marginTop: "8px", borderRadius: "6px"}}));
      }
    }
    resultHolder.replaceChildren(Panel.loading("Preprocessing the images and sending the requests (the first " +
      "request of a TensorRT model builds its engine, up to a minute)…"));
    try {
      resultHolder.replaceChildren(Panel.serving.renderTestResult(await Panel.api("/api/serving/test_request",
        {body})));
    } catch (error) {
      resultHolder.replaceChildren(Panel.errorBox(error));
    }
  };

  // Prefill from another tab (a model of the server or of the repository, a run of the exports)
  state.applyTestPrefill = (prefill) => {
    if (prefill.model) { modelInput.value = prefill.model; drawRunChoices(); }
    if (prefill.run) runField.input.value = prefill.run;
  };

  panel.append(Panel.card("Test request", [
    serverNote,
    Panel.element("div", {class: "argument-form"}, [
      Panel.element("div", {class: "form-row required"}, [Panel.element("label", {}, ["Served model"]),
        Panel.element("div", {class: "row"}, [modelInput, modelList,
          Panel.actionButton("Read the models", loadServer, {kind: "small ghost", icon: "refresh-cw"})]),
        Panel.element("div", {class: "form-help"}, ["A model of the server, e.g. image_classifier_onnx; a frame " +
          "selector is queried through its ensemble."])]),
      Panel.element("div", {class: "form-row required"}, [Panel.element("label", {}, ["Run"]),
        Panel.element("div", {class: "row"}, [runSelect, runField]),
        Panel.element("div", {class: "form-help"}, ["The run the model was exported from: its configuration gives " +
          "the input size, the resize and the window of the detectors (load_inference_inputs)."])]),
      Panel.element("div", {class: "form-row required"}, [Panel.element("label", {}, ["Images"]),
        Panel.element("div", {}, [sourceSelect, imagePathField, uploadInput, preview]),
        Panel.element("div", {class: "form-help"}, [`One request per image, at most ` +
          `${state.defaults.maximum_test_requests}; a folder is one sequence for the sequence tasks.`])])]),
    Panel.element("div", {class: "launch-bar"}, [Panel.element("span", {class: "spacer"}),
      Panel.actionButton("Send", send, {kind: "primary", icon: "send"})])], [], {icon: "send"}),
  resultHolder);
  drawSource();
  await Promise.all([loadServer(), Panel.api("/api/runs/list")
    .then((answer) => { runs = answer.runs; drawRunChoices(); })
    .catch((error) => resultHolder.replaceChildren(Panel.errorBox(error)))]);
  state.applyTestPrefill({run: state.focusRun, ...state.testPrefill});
};

// Rows of a CSV table of the server as objects keyed by column
Panel.serving.tableObjects = function (table) {
  return table.rows.map((row) => Object.fromEntries(table.columns.map((column, index) => [column, row[index]])));
};

// Number of a cell of a CSV table, null when empty
Panel.serving.cellNumber = function (text) {
  return text === "" || text === undefined || text === null ? null : Number(text);
};

// Change of a rate in points, signed, a change below the shown decimals written as +0.00
Panel.serving.formatPoints = function (points) {
  const shown = Math.abs(points) < 0.005 ? 0 : points;
  return `${shown >= 0 ? "+" : ""}${shown.toFixed(2)} points`;
};

// Headline test metric of every served path of the benchmark, with its change from the eager model in points
Panel.serving.renderBenchmarkMetrics = function (table) {
  const rows = Panel.serving.tableObjects(table).filter((row) => row.headline === "True");
  const eagerValues = Object.fromEntries(rows.filter((row) => row.row === "in_process_eager")
    .map((row) => [row.model, Number(row.value)]));
  return Panel.table({columns: [
    {title: "Model", value: (row) => row.model},
    {title: "Path", value: (row) => row.row},
    {title: "Metric", value: (row) => row.metric},
    {title: "Value", value: (row) => Number(row.value), class: "numeric",
      render: (row) => Panel.formatHeadline(row.metric, Number(row.value))},
    {title: "Change from eager", value: (row) => eagerValues[row.model] === undefined ? null
      : Number(row.value) - eagerValues[row.model], class: "numeric",
      render: (row) => row.row === "in_process_eager" || eagerValues[row.model] === undefined ? "–"
        : Panel.serving.formatPoints((Number(row.value) - eagerValues[row.model]) * 100)},
    {title: "Samples", value: (row) => row.evaluated_samples},
    {title: "Written", value: (row) => row.timestamp},
  ], rows, emptyText: "No headline metric in test_metrics.csv."});
};

// Charts of the benchmark loads: images per second and median time by batch size, one line per serving path, for
// the model, transport, number of clients and server setting chosen
Panel.serving.renderBenchmarkCharts = function (table) {
  const loads = Panel.serving.tableObjects(table).filter((row) => row.kind === "load" && row.status === "ok");
  const holder = Panel.element("div", {class: "charts"});
  const choice = (values, label, describe = (value) => value) => Panel.element("select", {title: label},
    [...new Set(values)].sort((first, second) => first.localeCompare(second, undefined, {numeric: true}))
      .map((value) => Panel.element("option", {value}, [value === "" ? "–" : describe(value)])));
  const modelSelect = choice(loads.map((row) => row.model), "Model");

  // Transports of the Triton requests, each named with the client that loaded the server
  const servedLoads = loads.filter((row) => row.transport !== "in_process");
  const transportClients = Object.fromEntries(servedLoads.map((row) => [row.transport, row.load_client]));
  const transportSelect = choice(servedLoads.map((row) => row.transport), "Transport of the Triton requests",
    (transport) => transportClients[transport] ? `${transport} (${transportClients[transport]})` : transport);
  const concurrencySelect = choice(loads.map((row) => row.concurrency), "Clients sending at once");
  const settingSelect = choice(loads.filter((row) => row.transport !== "in_process").map((row) =>
    `batching ${row.dynamic_batching}, ${row.instance_count} instance${row.instance_count === "1" ? "" : "s"}`),
  "Server setting");
  const draw = () => {
    const shown = loads.filter((row) => row.model === modelSelect.value && row.concurrency === concurrencySelect.value
      && (row.transport === "in_process" || (row.transport === transportSelect.value && `batching ` +
        `${row.dynamic_batching}, ${row.instance_count} instance${row.instance_count === "1" ? "" : "s"}` ===
        settingSelect.value)));
    const series = (column) => [...new Set(shown.map((row) => row.row))].map((path) => {
      const points = shown.filter((row) => row.row === path && Panel.serving.cellNumber(row[column]) !== null)
        .sort((first, second) => Number(first.batch_size) - Number(second.batch_size));
      return {name: path, steps: points.map((row) => Number(row.batch_size)),
        values: points.map((row) => Number(row[column]))};
    });
    holder.replaceChildren(
      Panel.lineChart({title: "Images Per Second by batch size", series: series("images_per_second"),
        xLabel: "batch size"}),
      Panel.lineChart({title: "Median request time (milliseconds) by batch size", series: series("p50_milliseconds"),
        xLabel: "batch size"}));
  };
  for (const select of [modelSelect, transportSelect, concurrencySelect, settingSelect]) {
    select.addEventListener("change", draw);
  }
  // The exported configuration over shared memory first, as the results of the tools reference
  if ([...settingSelect.options].some((option) => option.value === "batching True, 1 instance")) {
    settingSelect.value = "batching True, 1 instance";
  }
  if ([...transportSelect.options].some((option) => option.value === "system_shared_memory")) {
    transportSelect.value = "system_shared_memory";
  }
  draw();
  return Panel.element("div", {}, [
    Panel.element("div", {class: "row chart-controls"}, [modelSelect, transportSelect,
      Panel.element("label", {}, ["clients ", concurrencySelect]), settingSelect]),
    Panel.element("p", {class: "muted"}, ["The paths in the process are drawn with every Triton setting, one " +
      "client at a time."]),
    holder]);
};

// Every measurement of results.csv, filterable
Panel.serving.renderBenchmarkResults = function (table) {
  const numberColumn = (title, column, decimals = 2) => ({title, value: (row) => Panel.serving.cellNumber(row[column]),
    class: "numeric", render: (row) => Panel.serving.cellNumber(row[column]) === null ? "–"
      : Panel.format.number(Number(row[column]), decimals)});
  return Panel.table({columns: [
    {title: "Model", value: (row) => row.model}, {title: "Path", value: (row) => row.row},
    {title: "Kind", value: (row) => row.kind}, {title: "Batching", value: (row) => row.dynamic_batching},
    {title: "Instances", value: (row) => row.instance_count}, {title: "Transport", value: (row) => row.transport},
    {title: "Client", value: (row) => row.load_client},
    numberColumn("Batch", "batch_size", 0), numberColumn("Clients", "concurrency", 0),
    numberColumn("Median (milliseconds)", "p50_milliseconds"), numberColumn("p99 (milliseconds)", "p99_milliseconds"),
    numberColumn("Images Per Second", "images_per_second", 1),
    numberColumn("Queue (microseconds)", "server_queue_microseconds", 0),
    numberColumn("Compute (microseconds)", "server_compute_microseconds", 0),
    numberColumn("GPU use (%)", "gpu_utilization_percent", 1), numberColumn("Memory (GB)", "memory_gigabytes"),
    numberColumn("First request (seconds)", "first_request_seconds"),
    {title: "Status", value: (row) => row.status, render: (row) => row.error ? Panel.element("span",
      {title: row.error}, [Panel.serving.stateBadge(row.status, "failed")]) : row.status},
  ], rows: Panel.serving.tableObjects(table), filterPlaceholder: "Filter the measurements (model, path, transport)"});
};

// Benchmark tab: the results of a serving benchmark (the committed copy, a benchmark folder of a job, or any folder),
// its test metrics, charts and measurements, and the forms of its two drivers
Panel.serving.renderBenchmark = async function (panel, state) {
  const sourceSelect = Panel.element("select", {style: {maxWidth: "520px"}});
  const folderField = Panel.pathInput({mode: "folder", placeholder: "Benchmark folder holding results.csv and " +
    "test_metrics.csv"});
  folderField.style.flex = "1";
  const formsHolder = Panel.element("div", {class: "row"});
  const holder = Panel.element("div", {});
  let sources = [];

  // Links to the forms of the two drivers, with the benchmark folder chosen
  const drawForms = () => {
    const values = folderField.input.value ? {benchmark_folder: folderField.input.value} : {};
    formsHolder.replaceChildren(
      Panel.serving.toolLink("Run the benchmark", "scripts.deployment.benchmark_serving_formats", values),
      Panel.serving.toolLink("Score the served formats", "scripts.deployment.evaluate_served_formats", values));
  };
  folderField.input.addEventListener("change", drawForms);

  // Reading of the tables of a source, drawn as the test metrics, the charts and the measurements
  const load = async (query) => {
    holder.replaceChildren(Panel.loading());
    try {
      const answer = await Panel.api("/api/serving/benchmark", {query});
      holder.replaceChildren(
        answer.test_metrics ? Panel.card("Test metrics of every served path", [
          Panel.element("p", {class: "muted"}, [answer.test_metrics.path]),
          Panel.serving.renderBenchmarkMetrics(answer.test_metrics)]) : Panel.element("p", {class: "muted"},
          ["No test_metrics.csv (evaluate_served_formats.py not run)."]),
        answer.results ? Panel.card("Throughput and request time", [
          Panel.serving.renderBenchmarkCharts(answer.results)]) : Panel.element("p", {class: "muted"},
          ["No results.csv (benchmark_serving_formats.py not run)."]),
        answer.results ? Panel.card(`Measurements (${answer.results.row_count})`, [
          Panel.element("p", {class: "muted"}, [answer.results.path]),
          Panel.serving.renderBenchmarkResults(answer.results)]) : null);
    } catch (error) {
      holder.replaceChildren(Panel.errorBox(error));
    }
  };
  sourceSelect.addEventListener("change", () => {
    const source = sources[Number(sourceSelect.value)];
    if (source.folder) folderField.input.value = source.folder;
    drawForms();
    load(source.folder ? {folder: source.folder} : {results_file: source.results_file,
      metrics_file: source.metrics_file});
  });
  panel.append(Panel.card("Serving benchmark", [
    Panel.element("p", {class: "muted"}, ["Results of scripts/deployment/benchmark_serving_formats.py (results.csv) " +
      "and evaluate_served_formats.py (test_metrics.csv). Run them on an idle GPU."]),
    Panel.element("div", {class: "row", style: {marginBottom: "8px"}}, [sourceSelect, folderField,
      Panel.actionButton("Read the folder", async () => {
        drawForms();
        await load({folder: folderField.input.value});
      }, {icon: "folder-open"}),
      formsHolder])], [], {icon: "gauge"}), holder);
  drawForms();
  try {
    sources = (await Panel.api("/api/serving/benchmark_sources")).sources;
    sourceSelect.replaceChildren(...sources.map((source, index) => Panel.element("option", {value: index},
      [source.title])));
    sourceSelect.dispatchEvent(new Event("change"));
  } catch (error) {
    holder.replaceChildren(Panel.errorBox(error));
  }
};

// The page: its tabs, sharing the gRPC address, the focused run and the moves between tabs
Panel.serving.renderPage = async function (container, parameters) {
  const defaults = await Panel.api("/api/serving/defaults");
  const state = {defaults, address: defaults.address, focusRun: parameters.run || "", repositoryPath: "",
    testPrefill: {}};
  const tabs = [
    {id: "server", title: "Server", render: (panel) => Panel.serving.renderServer(panel, state)},
    {id: "repository", title: "Model Repository", render: (panel) => Panel.serving.renderRepository(panel, state)},
    {id: "exports", title: "Exports", render: (panel) => Panel.serving.renderExports(panel, state)},
    {id: "request", title: "Test Request", render: (panel) => Panel.serving.renderTestRequest(panel, state)},
    {id: "benchmark", title: "Serving Benchmark", render: (panel) => Panel.serving.renderBenchmark(panel, state)},
  ];
  const tabsElement = Panel.tabs(tabs, {tab: parameters.tab || (parameters.run ? "exports" : "server")});
  const openTab = (tabId) => tabsElement.querySelector(`.tab-button[data-tab="${tabId}"]`).click();

  // Moves between tabs: a repository to show, a model and run to send a test request to
  state.openRepository = (path) => {
    state.repositoryPath = path;
    openTab("repository");
    if (state.loadRepository) state.loadRepository(path);
  };
  state.openTestRequest = (prefill) => {
    state.testPrefill = prefill;
    openTab("request");
    if (state.applyTestPrefill) state.applyTestPrefill(prefill);
  };
  container.append(tabsElement);
};

Panel.registerPage({id: "serving", section: "deploy", title: "Serving", order: 4, icon: "server",
  description: "The Triton server: start it, see its models, send a test request, benchmark it.",
  render: Panel.serving.renderPage});
Panel.registerPage({id: "serving-exports", section: "deploy", title: "Exports", order: 3, icon: "package",
  description: "The exported models of the runs, and their copy into the model repository of Triton.",
  href: Panel.href("serving", {tab: "exports"}),
  render: (container, parameters) => Panel.serving.renderPage(container, {...parameters, tab: "exports"})});
