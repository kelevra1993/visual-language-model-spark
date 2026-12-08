/*
Services page of the control panel: TensorBoard (on runs, compared runs or a whole experiments folder), the MLflow
interface (on the tracking store of the runs) and the temperature explorer started next to the panel, the viewers
running (from the panel or a terminal) with their address and stop button, and the SSH tunnel command forwarding the
panel and every viewer from another computer.
*/
"use strict";

Panel.registerPage({
  id: "services", section: "explore", title: "TensorBoard And MLflow", order: 4, icon: "chart-line",
  description: "TensorBoard and MLflow on any run or experiments folder.",
  async render(container) {
    const token = Panel.renderToken;
    const runningHolder = Panel.element("div", {}, [Panel.loading()]);
    const tunnelHolder = Panel.element("div");
    const storeSelect = Panel.element("select");
    const tensorboardFolders = Panel.element("div");
    const folderFields = [Panel.pathInput({mode: "folder", placeholder: "A run folder or an experiments folder"})];
    const drawFolderFields = () => tensorboardFolders.replaceChildren(...folderFields.map((field) =>
      Panel.element("div", {style: {marginBottom: "6px"}}, [field])));
    drawFolderFields();
    const compared = Panel.readComparedRuns();
    container.append(
      Panel.card("Running viewers", [runningHolder, tunnelHolder]),
      Panel.element("div", {class: "grid"}, [
        Panel.card("TensorBoard", [
          Panel.element("p", {class: "muted"}, ["One folder (a run, or a folder of runs), or several compared side " +
            "by side."]), tensorboardFolders,
          Panel.element("div", {class: "row"}, [
            Panel.element("button", {class: "small", onclick: () => {
              folderFields.push(Panel.pathInput({mode: "folder"})); drawFolderFields(); }}, ["Add a folder"]),
            compared.length ? Panel.actionButton(`The ${compared.length} compared runs`, () => Panel.openService(
              "/api/services/start", {service: "tensorboard", options: {runs: compared}}), {kind: "small"}) : null,
            Panel.actionButton("Start", () => Panel.openService("/api/services/start", {service: "tensorboard",
              options: {folders: folderFields.map((field) => field.input.value).filter(Boolean)}}), {kind: "primary"})])]),
        Panel.card("MLflow", [
          Panel.element("p", {class: "muted"}, ["The interface reads the store the trainings write to: a store error " +
            "can stop the tracking of a running training, TensorBoard only reads files."]),
          storeSelect, Panel.element("div", {class: "row", style: {marginTop: "8px"}}, [
            Panel.actionButton("Start", () => Panel.openService("/api/services/start", {service: "mlflow",
              options: {tracking_uri: storeSelect.value}}), {kind: "primary"})])]),
        Panel.card("Temperature explorer", [
          Panel.element("p", {class: "muted"}, ["Logit temperature and class thresholds of the evaluated classifiers, " +
            "and their export at the saved temperature."]),
          Panel.actionButton("Start", () => Panel.openService("/api/services/start", {service: "temperature_explorer",
            options: {}}), {kind: "primary"})]),
      ]));
    Panel.every(5000, async () => {
      try {
        const answer = await Panel.api("/api/services/list");
        if (!Panel.isCurrentRender(token)) return;
        if (!storeSelect.options.length) {
          storeSelect.replaceChildren(...answer.tracking_stores.map((store) => Panel.element("option",
            {value: store.tracking_uri}, [`${store.tracking_uri} (${store.run_count} runs)`])));
        }
        const rows = [...answer.panel_services.map((service) => ({...service, origin: "panel"})),
          ...answer.external_services.map((service) => ({...service, origin: "terminal", status: "running",
            title: answer.titles[service.service], description: service.commands.join(" | ")}))];
        runningHolder.replaceChildren(Panel.table({columns: [
          {title: "Viewer", value: (row) => row.title},
          {title: "Address", render: (row) => Panel.element("a", {href: `http://${location.hostname}:${row.port}/`,
            target: "_blank"}, [`${location.hostname}:${row.port}`])},
          {title: "Shows", value: (row) => row.description, class: "wrap"},
          {title: "Started", value: (row) => row.origin, render: (row) => row.origin === "panel"
            ? `from the panel ${Panel.format.ago(row.started)}` : "outside the panel"},
          {title: "", render: (row) => row.origin === "panel" ? Panel.element("button", {class: "small", onclick: async () => {
            await Panel.api("/api/jobs/stop", {body: {job: row.job_identifier, force: false}});
            Panel.toast(`${row.title} stopped.`);
          }}, ["Stop"]) : ""}],
        rows, emptyText: "No viewer running."}));
        const ports = answer.tunnel_ports.map((port) => `-L ${port}:localhost:${port}`).join(" ");
        const user = Panel.information.tunnel_command.split(" ").pop();
        tunnelHolder.replaceChildren(Panel.element("p", {class: "muted", style: {marginTop: "10px"}},
          ["From another computer, forward the panel and these viewers:"]),
          Panel.element("pre", {class: "command-preview"}, [`ssh -N ${ports} ${user}`]));
      } catch (error) {
        runningHolder.replaceChildren(Panel.errorBox(error));
      }
    });
  },
});
