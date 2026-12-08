/*
Scripts page of the control panel: every script of the repository taking arguments, grouped by category, its form
built from its own parser (help, defaults, choices, path pickers), the command it would run shown live so that it can
be copied to a terminal, and its launch as a job. The address '#/tools?module=<module>&<argument>=<value>' opens the
form of a script prefilled (the run pages open the evaluation and export forms this way), and
'#/tools?category=<category>' lists the scripts of one category (the Evaluate, Deploy and Data entries of the sidebar).
*/
"use strict";

// Form of one script with its live command and launch button
Panel.renderToolForm = function (holder, tool, initialValues) {
  if (tool.parser.error) {
    holder.replaceChildren(Panel.errorBox(new Error(`The arguments of ${tool.module} could not be read:\n` +
      tool.parser.error)));
    return;
  }
  const commandPreview = Panel.element("pre", {class: "command-preview"}, ["…"]);
  let previewTimer = null;
  const refreshCommand = () => {
    clearTimeout(previewTimer);
    previewTimer = setTimeout(async () => {
      try {
        const answer = await Panel.api("/api/tools/command", {body: {module: tool.module, values: form.getValues()}});
        commandPreview.textContent = answer.command;
      } catch (error) {
        commandPreview.textContent = `(${error.message})`;
      }
    }, 300);
  };
  const form = Panel.argumentForm(tool.parser, initialValues, refreshCommand);
  const launch = Panel.actionButton("Launch", async () => {
    let confirmed = false;
    if (tool.outward) {
      confirmed = await Panel.confirm("Publish outside this machine", `${tool.module} uploads outside this machine. ` +
        "Launch it?", "Launch");
      if (!confirmed) return;
    }
    await Panel.launchTool(tool.module, form.getValues(), {confirmed,
      related: initialValues.experiment_folder ? {run_folder: initialValues.experiment_folder} : {}});
  }, {kind: "primary"});
  holder.replaceChildren(
    Panel.element("div", {class: "row", style: {marginBottom: "6px"}}, [Panel.element("h2", {}, [tool.module]),
      Panel.element("span", {class: "task-badge"}, [tool.category])]),
    Panel.element("p", {style: {whiteSpace: "pre-wrap"}}, [tool.parser.description]),
    tool.parser.epilog ? Panel.element("details", {}, [Panel.element("summary", {}, ["Example"]),
      Panel.element("pre", {class: "command-preview"}, [tool.parser.epilog])]) : null,
    Panel.element("div", {style: {margin: "12px 0"}}, [form]),
    Panel.element("p", {class: "muted"}, ["Command (run from the repository root):"]), commandPreview,
    Panel.element("div", {class: "row", style: {marginTop: "10px"}}, [launch]));
  refreshCommand();
};

Panel.registerPage({
  id: "tools", section: "tools", title: "All Scripts", order: 1,
  async render(container, parameters) {
    const listHolder = Panel.element("div", {class: "file-list"}, [Panel.loading("Reading the arguments of every " +
      "script (the first time takes a while)…")]);
    const formHolder = Panel.element("div", {}, [Panel.element("p", {class: "muted"}, ["Choose a script."])]);
    container.append(Panel.element("div", {class: "columns"}, [
      Panel.element("div", {class: "column-side"}, [Panel.card("Scripts", [listHolder])]),
      Panel.element("div", {class: "column-main"}, [Panel.card(null, [formHolder])])]));
    const tools = (await Panel.api("/api/tools/list")).tools;
    const shown = tools.filter((tool) => !parameters.category || tool.category.toLowerCase() ===
      parameters.category.toLowerCase());
    const categories = [...new Set(shown.map((tool) => tool.category))];
    listHolder.replaceChildren(...categories.flatMap((category) => [
      Panel.element("div", {class: "file-group-title"}, [category]),
      ...shown.filter((tool) => tool.category === category).map((tool) => Panel.element("div", {
        class: "file-entry" + (tool.module === parameters.module ? " active" : ""),
        onclick: () => Panel.navigate("tools", {category: parameters.category, module: tool.module}),
        title: tool.parser.description || ""}, [tool.module.split(".").pop(),
        Panel.element("div", {class: "muted"}, [tool.module.split(".").slice(0, -1).join(".")])]))]));
    const tool = tools.find((item) => item.module === parameters.module);
    if (tool) {
      const initialValues = Object.fromEntries(Object.entries(parameters).filter(([name]) =>
        !["module", "category", "tab"].includes(name)));
      Panel.renderToolForm(formHolder, tool, initialValues);
    }
  },
});

// Entries of the other sections opening the scripts of their category
Panel.registerPage({id: "evaluation-scripts", section: "evaluate", title: "Evaluation Scripts", order: 1,
  href: Panel.href("tools", {category: "evaluation"}), render: (container) => Panel.pages.tools.render(container,
    {category: "evaluation"})});
Panel.registerPage({id: "deployment-scripts", section: "deploy", title: "Export And Deployment Scripts", order: 3,
  href: Panel.href("tools", {category: "deployment"}), render: (container) => Panel.pages.tools.render(container,
    {category: "deployment"})});
Panel.registerPage({id: "data-scripts", section: "data", title: "Data Scripts", order: 2,
  href: Panel.href("tools", {category: "data"}), render: (container) => Panel.pages.tools.render(container,
    {category: "data"})});
Panel.registerPage({id: "model-scripts", section: "tools", title: "Pretrained Models", order: 2,
  href: Panel.href("tools", {category: "models"}), render: (container) => Panel.pages.tools.render(container,
    {category: "models"})});
