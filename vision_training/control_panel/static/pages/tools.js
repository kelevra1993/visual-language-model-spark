/*
Scripts page of the control panel: every script of the repository taking arguments, searchable and grouped by category,
its form built from its own parser (help, defaults, choices, dropdowns of the runs, launch files and checkpoints, path
pickers, the optional arguments folded), the command it would run shown live with a copy button so that it can be run
in a terminal, and its launch as a job. The address '#/tools?module=<module>&<argument>=<value>' opens the form of a
script prefilled (the run pages open the evaluation and export forms this way), and '#/tools?category=<category>'
lists the scripts of one category (the Evaluate, Deploy, Data and Pretrained Models entries of the sidebar).
*/
"use strict";

// Icons of the script categories
Panel.toolCategoryIcons = {evaluation: "clipboard-check", deployment: "rocket", data: "wrench", models: "brain",
  training: "play", configurations: "file-cog"};

// First sentence of the description of a script, shown in the list
Panel.firstSentence = function (text) {
  return (text || "").replace(/\s+/g, " ").split(/(?<=\.)\s/)[0];
};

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
        commandPreview.firstChild.textContent = answer.command;
      } catch (error) {
        commandPreview.firstChild.textContent = `(${error.message})`;
      }
    }, 300);
  };
  commandPreview.replaceChildren(document.createTextNode("…"), Panel.element("span", {class: "copy-button"},
    [Panel.copyButton(() => commandPreview.firstChild.textContent)]));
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
  }, {kind: "primary", icon: "play"});
  const name = tool.module.split(".").pop();
  holder.replaceChildren(
    Panel.element("div", {class: "tool-header"}, [
      Panel.element("span", {class: "quick-action-icon"}, [Panel.icon(Panel.toolCategoryIcons[
        tool.category.toLowerCase()] || "terminal", "large")]),
      Panel.element("div", {style: {flex: 1, minWidth: 0}}, [Panel.element("h2", {}, [Panel.humanizeName(name)]),
        Panel.element("div", {class: "tool-module"}, [`python -m ${tool.module}`])]),
      Panel.element("span", {class: "badge plain"}, [tool.category]),
      tool.outward ? Panel.element("span", {class: "badge status-stopped", title: "Uploads outside this machine"},
        ["uploads"]) : null]),
    Panel.element("p", {class: "tool-description"}, [tool.parser.description]),
    tool.parser.epilog ? Panel.element("details", {style: {margin: "0 0 12px"}}, [Panel.element("summary",
      {class: "muted"}, ["Examples"]), Panel.element("pre", {class: "command-preview", style: {marginTop: "8px"}},
      [tool.parser.epilog])]) : null,
    Panel.element("div", {style: {margin: "14px 0"}}, [form]),
    Panel.element("div", {class: "muted", style: {margin: "0 0 6px"}}, ["Command, run from the repository root:"]),
    commandPreview,
    Panel.element("div", {class: "launch-bar"}, [launch, Panel.element("span", {class: "muted"},
      ["Runs as a job of the panel: its console opens here and stays on the Jobs page."])]));
  refreshCommand();
};

Panel.registerPage({
  id: "tools", section: "tools", title: "All Scripts", order: 1, icon: "terminal",
  description: "Every script of the repository as a form, its command ready to copy or launch.",
  async render(container, parameters) {
    const listHolder = Panel.element("div", {class: "file-list"}, [Panel.loading("Reading the arguments of every " +
      "script (the first time takes a while)…")]);
    const formHolder = Panel.element("div", {}, [Panel.emptyState("terminal", "Choose a script",
      "Its form shows every argument with its help; the required ones come first.")]);
    let searchText = "";
    let drawList = () => {};
    const search = Panel.searchField("Search scripts", (text) => { searchText = text; drawList(); },
      {width: "100%"});
    container.append(Panel.element("div", {class: "columns"}, [
      Panel.element("div", {class: "column-side"}, [Panel.card(null, [search, Panel.element("div",
        {style: {height: "8px"}}), listHolder])]),
      Panel.element("div", {class: "column-main"}, [Panel.card(null, [formHolder])])]));
    const tools = (await Panel.api("/api/tools/list")).tools;
    const inCategory = tools.filter((tool) => !parameters.category || tool.category.toLowerCase() ===
      parameters.category.toLowerCase());
    drawList = () => {
      const words = searchText.toLowerCase().split(/\s+/).filter(Boolean);
      const shown = inCategory.filter((tool) => words.every((word) => (`${tool.module} ${tool.category} ` +
        `${tool.parser.description || ""}`).toLowerCase().includes(word)));
      const categories = [...new Set(shown.map((tool) => tool.category))];
      listHolder.replaceChildren(...(shown.length ? categories.flatMap((category) => [
        Panel.element("div", {class: "file-group-title"}, [category]),
        ...shown.filter((tool) => tool.category === category).map((tool) => Panel.element("div", {
          class: "file-entry" + (tool.module === parameters.module ? " active" : ""),
          onclick: () => Panel.navigate("tools", {category: parameters.category, module: tool.module}),
          title: tool.module}, [
          Panel.element("div", {class: "tool-entry-title"}, [Panel.markWords(Panel.humanizeName(
            tool.module.split(".").pop()), words)]),
          Panel.element("div", {class: "tool-entry-description"}, [Panel.firstSentence(tool.parser.description)])]))])
        : [Panel.emptyState("search", "No script matches", "Search with other words.")]));
    };
    drawList();
    const tool = tools.find((item) => item.module === parameters.module);
    if (tool) {
      const initialValues = Object.fromEntries(Object.entries(parameters).filter(([name]) =>
        !["module", "category", "tab"].includes(name)));
      Panel.renderToolForm(formHolder, tool, initialValues);
    }
  },
});

// Entries of the other sections opening the scripts of their category
Panel.registerPage({id: "evaluation-scripts", section: "explore", title: "Evaluation Scripts", order: 3,
  icon: "clipboard-check", description: "Evaluate a checkpoint on a split, compare evaluations, explore thresholds.",
  href: Panel.href("tools", {category: "evaluation"}), render: (container) => Panel.pages.tools.render(container,
    {category: "evaluation"})});
Panel.registerPage({id: "deployment-scripts", section: "deploy", title: "Deployment Scripts", order: 5, icon: "rocket",
  description: "Export a run, check the exported formats, benchmark the serving.",
  href: Panel.href("tools", {category: "deployment"}), render: (container) => Panel.pages.tools.render(container,
    {category: "deployment"})});
Panel.registerPage({id: "data-scripts", section: "data", title: "Data Scripts", order: 2, icon: "wrench",
  description: "Create, convert, split and check the datasets.",
  href: Panel.href("tools", {category: "data"}), render: (container) => Panel.pages.tools.render(container,
    {category: "data"})});
Panel.registerPage({id: "model-scripts", section: "tools", title: "Pretrained Models", order: 2, icon: "brain",
  description: "Download the shared pretrained models, or publish one to the shared Google Drive folder.",
  href: Panel.href("tools", {category: "models"}), render: (container) => Panel.pages.tools.render(container,
    {category: "models"})});
