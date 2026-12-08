/*
Command palette of the control panel (Ctrl or Cmd K, or '/'): one search box reaching every page of the sidebar, every
run of the experiments folders, every launch file and every script of the repository, plus a few actions, the results
grouped by kind, moved through with the arrow keys and opened with Enter. The runs, launch files and scripts are read
from the routes of their pages once per opening of the panel page, the scripts last (reading their arguments is slow).
*/
"use strict";

Panel.paletteSources = {runs: null, configurations: null, tools: null};
Panel.paletteRequests = {};

// Items of the palette: the pages, the actions, then the runs, launch files and scripts once read
Panel.listPaletteItems = function () {
  const items = [];
  for (const {section, pages} of Panel.listNavigationPages()) {
    for (const page of pages) {
      items.push({group: "Pages", icon: page.icon, title: page.title, detail: `${section.title} · ${page.description}`,
        open: () => { window.location.hash = page.href || Panel.href(page.id); }});
    }
  }
  items.push({group: "Actions", icon: "panel-left", title: "Fold or unfold the sidebar", detail: "Shortcut [",
    open: Panel.toggleSidebar});
  items.push({group: "Actions", icon: "keyboard", title: "Keyboard shortcuts", detail: "Shortcut ?",
    open: Panel.showShortcuts});
  if (window.Notification && Notification.permission === "default") {
    items.push({group: "Actions", icon: "bell", title: "Notify me when jobs end",
      detail: "A browser notification when a training, evaluation or export of the panel ends",
      open: () => Notification.requestPermission()});
  }
  for (const run of Panel.paletteSources.runs || []) {
    items.push({group: "Runs", icon: "flask-conical", title: [run.experiments_root.split("/").pop(), run.group]
      .filter(Boolean).join(" / ") + ` · ${run.task_code}`, detail: run.run_name,
      open: () => Panel.navigate("run", {run: run.run_folder})});
  }
  for (const file of Panel.paletteSources.configurations || []) {
    items.push({group: "Launch files", icon: "file-cog", title: file.name,
      detail: `${file.task} · ${file.folder.replace("vision_training/configurations/", "")}`,
      open: () => Panel.navigate("configurations", {path: file.path})});
  }
  for (const tool of Panel.paletteSources.tools || []) {
    items.push({group: "Scripts", icon: "terminal", title: Panel.humanizeName(tool.module.split(".").pop()),
      detail: `${tool.module} · ${(tool.parser.description || "").split(/(?<=\.)\s/)[0]}`,
      open: () => Panel.navigate("tools", {module: tool.module})});
  }
  return items;
};

// Score of an item for the typed words: every word in its title or detail, the title matches and the matches at the
// start of a word first; null when a word is missing
Panel.scorePaletteItem = function (item, words) {
  const title = item.title.toLowerCase(), detail = item.detail.toLowerCase();
  let score = 0;
  for (const word of words) {
    const titleIndex = title.indexOf(word);
    if (titleIndex < 0 && !detail.includes(word)) return null;
    score += titleIndex < 0 ? 1 : (titleIndex === 0 || /[\s/._-]/.test(title[titleIndex - 1]) ? 6 : 4);
  }
  return score;
};

// Text with the typed words marked
Panel.markWords = function (text, words) {
  const element = Panel.element("span");
  if (!words.length) { element.textContent = text; return element; }
  const pattern = new RegExp(`(${words.map((word) => word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`, "gi");
  text.split(pattern).forEach((part, index) => element.append(index % 2 ? Panel.element("mark", {}, [part]) : part));
  return element;
};

// Opening of the palette: the search box, the results of the typed words grouped by kind (eight per kind at most, every
// page when nothing is typed), the arrow keys moving the highlight and Enter opening it
Panel.openPalette = function () {
  if (document.querySelector(".palette")) return;
  const input = Panel.element("input", {type: "text", placeholder: "Search pages, runs, launch files, scripts…",
    autocomplete: "off", spellcheck: "false"});
  const results = Panel.element("div", {class: "palette-results"});
  let shownItems = [], highlighted = 0;
  const close = () => {
    backdrop.remove();
    Panel.openModalClosers.delete(close);
    Panel.paletteRedraw = null;
  };
  const choose = (item) => { close(); item.open(); };
  const highlight = (index) => {
    highlighted = Math.max(0, Math.min(shownItems.length - 1, index));
    results.querySelectorAll(".palette-item").forEach((element, itemIndex) =>
      element.classList.toggle("highlighted", itemIndex === highlighted));
    results.querySelectorAll(".palette-item")[highlighted]?.scrollIntoView({block: "nearest"});
  };
  const draw = () => {
    const words = input.value.toLowerCase().split(/\s+/).filter(Boolean);
    const groups = {};
    for (const item of Panel.listPaletteItems()) {
      const score = words.length ? Panel.scorePaletteItem(item, words) : (item.group === "Pages" ? 0 : null);
      if (score !== null) (groups[item.group] ||= []).push({item, score});
    }
    shownItems = [];
    const elements = [];
    for (const [group, entries] of Object.entries(groups)) {
      const kept = entries.sort((first, second) => second.score - first.score)
        .slice(0, words.length ? 8 : entries.length);
      elements.push(Panel.element("div", {class: "palette-group"}, [group]));
      for (const {item} of kept) {
        const index = shownItems.length;
        shownItems.push(item);
        elements.push(Panel.element("div", {class: "palette-item", onclick: () => choose(item),
          onmousemove: () => { if (highlighted !== index) highlight(index); }}, [Panel.icon(item.icon),
          Panel.element("div", {class: "palette-item-text"}, [
            Panel.element("div", {class: "palette-item-title"}, [Panel.markWords(item.title, words)]),
            Panel.element("div", {class: "palette-item-detail"}, [Panel.markWords(item.detail, words)])]),
          Panel.icon("corner-down-left")]));
      }
    }
    const loadingKinds = ["runs", "configurations", "tools"].filter((kind) => Panel.paletteSources[kind] === null);
    if (!shownItems.length) {
      elements.push(Panel.element("div", {class: "empty-state"}, [Panel.icon("search", "huge"),
        Panel.element("strong", {}, ["Nothing matches"]), Panel.element("p", {}, ["Try fewer or shorter words."])]));
    }
    if (loadingKinds.length && words.length) {
      elements.push(Panel.element("div", {class: "loading"}, [Panel.icon("loader-circle", "spinning"),
        `Reading the ${loadingKinds.join(", ").replace("tools", "scripts").replace("configurations", "launch files")}…`]));
    }
    results.replaceChildren(...elements);
    highlight(0);
  };
  input.addEventListener("input", draw);
  input.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown") { event.preventDefault(); highlight(highlighted + 1); }
    else if (event.key === "ArrowUp") { event.preventDefault(); highlight(highlighted - 1); }
    else if (event.key === "Enter" && shownItems[highlighted]) { event.preventDefault(); choose(shownItems[highlighted]); }
    else if (event.key === "Escape") { event.preventDefault(); close(); }
  });
  const palette = Panel.element("div", {class: "palette"}, [
    Panel.element("div", {class: "palette-input"}, [Panel.icon("search", "large"), input, Panel.element("kbd", {},
      ["Esc"])]),
    results,
    Panel.element("div", {class: "palette-footer"}, [
      Panel.element("span", {}, [Panel.element("kbd", {}, ["↑"]), " ", Panel.element("kbd", {}, ["↓"]), " move"]),
      Panel.element("span", {}, [Panel.element("kbd", {}, ["Enter"]), " open"]),
      Panel.element("span", {}, [Panel.element("kbd", {}, ["Esc"]), " close"])])]);
  const backdrop = Panel.element("div", {class: "modal-backdrop palette-backdrop", onclick: (event) => {
    if (event.target === backdrop) close();
  }}, [palette]);
  document.getElementById("modal-layer").append(backdrop);
  Panel.openModalClosers.add(close);
  Panel.paletteRedraw = draw;
  draw();
  input.focus();

  // The runs, launch files and scripts read once, the results redrawn when each arrives
  const sources = [["runs", "/api/runs/list", "runs"], ["configurations", "/api/configurations/list", "files"],
    ["tools", "/api/tools/list", "tools"]];
  for (const [kind, route, key] of sources) {
    if (Panel.paletteSources[kind] !== null || Panel.paletteRequests[kind]) continue;
    Panel.paletteRequests[kind] = Panel.api(route).then((answer) => {
      Panel.paletteSources[kind] = answer[key];
      if (Panel.paletteRedraw) Panel.paletteRedraw();
    }).catch(() => { Panel.paletteSources[kind] = []; });
  }
};
