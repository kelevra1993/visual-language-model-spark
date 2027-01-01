/*
Core of the control panel page: the requests to the routes of the server (Panel.api), the registry of the pages
(Panel.registerPage, called by every script of pages/), the sidebar of the sections with their icons and folding, the
top bar (breadcrumb, page description, search, machine and jobs status), the router reading the hash of the address,
the timers of a page stopped when another page opens (Panel.every), the element and icon builders (Panel.element,
Panel.icon), the keyboard shortcuts and the formatting of numbers, sizes, durations and dates. The components shared by
the pages are in panel_components.js, the command palette in panel_palette.js.
*/
"use strict";

// The pages build their content with optional parts ('condition ? element : null'): appending such a missing part adds
// nothing instead of the text "null"
for (const methodName of ["append", "prepend", "replaceChildren"]) {
  const originalMethod = Element.prototype[methodName];
  Element.prototype[methodName] = function (...nodes) {
    return originalMethod.apply(this, nodes.filter((node) => node !== null && node !== undefined && node !== false));
  };
}

const Panel = {
  // Sections of the sidebar in the order of the work, each page naming its section
  sections: [
    {id: "overview", title: "Overview"},
    {id: "build", title: "Train"},
    {id: "explore", title: "Analyse"},
    {id: "deploy", title: "Deploy"},
    {id: "data", title: "Data"},
    {id: "tools", title: "Tools"},
  ],
  pages: {},
  information: null,
  currentTimers: [],
  currentCleanups: [],
  openModalClosers: new Set(),
  renderToken: 0,
};

// Requests to the server: a GET with a query, or a POST with a JSON body; a refusal raises its message
Panel.api = async function (path, options = {}) {
  const query = options.query ? "?" + new URLSearchParams(
    Object.entries(options.query).filter(([, value]) => value !== undefined && value !== null)).toString() : "";
  const request = options.body !== undefined
    ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(options.body)}
    : {method: "GET"};
  const response = await fetch(path + query, request);
  let content;
  try {
    content = await response.json();
  } catch (error) {
    throw new Error(`${path}: answer ${response.status} is not JSON`);
  }
  if (!response.ok) {
    const failure = new Error(content.error || `${path}: answer ${response.status}`);
    failure.status = response.status;
    failure.traceback = content.traceback;
    throw failure;
  }
  return content;
};

// Address of a file of the machine, served by the file route
Panel.fileUrl = function (path) {
  return "/files?path=" + encodeURIComponent(path);
};

// Registration of a page by its script: id (the hash), section, title, icon, one-sentence description shown under the
// title, order in the section, hidden from the sidebar or not, and its render(container, parameters) function
Panel.registerPage = function (page) {
  Panel.pages[page.id] = Object.assign({order: 50, hidden: false, icon: "circle-dot", description: ""}, page);
};

// Element builder: Panel.element("div", {class: "card", onclick: ...}, [children or texts])
Panel.element = function (tag, attributes = {}, children = []) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (name.startsWith("on") && typeof value === "function") {
      element.addEventListener(name.slice(2), value);
    } else if (name === "class") {
      element.className = value;
    } else if (name === "style" && typeof value === "object") {
      // Custom properties ('--thumbnail-size') are set by name, the others as properties of the style
      for (const [property, propertyValue] of Object.entries(value)) {
        if (property.startsWith("--")) element.style.setProperty(property, propertyValue);
        else element.style[property] = propertyValue;
      }
    } else if (name === "html") {
      element.innerHTML = value;
    } else if (value === true) {
      element.setAttribute(name, "");
    } else {
      element.setAttribute(name, value);
    }
  }
  for (const child of [].concat(children)) {
    if (child === undefined || child === null || child === false) continue;
    element.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return element;
};

// Icon of the Lucide set of panel_icons.js, drawn in the colour of the text around it
Panel.icon = function (name, className = "") {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("class", `icon ${className}`.trim());
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = PANEL_ICONS[name] || PANEL_ICONS["circle-dot"];
  return svg;
};

// Timers of the current page, stopped when another page opens
Panel.every = function (milliseconds, callback, runNow = true) {
  if (runNow) callback();
  const timer = setInterval(callback, milliseconds);
  Panel.currentTimers.push(timer);
  return timer;
};

// Cleanups of the current page (a chart listener, an inference session), run when another page opens
Panel.onLeave = function (callback) {
  Panel.currentCleanups.push(callback);
};

// Address of a page with its parameters, and the navigation to it
Panel.href = function (pageId, parameters = {}) {
  const query = new URLSearchParams(
    Object.entries(parameters).filter(([, value]) => value !== undefined && value !== null && value !== ""));
  const queryText = query.toString();
  return `#/${pageId}${queryText ? "?" + queryText : ""}`;
};

Panel.navigate = function (pageId, parameters = {}) {
  window.location.hash = Panel.href(pageId, parameters);
};

// Page and parameters of an address, and of the current one
Panel.readRouteOf = function (hashText) {
  const hash = hashText.replace(/^#\/?/, "");
  const [pageId, queryText] = hash.split("?");
  return {pageId: pageId || "dashboard", parameters: Object.fromEntries(new URLSearchParams(queryText || ""))};
};
Panel.readRoute = function () {
  return Panel.readRouteOf(window.location.hash);
};

// Settings of the page kept in the browser between visits (folded sections, folded sidebar)
Panel.readStored = function (key, fallback) {
  try {
    const value = localStorage.getItem(`panel.${key}`);
    return value === null ? fallback : JSON.parse(value);
  } catch (error) {
    return fallback;
  }
};
Panel.writeStored = function (key, value) {
  localStorage.setItem(`panel.${key}`, JSON.stringify(value));
};

// Pages of the sidebar in their sections and order, the hidden ones left out
Panel.listNavigationPages = function () {
  return Panel.sections.map((section) => ({section, pages: Object.values(Panel.pages)
    .filter((page) => page.section === section.id && !page.hidden).sort((first, second) => first.order - second.order)}))
    .filter((group) => group.pages.length);
};

// The page entry of the sidebar matching the current address: an entry with its own address (a category of the
// scripts page, a tab of the serving page) when the address holds its parameters, the page itself otherwise
Panel.findActiveEntry = function () {
  const {pageId, parameters} = Panel.readRoute();
  const pages = Object.values(Panel.pages);
  const hrefMatch = pages.find((page) => page.href && Panel.readRouteOf(page.href).pageId === pageId &&
    Object.entries(Panel.readRouteOf(page.href).parameters).every(([name, value]) => parameters[name] === value));
  return hrefMatch || pages.find((page) => !page.href && !page.hidden && (page.id === pageId ||
    page.activeFor?.includes(pageId)));
};

// Sidebar: one folding group per section with the icon and title of its pages, the current page marked
Panel.renderNavigation = function () {
  const navigation = document.getElementById("navigation");
  const activeEntry = Panel.findActiveEntry();
  const foldedSections = new Set(Panel.readStored("foldedSections", []));
  navigation.replaceChildren(...Panel.listNavigationPages().map(({section, pages}) => {
    const group = Panel.element("div", {class: "navigation-section" + (foldedSections.has(section.id) &&
      !pages.includes(activeEntry) ? " folded" : "")});
    const title = Panel.element("div", {class: "navigation-section-title", title: "Fold or unfold the section",
      onclick: () => {
        group.classList.toggle("folded");
        const folded = new Set(Panel.readStored("foldedSections", []));
        if (group.classList.contains("folded")) folded.add(section.id); else folded.delete(section.id);
        Panel.writeStored("foldedSections", [...folded]);
      }}, [Panel.icon("chevron-down"), section.title]);
    group.append(title, ...pages.map((page) => Panel.element("a", {
      href: page.href || Panel.href(page.id), title: page.description || page.title,
      class: "navigation-link" + (page === activeEntry ? " active" : ""), "data-page": page.id,
    }, [Panel.icon(page.icon), Panel.element("span", {class: "navigation-label"}, [page.title]),
      page.id === "jobs" ? Panel.element("span", {class: "navigation-count", id: "running-jobs-count", hidden: true})
        : null])));
    return group;
  }));
};

// Top bar title: the section (and the parent entry of a hidden page, the runs of the run page) as a breadcrumb, the
// page title and its description
Panel.renderTitle = function (page) {
  const section = Panel.sections.find((item) => item.id === page.section);
  const activeEntry = Panel.findActiveEntry();
  const shown = !page.hidden && activeEntry && activeEntry.section === page.section ? activeEntry : page;
  const parentEntry = page.hidden && activeEntry ? activeEntry : null;
  document.getElementById("top-bar-title").replaceChildren(
    Panel.element("div", {class: "page-title"}, [section ? Panel.element("span", {class: "breadcrumb"},
      [section.title, Panel.icon("chevron-right"), parentEntry ? Panel.element("a", {href: parentEntry.href ||
        Panel.href(parentEntry.id)}, [parentEntry.title]) : null, parentEntry ? Panel.icon("chevron-right") : null])
      : null, shown.title]),
    shown.description ? Panel.element("div", {class: "page-description", title: shown.description},
      [shown.description]) : null);
  document.title = `${shown.title} · Control Panel`;
  if (Panel.showActivityInTab) Panel.showActivityInTab(Panel.runningCount);
};

// Opening of the page of the current address: the timers and cleanups of the previous page stopped, the page
// rendered into the content area, an error of the page shown in its place
Panel.renderRoute = async function (event) {
  // A navigation away from a page holding unsaved changes asks first, the address put back while it waits
  if (event?.type === "hashchange" && Panel.unsavedChangesCheck && Panel.unsavedChangesCheck()) {
    const target = location.href;
    history.replaceState(null, "", event.oldURL);
    if (!await Panel.confirm("Leave without saving", "This page holds unsaved changes. Leave it and lose them?",
      "Leave", "danger")) return;
    Panel.unsavedChangesCheck = null;
    location.href = target;
    return;
  }
  Panel.unsavedChangesCheck = null;
  Panel.currentTimers.forEach((timer) => clearInterval(timer));
  Panel.currentTimers = [];
  Panel.currentCleanups.forEach((cleanup) => {
    try { cleanup(); } catch (error) { console.error(error); }
  });
  Panel.currentCleanups = [];
  [...Panel.openModalClosers].forEach((closeModal) => closeModal(null));
  Panel.renderToken += 1;
  const {pageId, parameters} = Panel.readRoute();
  const page = Panel.pages[pageId] || Panel.pages.dashboard;
  Panel.renderNavigation();
  Panel.renderTitle(page);
  const content = document.getElementById("content");
  content.scrollTop = 0;

  // A loading line shown above the page until its render ends, the pages waiting for a slow answer before drawing
  // (the run page reading the events of a large run) showing it alone; the page draws into a holder of its own, so
  // that a render overtaken by another address draws into a detached holder rather than under the new page
  const pageLoading = Panel.loading();
  const pageHolder = Panel.element("div", {class: "page-holder"});
  content.replaceChildren(pageLoading, pageHolder);
  try {
    await page.render(pageHolder, parameters);
  } catch (error) {
    pageHolder.append(Panel.errorBox(error));
  } finally {
    pageLoading.remove();
  }
};

// True while the page rendered by a request is still the one shown, so that a late answer does not draw over another
Panel.isCurrentRender = function (token) {
  return token === Panel.renderToken;
};

// Box showing an error of a request or a page, with its traceback folded
Panel.errorBox = function (error) {
  return Panel.element("div", {class: "error-box"}, [
    Panel.element("strong", {}, ["Error: "]), String(error.message || error),
    error.traceback ? Panel.element("details", {}, [Panel.element("summary", {}, ["Traceback"]),
      Panel.element("pre", {}, [error.traceback])]) : null,
  ]);
};

// Formatting of the values shown by the pages
Panel.format = {
  number(value, decimals = 2) {
    if (value === null || value === undefined || Number.isNaN(value)) return "–";
    return Number(value).toLocaleString("en-US", {maximumFractionDigits: decimals, minimumFractionDigits: 0});
  },
  integer(value) {
    if (value === null || value === undefined) return "–";
    return Math.round(value).toLocaleString("en-US").replace(/,/g, " ");
  },
  percent(value, decimals = 2) {
    if (value === null || value === undefined || Number.isNaN(value)) return "–";
    return `${(value * 100).toFixed(decimals)} %`;
  },
  gigabytes(value) {
    if (value === null || value === undefined) return "–";
    return `${value.toFixed(1)} GB`;
  },
  megabytes(value) {
    if (value === null || value === undefined) return "–";
    return value >= 1024 ? `${(value / 1024).toFixed(2)} GB` : `${value.toFixed(1)} MB`;
  },
  bytes(value) {
    if (value === null || value === undefined) return "–";
    const units = ["bytes", "KB", "MB", "GB", "TB"];
    let unitIndex = 0;
    while (value >= 1024 && unitIndex < units.length - 1) { value /= 1024; unitIndex += 1; }
    return `${unitIndex ? value.toFixed(1) : value} ${units[unitIndex]}`;
  },
  duration(seconds) {
    if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "–";
    seconds = Math.max(0, Math.round(seconds));
    const days = Math.floor(seconds / 86400), hours = Math.floor((seconds % 86400) / 3600);
    const minutes = Math.floor((seconds % 3600) / 60), remaining = seconds % 60;
    if (days) return `${days} d ${hours} h`;
    if (hours) return `${hours} h ${minutes} min`;
    if (minutes) return `${minutes} min ${remaining} s`;
    return `${remaining} s`;
  },
  // A Unix time (seconds) or an ISO date, as a date and as the time elapsed since
  date(value) {
    if (value === null || value === undefined) return "–";
    const date = typeof value === "number" ? new Date(value * 1000) : new Date(value);
    return date.toLocaleString("en-GB", {year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit",
      minute: "2-digit"});
  },
  ago(value) {
    if (value === null || value === undefined) return "–";
    const time = typeof value === "number" ? value * 1000 : new Date(value).getTime();
    return `${Panel.format.duration((Date.now() - time) / 1000)} ago`;
  },
  iterations(value) {
    if (value === null || value === undefined) return "–";
    return value >= 1e9 ? "unbounded" : Panel.format.integer(value);
  },
};

// Folding of the sidebar to its icons, kept between visits
Panel.toggleSidebar = function () {
  document.body.classList.toggle("sidebar-folded");
  Panel.writeStored("sidebarFolded", document.body.classList.contains("sidebar-folded"));
};

// Start of the page: the description of the panel read, the page scripts loaded, the sidebar, top bar, shortcuts and
// router started
Panel.start = async function () {
  document.body.classList.toggle("sidebar-folded", Panel.readStored("sidebarFolded", false));
  try {
    Panel.information = await Panel.api("/api/panel/information");
  } catch (error) {
    document.getElementById("content").append(Panel.errorBox(error));
    return;
  }
  for (const script of Panel.information.page_scripts) {
    await new Promise((resolve) => {
      const element = Panel.element("script", {src: "/" + script});
      element.onload = resolve;
      element.onerror = () => { console.error(`Page script ${script} failed to load`); resolve(); };
      document.body.append(element);
    });
  }
  document.querySelector(".brand-subtitle").textContent = Panel.information.hostname;
  document.querySelector(".brand-mark").replaceChildren(Panel.icon("scan-eye"));
  document.getElementById("sidebar-toggle").replaceChildren(Panel.icon("panel-left", "large"));
  document.getElementById("sidebar-toggle").addEventListener("click", Panel.toggleSidebar);
  document.getElementById("search-trigger").replaceChildren(Panel.icon("search"),
    Panel.element("span", {class: "search-text"}, ["Search pages, runs, scripts…"]),
    Panel.element("kbd", {}, [/Mac/.test(navigator.platform) ? "⌘K" : "Ctrl K"]));
  document.getElementById("search-trigger").addEventListener("click", () => Panel.openPalette());
  window.addEventListener("hashchange", Panel.renderRoute);
  window.addEventListener("beforeunload", (event) => {
    if ((Panel.unsavedChangesCheck && Panel.unsavedChangesCheck()) || Panel.pendingUndoKeys.size) {
      event.preventDefault();
      event.returnValue = "";
    }
  });
  document.addEventListener("keydown", Panel.handleShortcut);
  Panel.startStatus();
  await Panel.renderRoute();
};

// Keyboard shortcuts of every page: the command palette (Ctrl or Cmd K, or '/'), the list of shortcuts ('?') and the
// folding of the sidebar ('['), the single keys ignored while typing in a field
Panel.handleShortcut = function (event) {
  const typing = event.target.closest?.("input, textarea, select, [contenteditable]");
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    Panel.openPalette();
    return;
  }
  if (typing || event.ctrlKey || event.metaKey || event.altKey || Panel.openModalClosers.size) return;
  if (event.key === "/") { event.preventDefault(); Panel.openPalette(); }
  else if (event.key === "?") { event.preventDefault(); Panel.showShortcuts(); }
  else if (event.key === "[") { event.preventDefault(); Panel.toggleSidebar(); }
};

// Dialog listing the keyboard shortcuts
Panel.showShortcuts = function () {
  const command = /Mac/.test(navigator.platform) ? "⌘" : "Ctrl";
  const shortcuts = [[[command, "K"], "Search and open a page, a run, a configuration or a script"],
    [["/"], "Same search, from anywhere outside a field"], [["↑", "↓", "Enter"], "Move in the search results and open one"],
    [["["], "Fold or unfold the sidebar"], [["←", "→"], "Previous and next image of an enlarged image"],
    [["Esc"], "Close a dialog"], [["?"], "This list"]];
  Panel.modal({title: "Keyboard shortcuts", content: Panel.element("div", {class: "shortcut-list"},
    shortcuts.flatMap(([keys, text]) => [Panel.element("div", {class: "row"}, keys.map((key) =>
      Panel.element("kbd", {}, [key]))), Panel.element("span", {class: "muted"}, [text])]))});
};

// Machine and jobs status, read every ten seconds whatever the page: the GPU and memory meters of the sidebar, the
// trainings and jobs of the top bar, the running jobs counted next to the jobs page, the ended jobs notified
Panel.startStatus = function () {
  const status = document.getElementById("top-bar-status");
  const footer = document.getElementById("sidebar-footer");
  const meter = (label, valueText, fraction, warning) => Panel.element("div", {class: "sidebar-meter"}, [
    Panel.element("div", {class: "sidebar-meter-label"}, [Panel.element("span", {}, [label]),
      Panel.element("span", {}, [valueText])]),
    Panel.element("div", {class: "meter" + (warning ? " warning" : "")}, [Panel.element("span",
      {style: {width: `${Math.max(0, Math.min(1, fraction)) * 100}%`}})])]);
  const refresh = async () => {
    try {
      const [system, jobs] = await Promise.all([Panel.api("/api/system/status"), Panel.api("/api/jobs/list")]);
      const gpu = system.gpus[0];
      const memory = system.memory;
      const runningJobs = jobs.jobs.filter((job) => ["running", "starting"].includes(job.status));
      const lowMemory = memory.available_gigabytes < 25;
      status.replaceChildren(
        Panel.element("a", {class: "status-chip", href: Panel.href("dashboard"), title: "Trainings running on the " +
          "machine, from the panel or a terminal"}, [Panel.element("span", {class: "dot" + (system.trainings.length
          ? " live" : "")}), Panel.element("strong", {}, [String(system.trainings.length)]),
          `training${system.trainings.length === 1 ? "" : "s"}`]),
        Panel.element("a", {class: "status-chip", href: Panel.href("jobs"), title: "Jobs of the panel running"}, [
          Panel.element("span", {class: "dot" + (runningJobs.length ? " accent" : "")}),
          Panel.element("strong", {}, [String(runningJobs.length)]), `job${runningJobs.length === 1 ? "" : "s"}`]),
        lowMemory ? Panel.element("a", {class: "status-chip warning", href: Panel.href("machine"),
          title: "The training queue waits while less than its memory margin is available"},
          [Panel.icon("triangle-alert"), `${Panel.format.gigabytes(memory.available_gigabytes)} free`]) : null);
      const usedFraction = 1 - memory.available_gigabytes / memory.total_gigabytes;
      footer.replaceChildren(
        gpu ? meter(`GPU · ${gpu.name.replace(/^NVIDIA /, "")}`, `${Panel.format.number(gpu.utilization_percent, 0)} %`,
          (gpu.utilization_percent || 0) / 100, false) : null,
        meter("Memory used", `${Panel.format.number(memory.total_gigabytes - memory.available_gigabytes, 0)} / ` +
          `${Panel.format.number(memory.total_gigabytes, 0)} GB`, usedFraction, lowMemory),
        Panel.element("div", {class: "sidebar-git", title: Panel.information.git.commit}, [Panel.icon("git-compare"),
          `${Panel.information.git.branch} · ${Panel.information.git.commit.slice(0, 7)}`,
          Panel.information.git.changed_files !== "0" ? ` · ${Panel.information.git.changed_files} changed` : ""]));
      const count = document.getElementById("running-jobs-count");
      if (count) { count.textContent = String(runningJobs.length); count.hidden = !runningJobs.length; }
      Panel.notifyEndedJobs(jobs.jobs);
      Panel.showActivityInTab(system.trainings.length + runningJobs.filter((job) => job.kind !== "training").length);
    } catch (error) {
      status.replaceChildren(Panel.element("span", {class: "status-chip warning"}, [Panel.icon("plug"),
        "Panel unreachable"]));
    }
  };
  refresh();
  setInterval(refresh, 10000);
};

// Notification of the jobs that ended since the last read, as a toast and as a browser notification when allowed,
// only for the jobs that ran a minute or more (a failure always), a failure kept for the tab until the jobs page opens
Panel.knownJobStatus = null;
Panel.unseenFailures = 0;
Panel.notifyEndedJobs = function (jobs) {
  const previousStatus = Panel.knownJobStatus;
  Panel.knownJobStatus = Object.fromEntries(jobs.map((job) => [job.job_identifier, job.status]));
  if (previousStatus === null) return;
  for (const job of jobs) {
    const before = previousStatus[job.job_identifier];
    if (before && ["running", "starting"].includes(before) && !["running", "starting"].includes(job.status)) {
      const failed = !["finished", "stopped"].includes(job.status);
      if (failed) Panel.unseenFailures += 1;
      const seconds = job.ended && job.started ? (new Date(job.ended) - new Date(job.started)) / 1000 : Infinity;
      if (!failed && seconds < 60) continue;
      const message = `${job.title}: ${job.status}`;
      Panel.toast(message, failed ? "warning" : "success");
      if (window.Notification && Notification.permission === "granted") new Notification(message);
    }
  }
};

// Tab of the panel: its title starts with the failures not yet seen or the work running, and its icon carries a red
// or green dot, so that a background tab tells how the trainings go
Panel.runningCount = 0;
Panel.showActivityInTab = function (runningCount) {
  Panel.runningCount = runningCount;
  if (Panel.readRoute().pageId === "jobs") Panel.unseenFailures = 0;
  const prefix = Panel.unseenFailures ? `(${Panel.unseenFailures} failed) ` : runningCount ? `(${runningCount} ` +
    "running) " : "";
  document.title = prefix + document.title.replace(/^\(\d+ (failed|running)\) /, "");
  const dotColour = Panel.unseenFailures ? "%23ef5350" : runningCount ? "%23addb67" : null;
  const dot = dotColour ? `%3Ccircle cx='25' cy='7' r='6.5' fill='${dotColour}' stroke='%23011627' stroke-width='2'/%3E`
    : "";
  const icon = document.querySelector("link[rel=icon]");
  if (icon) icon.href = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect " +
    "width='32' height='32' rx='8' fill='%2382aaff'/%3E%3Ccircle cx='16' cy='16' r='6' fill='none' stroke='%23011627' " +
    `stroke-width='3'/%3E${dot}%3C/svg%3E`;
};

window.addEventListener("load", Panel.start);
