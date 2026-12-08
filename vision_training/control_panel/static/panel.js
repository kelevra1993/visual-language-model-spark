/*
Core of the control panel page: the requests to the routes of the server (Panel.api), the registry of the pages
(Panel.registerPage, called by every script of pages/), the sections of the sidebar, the router reading the hash of the
address, the timers of a page stopped when another page opens (Panel.every), the element builder (Panel.element) and
the formatting of numbers, sizes, durations and dates. The components shared by the pages are in panel_components.js.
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
  // Sections of the sidebar in their order, each page naming its section
  sections: [
    {id: "overview", title: "Overview"},
    {id: "build", title: "Configure And Train"},
    {id: "explore", title: "Runs"},
    {id: "evaluate", title: "Evaluate"},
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

// Registration of a page by its script: id (the hash), section, title, order in the section, hidden from the sidebar
// or not, and its render(container, parameters) function
Panel.registerPage = function (page) {
  Panel.pages[page.id] = Object.assign({order: 50, hidden: false}, page);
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

// Sidebar: one group per section, its pages in their order, the current page marked
Panel.renderNavigation = function () {
  const navigation = document.getElementById("navigation");
  navigation.replaceChildren();
  const {pageId, parameters} = Panel.readRoute();

  // A page entry with its own address (a category of the scripts page) is the current one when the address holds its
  // parameters; the page itself is current otherwise
  const hrefPageMatches = Object.values(Panel.pages).filter((page) => page.href && Panel.readRouteOf(page.href).pageId
    === pageId && Object.entries(Panel.readRouteOf(page.href).parameters).every(([name, value]) =>
      parameters[name] === value));
  const isActive = (page) => page.href ? hrefPageMatches.includes(page)
    : !hrefPageMatches.length && (page.id === pageId || page.activeFor?.includes(pageId));
  for (const section of Panel.sections) {
    const sectionPages = Object.values(Panel.pages).filter((page) => page.section === section.id && !page.hidden)
      .sort((first, second) => first.order - second.order);
    if (!sectionPages.length) continue;
    const links = sectionPages.map((page) => Panel.element("a", {
      href: page.href || Panel.href(page.id),
      class: "navigation-link" + (isActive(page) ? " active" : ""),
    }, [page.title]));
    navigation.append(Panel.element("div", {class: "navigation-section"}, [
      Panel.element("div", {class: "navigation-section-title"}, [section.title]), ...links]));
  }
};

// Opening of the page of the current address: the timers and cleanups of the previous page stopped, the page
// rendered into the content area, an error of the page shown in its place
Panel.renderRoute = async function () {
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
  document.getElementById("top-bar-title").textContent = page.title;
  document.title = `${page.title} · Control Panel`;
  const content = document.getElementById("content");
  content.scrollTop = 0;

  // A loading line shown above the page until its render ends, the pages waiting for a slow answer before drawing
  // (the run page reading the events of a large run) showing it alone
  const pageLoading = Panel.loading();
  content.replaceChildren(pageLoading);
  try {
    await page.render(content, parameters);
  } catch (error) {
    content.append(Panel.errorBox(error));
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

// Start of the page: the description of the panel read, the page scripts loaded, the top bar and the router started
Panel.start = async function () {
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
  const git = Panel.information.git;
  document.getElementById("sidebar-footer").replaceChildren(
    Panel.element("div", {}, [Panel.information.hostname]),
    Panel.element("div", {class: "muted", title: git.commit}, [`${git.branch} · ${git.commit.slice(0, 7)}`,
      git.changed_files !== "0" ? ` · ${git.changed_files} changed` : ""]));
  window.addEventListener("hashchange", Panel.renderRoute);
  Panel.startTopBar();
  await Panel.renderRoute();
};

// Top bar: the GPU, the available memory and the running jobs, read every ten seconds whatever the page
Panel.startTopBar = function () {
  const status = document.getElementById("top-bar-status");
  const refresh = async () => {
    try {
      const [system, jobs] = await Promise.all([Panel.api("/api/system/status"), Panel.api("/api/jobs/list")]);
      const gpu = system.gpus[0];
      const runningJobs = jobs.jobs.filter((job) => job.status === "running");
      status.replaceChildren(
        gpu ? Panel.element("span", {class: "status-chip", title: gpu.name},
          [`GPU ${Panel.format.number(gpu.utilization_percent, 0)} %`]) : null,
        Panel.element("span", {class: "status-chip" + (system.memory.available_gigabytes < 25 ? " warning" : ""),
          title: "Available memory"}, [`${Panel.format.gigabytes(system.memory.available_gigabytes)} free`]),
        Panel.element("a", {class: "status-chip", href: Panel.href("jobs")},
          [`${system.trainings.length} training${system.trainings.length === 1 ? "" : "s"} · ` +
           `${runningJobs.length} job${runningJobs.length === 1 ? "" : "s"}`]));
      Panel.notifyEndedJobs(jobs.jobs);
    } catch (error) {
      status.replaceChildren(Panel.element("span", {class: "status-chip warning"}, ["Panel unreachable"]));
    }
  };
  refresh();
  setInterval(refresh, 10000);
};

// Notification of the jobs that ended since the last read, as a toast and as a browser notification when allowed
Panel.knownJobStatus = null;
Panel.notifyEndedJobs = function (jobs) {
  const previousStatus = Panel.knownJobStatus;
  Panel.knownJobStatus = Object.fromEntries(jobs.map((job) => [job.job_identifier, job.status]));
  if (previousStatus === null) return;
  for (const job of jobs) {
    const before = previousStatus[job.job_identifier];
    if (before && ["running", "starting"].includes(before) && !["running", "starting"].includes(job.status)) {
      const message = `${job.title}: ${job.status}`;
      Panel.toast(message, job.status === "finished" ? "success" : "warning");
      if (window.Notification && Notification.permission === "granted") new Notification(message);
    }
  }
};

window.addEventListener("load", Panel.start);
