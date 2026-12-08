/*
Components shared by the pages of the control panel: toasts, modal dialogs and confirmations, cards, sortable tables,
tabs, progress bars, status badges, the line chart of the curves (smoothing, logarithmic axis, hover values), the form
built from the arguments of a script (Panel.argumentForm), the folder and file picker of the path fields, the live
console of a job (its colours and links kept), the image gallery with its enlarged view, and the launch of a script as
a job followed in a dialog.
*/
"use strict";

// Short message in the corner, gone after a few seconds
Panel.toast = function (message, kind = "information") {
  const toast = Panel.element("div", {class: `toast ${kind}`}, [message]);
  document.getElementById("toast-layer").append(toast);
  setTimeout(() => toast.remove(), 6000);
};

// Modal dialog: a title, a content element and buttons; resolves with the value of the button pressed (null when
// closed)
Panel.modal = function ({title, content, buttons = [{label: "Close", value: null}], wide = false}) {
  return new Promise((resolve) => {
    const layer = document.getElementById("modal-layer");
    const close = (value) => {
      backdrop.remove();
      document.removeEventListener("keydown", onKey);
      Panel.openModalClosers.delete(close);
      resolve(value);
    };
    const onKey = (event) => { if (event.key === "Escape") close(null); };
    const dialog = Panel.element("div", {class: "modal" + (wide ? " wide" : "")}, [
      Panel.element("div", {class: "modal-header"}, [Panel.element("h3", {}, [title]),
        Panel.element("button", {class: "icon-button", onclick: () => close(null), title: "Close"}, ["×"])]),
      Panel.element("div", {class: "modal-body"}, [content]),
      Panel.element("div", {class: "modal-footer"}, buttons.map((button) => Panel.element("button", {
        class: button.kind || "", onclick: () => close(button.value)}, [button.label]))),
    ]);
    const backdrop = Panel.element("div", {class: "modal-backdrop", onclick: (event) => {
      if (event.target === backdrop) close(null);
    }}, [dialog]);
    layer.append(backdrop);
    document.addEventListener("keydown", onKey);

    // The dialog is closed when another page opens, so that it never stays over a page it does not belong to
    Panel.openModalClosers.add(close);
  });
};

// Confirmation of an action that cannot be undone or reaches outside the machine
Panel.confirm = async function (title, message, confirmLabel = "Confirm", kind = "danger") {
  const value = await Panel.modal({title, content: Panel.element("p", {}, [message]),
    buttons: [{label: "Cancel", value: false}, {label: confirmLabel, value: true, kind}]});
  return value === true;
};

// Card: a titled box with optional actions next to its title
Panel.card = function (title, children = [], actions = []) {
  return Panel.element("section", {class: "card"}, [
    title ? Panel.element("div", {class: "card-header"}, [Panel.element("h2", {}, [title]),
      Panel.element("div", {class: "card-actions"}, actions)]) : null,
    Panel.element("div", {class: "card-body"}, children),
  ]);
};

// Grid of labelled values
Panel.keyValues = function (pairs) {
  return Panel.element("dl", {class: "key-values"}, pairs.filter(Boolean).flatMap(([key, value]) => [
    Panel.element("dt", {}, [key]), Panel.element("dd", {}, [value instanceof Node ? value : String(value ?? "–")])]));
};

// Progress bar of a fraction in [0, 1]
Panel.progressBar = function (fraction, label) {
  const percent = Math.max(0, Math.min(1, fraction || 0)) * 100;
  return Panel.element("div", {class: "progress", title: label || `${percent.toFixed(1)} %`}, [
    Panel.element("div", {class: "progress-fill", style: {width: `${percent}%`}}),
    Panel.element("span", {class: "progress-label"}, [label || `${percent.toFixed(1)} %`])]);
};

// Badge of the status of a job or a run
Panel.statusBadge = function (status) {
  return Panel.element("span", {class: `badge status-${status}`}, [status]);
};

// Sortable and filterable table: columns of {title, value(row) for sorting and filtering, render(row) for the cell,
// class}, rows, an optional row click and a filter box
Panel.table = function ({columns, rows, onRowClick = null, filterPlaceholder = null, emptyText = "Nothing to show.",
                         initialSort = null, pageSize = 200}) {
  let sortColumn = initialSort ? initialSort.column : null;
  let sortDescending = initialSort ? initialSort.descending : false;
  let filterText = "";
  let shownCount = pageSize;
  const wrapper = Panel.element("div", {class: "table-block"});
  const tableWrapper = Panel.element("div", {class: "table-wrapper"});
  const footer = Panel.element("div", {class: "table-footer muted"});
  const draw = () => {
    let shownRows = rows;
    if (filterText) {
      const words = filterText.toLowerCase().split(/\s+/).filter(Boolean);
      shownRows = rows.filter((row) => {
        const text = columns.map((column) => String(column.value ? column.value(row) ?? "" : "")).join(" ")
          .toLowerCase();
        return words.every((word) => text.includes(word));
      });
    }
    if (sortColumn !== null && columns[sortColumn].value) {
      const value = columns[sortColumn].value;
      shownRows = [...shownRows].sort((first, second) => {
        const firstValue = value(first), secondValue = value(second);
        if (firstValue === secondValue) return 0;
        if (firstValue === null || firstValue === undefined) return 1;
        if (secondValue === null || secondValue === undefined) return -1;
        const order = typeof firstValue === "number" && typeof secondValue === "number"
          ? firstValue - secondValue : String(firstValue).localeCompare(String(secondValue), undefined,
            {numeric: true});
        return sortDescending ? -order : order;
      });
    }
    const header = Panel.element("tr", {}, columns.map((column, index) => Panel.element("th", {
      class: (column.value ? "sortable" : "") + (column.class ? " " + column.class : ""),
      onclick: column.value ? () => {
        sortDescending = sortColumn === index ? !sortDescending : false;
        sortColumn = index;
        draw();
      } : null,
    }, [column.title, sortColumn === index ? (sortDescending ? " ▼" : " ▲") : ""])));
    const body = shownRows.slice(0, shownCount).map((row) => Panel.element("tr", {
      class: onRowClick ? "clickable" : "",
      onclick: onRowClick ? (event) => { if (!event.target.closest("a, button, input, select")) onRowClick(row); }
        : null,
    }, columns.map((column) => {
      const cell = column.render ? column.render(row) : (column.value ? column.value(row) : "");
      return Panel.element("td", {class: column.class || ""}, [cell instanceof Node ? cell : String(cell ?? "–")]);
    })));
    tableWrapper.replaceChildren(shownRows.length ? Panel.element("table", {}, [
      Panel.element("thead", {}, [header]), Panel.element("tbody", {}, body)])
      : Panel.element("p", {class: "muted empty"}, [emptyText]));
    footer.replaceChildren(`${shownRows.length} of ${rows.length} row${rows.length === 1 ? "" : "s"}`,
      shownRows.length > shownCount ? Panel.element("button", {class: "link-button", onclick: () => {
        shownCount += pageSize; draw();
      }}, [` · show ${Math.min(pageSize, shownRows.length - shownCount)} more`]) : "");
  };
  if (filterPlaceholder !== null) {
    wrapper.append(Panel.element("input", {type: "search", class: "table-filter", placeholder: filterPlaceholder,
      oninput: (event) => { filterText = event.target.value; draw(); }}));
  }
  wrapper.append(tableWrapper, footer);
  draw();
  wrapper.update = (newRows) => { rows = newRows; draw(); };
  return wrapper;
};

// Tabs: one button per tab, the content of a tab rendered the first time it opens (render(container)), the open tab
// kept in the address parameter 'tab' so that a reload reopens it
Panel.tabs = function (tabs, parameters = {}, onTabChange = null) {
  const bar = Panel.element("div", {class: "tab-bar"});
  const body = Panel.element("div", {class: "tab-body"});
  const rendered = {};
  const open = async (tabId) => {
    for (const button of bar.children) button.classList.toggle("active", button.dataset.tab === tabId);
    for (const panel of body.children) panel.hidden = panel.dataset.tab !== tabId;
    if (!rendered[tabId]) {
      const tab = tabs.find((item) => item.id === tabId);
      const panel = Panel.element("div", {"data-tab": tabId});
      body.append(panel);
      rendered[tabId] = panel;
      try {
        await tab.render(panel);
      } catch (error) {
        panel.append(Panel.errorBox(error));
      }
    }
    if (onTabChange) onTabChange(tabId);
  };
  for (const tab of tabs) {
    bar.append(Panel.element("button", {class: "tab-button", "data-tab": tab.id, onclick: () => {
      const route = Panel.readRoute();
      history.replaceState(null, "", Panel.href(route.pageId, {...route.parameters, tab: tab.id}));
      open(tab.id);
    }}, [tab.title]));
  }
  const initialTab = tabs.some((tab) => tab.id === parameters.tab) ? parameters.tab : tabs[0].id;
  setTimeout(() => open(initialTab), 0);
  return Panel.element("div", {class: "tabs"}, [bar, body]);
};

// Colours of the series of the charts
Panel.seriesColours = ["#2a78d6", "#e8590c", "#2f9e44", "#ae3ec9", "#e03131", "#1098ad", "#f08c00", "#5c7cfa",
  "#c2255c", "#495057", "#37b24d", "#9c36b5"];

// Smoothing of a curve as TensorBoard does it: an exponential moving average corrected for its start
Panel.smoothValues = function (values, factor) {
  if (!factor) return values;
  let last = 0, weight = 0;
  return values.map((value) => {
    last = last * factor + (1 - factor) * value;
    weight = weight * factor + (1 - factor);
    return last / weight;
  });
};

// Line chart of curves: series of {name, steps, values, colour}, a title, optional logarithmic axis, smoothing and
// percent display; the values of every series at the hovered iteration shown in a tooltip, the iterations selected by
// dragging zoomed in (fullSeries keeping every point), a double click going back to every iteration
Panel.lineChart = function (options) {
  const {title, series, logarithmic = false, smoothing = 0, percent = false, height = 240, fullSeries = null} = options;
  const width = 560, margin = {left: 58, right: 12, top: 26, bottom: 30};
  const container = Panel.element("div", {class: "chart"});
  const visibleSeries = series.filter((item) => item.steps.length);
  if (!visibleSeries.length) {
    container.append(Panel.element("div", {class: "chart-title"}, [title]),
      Panel.element("p", {class: "muted empty"}, ["No points yet."]));
    return container;
  }
  const transform = (value) => logarithmic ? Math.log10(Math.max(value, 1e-12)) : value;
  const smoothed = visibleSeries.map((item) => ({...item, shown: Panel.smoothValues(item.values, smoothing)}));
  const allSteps = smoothed.flatMap((item) => item.steps);
  const allValues = smoothed.flatMap((item) => item.shown.map(transform)).filter(Number.isFinite);
  let minimumStep = Math.min(...allSteps), maximumStep = Math.max(...allSteps);
  if (minimumStep === maximumStep) maximumStep = minimumStep + 1;
  let minimumValue = Math.min(...allValues), maximumValue = Math.max(...allValues);
  if (minimumValue === maximumValue) { minimumValue -= 0.5; maximumValue += 0.5; }
  const padding = (maximumValue - minimumValue) * 0.05;
  minimumValue -= padding; maximumValue += padding;
  const plotWidth = width - margin.left - margin.right, plotHeight = height - margin.top - margin.bottom;
  const x = (step) => margin.left + (step - minimumStep) / (maximumStep - minimumStep) * plotWidth;
  const y = (value) => margin.top + (1 - (transform(value) - minimumValue) / (maximumValue - minimumValue)) * plotHeight;
  const formatValue = (value) => {
    if (percent) return `${(value * 100).toFixed(2)} %`;
    const magnitude = Math.abs(value);
    return magnitude !== 0 && (magnitude < 1e-3 || magnitude >= 1e5) ? value.toExponential(2)
      : Panel.format.number(value, 4);
  };
  // Axis labels kept within the margin: four significant digits, the exponent form for the very large or small
  const formatAxisValue = (value) => {
    if (percent) return `${(value * 100).toPrecision(3)} %`;
    const magnitude = Math.abs(value);
    return magnitude !== 0 && (magnitude < 1e-3 || magnitude >= 1e5) ? value.toExponential(1)
      : Panel.format.number(Number(value.toPrecision(4)), 4);
  };
  const svgNamespace = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNamespace, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "chart-svg");
  const add = (tag, attributes, text) => {
    const node = document.createElementNS(svgNamespace, tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    if (text !== undefined) node.textContent = text;
    svg.append(node);
    return node;
  };

  // Grid and axis labels
  for (let tick = 0; tick <= 4; tick += 1) {
    const valueAtTick = minimumValue + (maximumValue - minimumValue) * tick / 4;
    const tickY = margin.top + (1 - tick / 4) * plotHeight;
    add("line", {x1: margin.left, x2: width - margin.right, y1: tickY, y2: tickY, class: "chart-grid"});
    const labelValue = logarithmic ? Math.pow(10, valueAtTick) : valueAtTick;
    add("text", {x: margin.left - 6, y: tickY + 4, class: "chart-axis-label", "text-anchor": "end"},
      formatAxisValue(labelValue));
  }
  for (let tick = 0; tick <= 4; tick += 1) {
    const stepAtTick = minimumStep + (maximumStep - minimumStep) * tick / 4;
    add("text", {x: x(stepAtTick), y: height - 10, class: "chart-axis-label", "text-anchor": "middle"},
      stepAtTick >= 1e4 ? `${(stepAtTick / 1000).toFixed(stepAtTick >= 1e5 ? 0 : 1)}k` : Math.round(stepAtTick));
  }

  // One line per series, its points sampled down to the width of the chart
  smoothed.forEach((item, index) => {
    const colour = item.colour || Panel.seriesColours[index % Panel.seriesColours.length];
    const stride = Math.max(1, Math.floor(item.steps.length / 1200));
    const points = [];
    for (let pointIndex = 0; pointIndex < item.steps.length; pointIndex += stride) {
      points.push(`${x(item.steps[pointIndex]).toFixed(1)},${y(item.shown[pointIndex]).toFixed(1)}`);
    }
    const lastIndex = item.steps.length - 1;
    points.push(`${x(item.steps[lastIndex]).toFixed(1)},${y(item.shown[lastIndex]).toFixed(1)}`);
    if (smoothing) {
      const rawPoints = item.steps.filter((_, pointIndex) => pointIndex % stride === 0)
        .map((step, pointIndex) => `${x(step).toFixed(1)},${y(item.values[pointIndex * stride]).toFixed(1)}`);
      add("polyline", {points: rawPoints.join(" "), fill: "none", stroke: colour, "stroke-width": 1, opacity: 0.25});
    }
    add("polyline", {points: points.join(" "), fill: "none", stroke: colour, "stroke-width": 1.6});
    if (item.steps.length <= 40) {
      item.steps.forEach((step, pointIndex) => add("circle", {cx: x(step), cy: y(item.shown[pointIndex]), r: 2.4,
        fill: colour}));
    }
  });

  // Hover line and tooltip with the value of every series at the nearest iteration
  const hoverLine = add("line", {y1: margin.top, y2: height - margin.bottom, class: "chart-hover", visibility: "hidden"});
  const tooltip = Panel.element("div", {class: "chart-tooltip", hidden: true});
  svg.addEventListener("mousemove", (event) => {
    const box = svg.getBoundingClientRect();
    const mouseX = (event.clientX - box.left) / box.width * width;
    const step = minimumStep + (mouseX - margin.left) / plotWidth * (maximumStep - minimumStep);
    hoverLine.setAttribute("x1", mouseX);
    hoverLine.setAttribute("x2", mouseX);
    hoverLine.setAttribute("visibility", "visible");
    const lines = smoothed.map((item, index) => {
      let nearest = 0;
      for (let pointIndex = 0; pointIndex < item.steps.length; pointIndex += 1) {
        if (Math.abs(item.steps[pointIndex] - step) < Math.abs(item.steps[nearest] - step)) nearest = pointIndex;
      }
      const colour = item.colour || Panel.seriesColours[index % Panel.seriesColours.length];
      return Panel.element("div", {}, [Panel.element("span", {class: "swatch", style: {background: colour}}),
        `${item.name}: ${formatValue(item.shown[nearest])} @ ${Panel.format.integer(item.steps[nearest])}`]);
    });
    tooltip.replaceChildren(...lines);
    tooltip.hidden = false;
    tooltip.style.left = `${Math.min(event.clientX - box.left + 12, box.width - 220)}px`;
    tooltip.style.top = `${event.clientY - box.top + 12}px`;
  });
  svg.addEventListener("mouseleave", () => { hoverLine.setAttribute("visibility", "hidden"); tooltip.hidden = true; });

  // Zoom on the iterations selected by dragging, drawn as a shaded band while the mouse moves
  const selection = add("rect", {y: margin.top, height: plotHeight, class: "chart-selection", visibility: "hidden"});
  const readStep = (event) => {
    const box = svg.getBoundingClientRect();
    const mouseX = Math.min(Math.max((event.clientX - box.left) / box.width * width, margin.left), width - margin.right);
    return {mouseX, step: minimumStep + (mouseX - margin.left) / plotWidth * (maximumStep - minimumStep)};
  };
  svg.addEventListener("mousedown", (event) => {
    const start = readStep(event);
    event.preventDefault();
    const moveSelection = (moveEvent) => {
      const current = readStep(moveEvent);
      selection.setAttribute("x", Math.min(start.mouseX, current.mouseX));
      selection.setAttribute("width", Math.abs(current.mouseX - start.mouseX));
      selection.setAttribute("visibility", "visible");
    };
    window.addEventListener("mousemove", moveSelection);
    window.addEventListener("mouseup", (upEvent) => {
      window.removeEventListener("mousemove", moveSelection);
      selection.setAttribute("visibility", "hidden");
      const end = readStep(upEvent);
      if (Math.abs(end.mouseX - start.mouseX) < 6) return;
      const lowest = Math.min(start.step, end.step), highest = Math.max(start.step, end.step);
      const zoomedSeries = series.map((item) => {
        const kept = item.steps.map((step, index) => index).filter((index) => item.steps[index] >= lowest &&
          item.steps[index] <= highest);
        return {...item, steps: kept.map((index) => item.steps[index]), values: kept.map((index) => item.values[index])};
      });
      if (zoomedSeries.some((item) => item.steps.length)) {
        container.replaceWith(Panel.lineChart({...options, series: zoomedSeries, fullSeries: fullSeries || series}));
      }
    }, {once: true});
  });
  if (fullSeries) {
    svg.addEventListener("dblclick", () => container.replaceWith(Panel.lineChart({...options, series: fullSeries,
      fullSeries: null})));
  }
  const legend = visibleSeries.length > 1 ? Panel.element("div", {class: "chart-legend"}, visibleSeries.map((item, index) =>
    Panel.element("span", {}, [Panel.element("span", {class: "swatch",
      style: {background: item.colour || Panel.seriesColours[index % Panel.seriesColours.length]}}), item.name])))
    : null;
  const lastValues = visibleSeries.length === 1
    ? ` · last ${formatValue(visibleSeries[0].values[visibleSeries[0].values.length - 1])}` : "";
  const zoomNote = fullSeries ? " · zoomed, double-click to see every iteration" : "";
  container.append(...[Panel.element("div", {class: "chart-title", title}, [title,
    Panel.element("span", {class: "muted"}, [lastValues + zoomNote])]), svg, tooltip, legend].filter(Boolean));
  return container;
};

// Value of a curve shown in percent: the rates of the evaluations, never the losses
Panel.isPercentCurve = function (tag) {
  return /(Accuracy|Precision|Recall|F1|mAP|mAR|IoU|AUC|Agreement|Dice)/i.test(tag) && !/Loss/i.test(tag);
};

// Folder and file picker of the path fields: browse the readable folders, pick a file (of the given extensions) or
// the folder shown; resolves with the chosen path, null when cancelled
Panel.pickPath = async function ({start = "", mode = "file", extensions = ""} = {}) {
  let currentFolder = start;
  let chosen = null;
  const listing = Panel.element("div", {class: "picker-listing"});
  const pathInput = Panel.element("input", {type: "text", class: "picker-path", value: start});
  const shortcuts = Panel.element("div", {class: "picker-shortcuts"});
  const load = async (folder) => {
    try {
      const answer = await Panel.api("/api/panel/browse", {query: {path: folder, extensions}});
      currentFolder = answer.path;
      pathInput.value = answer.path;
      const rows = [];
      if (answer.parent) rows.push(Panel.element("div", {class: "picker-entry folder", onclick: () => load(answer.parent)},
        ["⬑ .."]));
      for (const entry of answer.folders) {
        rows.push(Panel.element("div", {class: "picker-entry folder", onclick: () => load(`${answer.path}/${entry.name}`),
          ondblclick: mode === "folder" ? () => { chosen = `${answer.path}/${entry.name}`; closeButton.click(); } : null,
        }, [`📁 ${entry.name}`]));
      }
      if (mode !== "folder") {
        for (const entry of answer.files) {
          rows.push(Panel.element("div", {class: "picker-entry file", onclick: (clickEvent) => {
            pathInput.value = `${answer.path}/${entry.name}`;
            for (const row of listing.querySelectorAll(".selected")) row.classList.remove("selected");
            clickEvent.currentTarget.classList.add("selected");
          }, ondblclick: () => { chosen = `${answer.path}/${entry.name}`; closeButton.click(); }},
          [`📄 ${entry.name}`, Panel.element("span", {class: "muted"}, [` ${Panel.format.bytes(entry.size)}`])]));
        }
      }
      if (answer.truncated) rows.push(Panel.element("div", {class: "muted"}, ["(folder truncated)"]));
      listing.replaceChildren(...rows);
    } catch (error) {
      listing.replaceChildren(Panel.errorBox(error));
    }
  };
  const roots = [...new Set([...(Panel.information?.readable_roots || []), ...(Panel.information?.experiments_roots || [])])];
  shortcuts.append(...roots.map((root) => Panel.element("button", {class: "small", onclick: () => load(root)},
    [root.split("/").slice(-2).join("/")])));
  pathInput.addEventListener("keydown", (event) => { if (event.key === "Enter") load(pathInput.value); });
  const closeButton = Panel.element("button", {hidden: true});
  const content = Panel.element("div", {class: "picker"}, [shortcuts, pathInput, listing, closeButton]);
  const result = Panel.modal({title: mode === "folder" ? "Choose a folder" : "Choose a file", content, wide: true,
    buttons: [{label: "Cancel", value: null},
      {label: mode === "folder" ? "Choose this folder" : "Choose", value: "choose", kind: "primary"}]});
  closeButton.addEventListener("click", () => content.closest(".modal")?.querySelector(".modal-footer button.primary")
    ?.click());
  await load(start ? start.replace(/\/[^/]*\.[a-z0-9]+$/i, "") : "");
  const value = await result;
  if (chosen) return chosen;
  return value === "choose" ? (pathInput.value || currentFolder) : null;
};

// Path field: a text input with a button opening the picker
Panel.pathInput = function ({value = "", mode = "file", extensions = "", placeholder = "", onChange = null}) {
  const input = Panel.element("input", {type: "text", value, placeholder, class: "path-field-input",
    onchange: () => onChange && onChange(input.value)});
  const button = Panel.element("button", {class: "small", type: "button", onclick: async () => {
    const path = await Panel.pickPath({start: input.value, mode, extensions});
    if (path) { input.value = path; input.dispatchEvent(new Event("change")); input.dispatchEvent(new Event("input")); }
  }}, ["Browse"]);
  const wrapper = Panel.element("div", {class: "path-field"}, [input, button]);
  wrapper.input = input;
  return wrapper;
};

// Kind of path an argument of a script takes, from its type and name
Panel.argumentPathMode = function (argument) {
  const name = argument.dest.toLowerCase();
  if (argument.type === "Path" || /(folder|path|root|directory|repository|file)/.test(name)) {
    return /(folder|root|directory|repository|roots)/.test(name) ? "folder" : "file";
  }
  return null;
};

// Form of the arguments of a script, built from its parser (argument_introspection.py): a checkbox for a flag, a
// choice list for an argument with choices, a path field with a picker for a path, a text field otherwise (several
// values separated by spaces); its values read by getValues() as the launch route expects them
Panel.argumentForm = function (parser, initialValues = {}, onChange = null) {
  const fields = {};
  const rows = [];
  for (const argument of parser.arguments) {
    const label = argument.option_strings.length ? argument.option_strings.join(" / ") : argument.dest;
    const initial = initialValues[argument.dest];
    let control;
    if (argument.kind === "store_true" || argument.kind === "store_false") {
      control = Panel.element("input", {type: "checkbox", checked: initial === true || initial === "true"});
      fields[argument.dest] = () => control.checked;
    } else if (argument.kind === "boolean_optional") {
      control = Panel.element("select", {}, ["default", "on", "off"].map((option) =>
        Panel.element("option", {value: option}, [option === "default" ? `default (${argument.default ? "on" : "off"})`
          : option])));
      if (initial === true || initial === "true") control.value = "on";
      if (initial === false || initial === "false") control.value = "off";
      fields[argument.dest] = () => control.value === "default" ? null : control.value === "on";
    } else if (argument.choices && !(argument.nargs === "+" || argument.nargs === "*")) {
      control = Panel.element("select", {}, [Panel.element("option", {value: ""},
        [`default (${argument.default ?? "none"})`]),
        ...argument.choices.map((choice) => Panel.element("option", {value: String(choice)}, [String(choice)]))]);
      if (initial !== undefined) control.value = String(initial);
      fields[argument.dest] = () => control.value;
    } else {
      const pathMode = Panel.argumentPathMode(argument);
      const placeholder = argument.default !== null && argument.default !== undefined
        ? `default: ${Array.isArray(argument.default) ? argument.default.join(" ") : argument.default}`
        : (argument.nargs === "+" || argument.nargs === "*" ? "values separated by spaces" : "");
      const initialText = Array.isArray(initial) ? initial.join(" ") : (initial ?? "");
      if (pathMode && !(argument.nargs === "+" || argument.nargs === "*")) {
        control = Panel.pathInput({value: initialText, mode: pathMode, placeholder,
          extensions: /configuration/.test(argument.dest) ? ".yaml,.yml" : ""});
        fields[argument.dest] = () => control.input.value;
      } else {
        control = Panel.element("input", {type: "text", value: initialText, placeholder});
        fields[argument.dest] = () => control.value;
      }
    }
    control.addEventListener?.("change", () => onChange && onChange());
    control.addEventListener?.("input", () => onChange && onChange());
    rows.push(Panel.element("div", {class: "form-row" + (argument.required ? " required" : "")}, [
      Panel.element("label", {}, [label, argument.required ? Panel.element("span", {class: "required-mark"}, [" *"]) : ""]),
      control, Panel.element("div", {class: "form-help"}, [argument.help])]));
  }
  const form = Panel.element("div", {class: "argument-form"}, rows);
  form.getValues = () => Object.fromEntries(Object.entries(fields).map(([dest, read]) => [dest, read()]));
  return form;
};

// Conversion of a console text to HTML: colours of the ANSI codes, links of the OSC 8 sequences (local files opened
// through the file route), and the progress lines rewritten in place (carriage returns) kept at their last state
Panel.ansiColours = {30: "#7f7f7f", 31: "#e03131", 32: "#2f9e44", 33: "#e8a700", 34: "#2a78d6", 35: "#ae3ec9",
  36: "#1098ad", 37: "inherit", 90: "#868e96", 91: "#ff6b6b", 92: "#51cf66", 93: "#fcc419", 94: "#4dabf7", 95: "#da77f2",
  96: "#3bc9db", 97: "inherit"};
Panel.escapeHtml = function (text) {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
};
Panel.consoleToHtml = function (text) {
  text = text.split("\n").map((line) => {
    const parts = line.split("\r");
    for (let index = parts.length - 1; index >= 0; index -= 1) if (parts[index]) return parts[index];
    return "";
  }).join("\n");
  let html = "", openSpans = 0, linkOpen = false;
  const pattern = /\x1b\[([0-9;]*)m|\x1b\]8;[^;]*;([^\x1b\x07]*)(?:\x1b\\|\x07)/g;
  let lastIndex = 0, match;
  while ((match = pattern.exec(text)) !== null) {
    html += Panel.escapeHtml(text.slice(lastIndex, match.index));
    lastIndex = pattern.lastIndex;
    if (match[1] !== undefined) {
      const codes = match[1] ? match[1].split(";").map(Number) : [0];
      for (const code of codes) {
        if (code === 0) { html += "</span>".repeat(openSpans); openSpans = 0; }
        else if (code === 1) { html += '<span style="font-weight:600">'; openSpans += 1; }
        else if (Panel.ansiColours[code]) { html += `<span style="color:${Panel.ansiColours[code]}">`; openSpans += 1; }
      }
    } else {
      if (linkOpen) { html += "</a>"; linkOpen = false; }
      const target = match[2];
      if (target) {
        const address = target.startsWith("file://") ? Panel.fileUrl(decodeURIComponent(target.slice(7))) : target;
        html += `<a href="${Panel.escapeHtml(address)}" target="_blank">`;
        linkOpen = true;
      }
    }
  }
  html += Panel.escapeHtml(text.slice(lastIndex)) + "</span>".repeat(openSpans) + (linkOpen ? "</a>" : "");
  return html;
};

// Live console of a job: its text read from the last offset every second and a half while it runs, kept scrolled to
// the end unless the user scrolled up, with its status and the buttons stopping it
Panel.jobConsole = function (jobIdentifier, {height = "60vh", onStatus = null} = {}) {
  let offset = null, rawText = "", status = null, stopped = false;
  const pre = Panel.element("pre", {class: "console", style: {height}});
  const header = Panel.element("div", {class: "console-header"});
  const container = Panel.element("div", {class: "job-console"}, [header, pre]);
  const drawHeader = (job) => {
    header.replaceChildren(Panel.statusBadge(job.status), Panel.element("strong", {}, [job.title]),
      Panel.element("span", {class: "muted"}, [` started ${Panel.format.date(job.started || job.created)}`,
        job.ended ? ` · ended ${Panel.format.date(job.ended)}` : "",
        job.return_code !== null && job.return_code !== undefined ? ` · exit code ${job.return_code}` : ""]),
      Panel.element("span", {class: "spacer"}),
      job.status === "running" ? Panel.element("button", {class: "small", onclick: async () => {
        await Panel.api("/api/jobs/stop", {body: {job: jobIdentifier, force: false}});
        Panel.toast("Interrupt sent: the job saves and stops.");
      }}, ["Stop (Ctrl+C)"]) : null,
      job.status === "running" ? Panel.element("button", {class: "small danger", onclick: async () => {
        if (await Panel.confirm("Terminate the job", "The job is terminated without saving. Continue?", "Terminate")) {
          await Panel.api("/api/jobs/stop", {body: {job: jobIdentifier, force: true}});
        }
      }}, ["Terminate"]) : null,
      Panel.element("a", {class: "button small", href: Panel.href("jobs", {job: jobIdentifier})}, ["Job page"]));
  };
  const poll = async () => {
    if (stopped || !document.body.contains(container) && offset !== null) { stopped = true; return; }
    try {
      const [job, chunk] = await Promise.all([Panel.api("/api/jobs/job", {query: {job: jobIdentifier}}),
        Panel.api("/api/jobs/console", {query: {job: jobIdentifier, offset}})]);
      if (chunk.text) {
        const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
        rawText = (rawText + chunk.text).slice(-600000);
        pre.innerHTML = Panel.consoleToHtml(rawText);
        if (atBottom) pre.scrollTop = pre.scrollHeight;
      }
      offset = chunk.next_offset;
      if (job.status !== status) { status = job.status; drawHeader(job); if (onStatus) onStatus(job); }
      if (!["running", "starting"].includes(job.status) && chunk.next_offset >= chunk.size) stopped = true;
    } catch (error) {
      header.replaceChildren(Panel.errorBox(error));
      stopped = true;
    }
    if (!stopped) setTimeout(poll, 1500);
  };
  poll();
  container.stop = () => { stopped = true; };
  return container;
};

// Dialog following a job just launched, its console live
Panel.showJob = function (job) {
  Panel.modal({title: job.title, content: Panel.jobConsole(job.job_identifier), wide: true,
    buttons: [{label: "Close (the job keeps running)", value: null}]});
};

// Launch of a script of the repository with the values of its form, its job followed in a dialog
Panel.launchTool = async function (module, values, {title = null, related = {}, confirmed = false} = {}) {
  try {
    const job = await Panel.api("/api/tools/launch", {body: {module, values, title, related, confirmed}});
    Panel.showJob(job);
    return job;
  } catch (error) {
    Panel.toast(error.message, "error");
    throw error;
  }
};

// Image gallery: thumbnails of image paths, a click opening the image enlarged with the previous and next ones
Panel.gallery = function (paths, {size = 180, captions = true} = {}) {
  const gallery = Panel.element("div", {class: "gallery", style: {"--thumbnail-size": `${size}px`}});
  paths.forEach((path, index) => {
    gallery.append(Panel.element("figure", {class: "thumbnail", onclick: () => Panel.showImage(paths, index)}, [
      Panel.element("img", {src: Panel.fileUrl(path), loading: "lazy", alt: path.split("/").pop()}),
      captions ? Panel.element("figcaption", {}, [path.split("/").pop()]) : null]));
  });
  return gallery;
};

// Enlarged view of an image of a list, the arrow keys moving to the previous and next ones
Panel.showImage = function (paths, startIndex) {
  let index = startIndex;
  const image = Panel.element("img", {class: "lightbox-image"});
  const caption = Panel.element("div", {class: "muted lightbox-caption"});
  const draw = () => {
    image.src = Panel.fileUrl(paths[index]);
    caption.replaceChildren(`${index + 1} / ${paths.length} · `,
      Panel.element("a", {href: Panel.fileUrl(paths[index]), target: "_blank"}, [paths[index]]));
  };
  const move = (step) => { index = (index + step + paths.length) % paths.length; draw(); };
  const onKey = (event) => {
    if (event.key === "ArrowRight") move(1);
    if (event.key === "ArrowLeft") move(-1);
  };
  document.addEventListener("keydown", onKey);
  draw();

  // Previous and next buttons inside the dialog, so that moving never closes it
  const navigation = Panel.element("div", {class: "row", style: {justifyContent: "center", marginTop: "8px"}}, [
    Panel.element("button", {class: "small", onclick: () => move(-1)}, ["Previous"]),
    Panel.element("button", {class: "small", onclick: () => move(1)}, ["Next"])]);
  Panel.modal({title: "Image", content: Panel.element("div", {class: "lightbox"}, [image, caption,
    paths.length > 1 ? navigation : null]), wide: true, buttons: [{label: "Close", value: null}]})
    .then(() => document.removeEventListener("keydown", onKey));
};

// Text of a file of the machine shown in a dialog (a report, a record, a configuration)
Panel.showTextFile = async function (path) {
  try {
    const answer = await Panel.api("/api/panel/text", {query: {path}});
    const text = path.endsWith(".json") ? (() => {
      try { return JSON.stringify(JSON.parse(answer.text), null, 2); } catch (error) { return answer.text; }
    })() : answer.text;
    Panel.modal({title: path.split("/").pop(), wide: true, content: Panel.element("div", {}, [
      Panel.element("div", {class: "muted"}, [path, answer.truncated ? " (end of the file)" : ""]),
      Panel.element("pre", {class: "console text-file", html: Panel.consoleToHtml(text)})])});
  } catch (error) {
    Panel.toast(error.message, "error");
  }
};

// Button running an asynchronous action, disabled while it runs and showing its error as a toast
Panel.actionButton = function (label, action, {kind = "", title = ""} = {}) {
  const button = Panel.element("button", {class: kind, title, onclick: async () => {
    button.disabled = true;
    try { await action(); } catch (error) { Panel.toast(error.message, "error"); } finally { button.disabled = false; }
  }}, [label]);
  return button;
};

// Loading placeholder of a part of a page
Panel.loading = function (text = "Loading…") {
  return Panel.element("div", {class: "loading muted"}, [text]);
};
