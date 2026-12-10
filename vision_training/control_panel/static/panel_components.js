/*
Components shared by the pages of the control panel: toasts, modal dialogs and confirmations, cards, empty states,
sortable tables, tabs, segmented choices, progress bars, status badges, copy buttons, the line chart of the curves
(smoothing, logarithmic axis, hover values), the searchable dropdown (Panel.combobox) with the runs, launch files and
checkpoints it suggests, the form built from the arguments of a script (Panel.argumentForm: required arguments first,
optional ones folded), the folder and file picker of the path fields, the live console of a job (its colours and links
kept), the image gallery with its enlarged view, and the launch of a script as a job followed in a dialog.
*/
"use strict";

// Short message in the corner with the icon of its kind, gone after a few seconds
Panel.toast = function (message, kind = "information") {
  const icons = {success: "circle-check", warning: "triangle-alert", error: "circle-alert", information: "info"};
  const toast = Panel.element("div", {class: `toast ${kind}`}, [Panel.icon(icons[kind] || "info"),
    Panel.element("div", {}, [message])]);
  document.getElementById("toast-layer").append(toast);
  setTimeout(() => { toast.classList.add("leaving"); setTimeout(() => toast.remove(), 300); }, 6000);
};

// Removals waiting for their undo delay, by key ('queue:<identifier>', 'job:<identifier>'), which the pages leave out of
// their lists until the removal runs or is undone
Panel.pendingUndoKeys = new Set();

// Action run after a delay with a toast offering to undo it meanwhile, instead of a confirmation dialog (the removals of
// the jobs page); the keys of the removed items pending until then. Resolves with true when the action ran, false
// when undone or failed (its error shown), calling onSettled either way so that the page draws its list again
Panel.undoableAction = function (message, action, {keys = [], seconds = 6, onSettled = null} = {}) {
  keys.forEach((key) => Panel.pendingUndoKeys.add(key));
  return new Promise((resolve) => {
    let settled = false;
    const settle = async (run) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      toast.classList.add("leaving");
      setTimeout(() => toast.remove(), 300);
      let ran = false;
      if (run) {
        try { await action(); ran = true; } catch (error) { Panel.toast(error.message, "error"); }
      }
      keys.forEach((key) => Panel.pendingUndoKeys.delete(key));
      if (onSettled) onSettled(ran);
      resolve(ran);
    };
    const toast = Panel.element("div", {class: "toast information undo-toast"}, [Panel.icon("info"),
      Panel.element("div", {}, [message]), Panel.element("button", {class: "small", onclick: () => settle(false)},
        [Panel.icon("undo-2"), "Undo"])]);
    document.getElementById("toast-layer").append(toast);
    const timer = setTimeout(() => settle(true), seconds * 1000);
  });
};

// Name of a script or setting read as words: 'evaluate_checkpoint' gives 'Evaluate Checkpoint'
Panel.humanizeName = function (name) {
  return name.replace(/[_-]+/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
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
        Panel.element("button", {class: "icon-button", onclick: () => close(null), title: "Close (Esc)"},
          [Panel.icon("x")])]),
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

// Card: a titled box with optional actions next to its title, an icon before it and a subtitle after it
Panel.card = function (title, children = [], actions = [], {icon = null, subtitle = null} = {}) {
  return Panel.element("section", {class: "card"}, [
    title ? Panel.element("div", {class: "card-header"}, [Panel.element("h2", {}, [icon ? Panel.icon(icon) : null,
      title, subtitle ? Panel.element("span", {class: "card-subtitle"}, [subtitle]) : null]),
      Panel.element("div", {class: "card-actions"}, actions)]) : null,
    Panel.element("div", {class: "card-body"}, children),
  ]);
};

// Empty state: an icon, what is missing and what to do, with optional buttons
Panel.emptyState = function (icon, title, text = "", actions = []) {
  return Panel.element("div", {class: "empty-state"}, [Panel.icon(icon, "huge"), Panel.element("strong", {}, [title]),
    text ? Panel.element("p", {}, [text]) : null, actions.length ? Panel.element("div", {class: "row"}, actions) : null]);
};

// Information line under a card title or at the top of a page: what the part is for, in one or two sentences
Panel.informationBox = function (text) {
  return Panel.element("div", {class: "information-box"}, [Panel.icon("info"), Panel.element("div", {}, [text])]);
};

// Button copying a text (or the text a function gives when pressed) to the clipboard
Panel.copyButton = function (text, {label = null, className = "small ghost"} = {}) {
  const button = Panel.element("button", {class: className, type: "button", title: "Copy to the clipboard",
    onclick: async (event) => {
      event.stopPropagation();
      const value = typeof text === "function" ? text() : text;
      try {
        await navigator.clipboard.writeText(value);
      } catch (error) {
        // Without a secure context (the panel reached by an address other than localhost), a hidden field copies it
        const field = Panel.element("textarea", {style: {position: "fixed", opacity: "0"}});
        field.value = value;
        document.body.append(field);
        field.select();
        document.execCommand("copy");
        field.remove();
      }
      button.replaceChildren(Panel.icon("check"), label ? "Copied" : null);
      setTimeout(() => button.replaceChildren(Panel.icon("copy"), label), 1500);
    }}, [Panel.icon("copy"), label]);
  return button;
};

// Segmented choice: a few exclusive options side by side, the chosen one marked; onChange(value) when one is pressed
Panel.segmented = function (options, value, onChange) {
  const control = Panel.element("div", {class: "segmented"});
  const draw = () => control.replaceChildren(...options.map((option) => Panel.element("button", {type: "button",
    class: option.value === value ? "active" : "", title: option.title || "", onclick: () => {
      value = option.value; draw(); onChange(value);
    }}, [option.icon ? Panel.icon(option.icon) : null, option.label])));
  draw();
  control.getValue = () => value;
  control.setValue = (newValue) => { value = newValue; draw(); };
  return control;
};

// Search field with its icon, calling onInput(text) as the user types
Panel.searchField = function (placeholder, onInput, {width = "320px"} = {}) {
  const input = Panel.element("input", {type: "search", placeholder, class: "table-filter", style: {width: "100%"},
    oninput: (event) => onInput(event.target.value)});
  const field = Panel.element("div", {class: "search-field", style: {width, maxWidth: "100%"}}, [Panel.icon("search"),
    input]);
  field.input = input;
  return field;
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
      class: (column.value ? "sortable" : "") + (sortColumn === index ? " sorted" : "") +
        (column.class ? " " + column.class : ""),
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
      : (rows.length ? Panel.emptyState("search", "No row matches the filter", "Clear or shorten the filter.")
        : (emptyText instanceof Node ? emptyText : Panel.emptyState("inbox", emptyText))));
    footer.hidden = !rows.length;
    footer.replaceChildren(`${shownRows.length} of ${rows.length} row${rows.length === 1 ? "" : "s"}`,
      shownRows.length > shownCount ? Panel.element("button", {class: "link-button", onclick: () => {
        shownCount += pageSize; draw();
      }}, [` · show ${Math.min(pageSize, shownRows.length - shownCount)} more`]) : "");
  };
  if (filterPlaceholder !== null) {
    wrapper.append(Panel.element("div", {class: "table-toolbar"}, [Panel.searchField(filterPlaceholder, (text) => {
      filterText = text; draw();
    })]));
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

// Colours of the series of the charts, the Night Owl accents
Panel.seriesColours = ["#82aaff", "#f78c6c", "#addb67", "#c792ea", "#7fdbca", "#ffcb8b", "#ef5350", "#21c7a8",
  "#ecc48d", "#5f7e97", "#ff5874", "#d6deeb"];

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
// Cursor shared by the charts of one group (the curves of a run, the charts of a comparison): 'move' and 'leave'
Panel.chartCursor = new EventTarget();
Panel.lineChart = function (options) {
  const {title, series, logarithmic = false, smoothing = 0, percent = false, height = 240, fullSeries = null,
    ignoreOutliers = false, syncGroup = null, hiddenNames = new Set(), markers = []} = options;
  const width = 560, margin = {left: 58, right: 12, top: 26, bottom: 30};
  const container = Panel.element("div", {class: "chart"});
  // Colours given before the series hidden from the legend are dropped, so that a series keeps its colour
  const visibleSeries = series.filter((item) => item.steps.length).map((item, index) => ({...item,
    colour: item.colour || Panel.seriesColours[index % Panel.seriesColours.length]}));
  const drawnSeries = visibleSeries.filter((item) => !hiddenNames.has(item.name));
  if (!drawnSeries.length) {
    container.append(Panel.element("div", {class: "chart-title"}, [title]),
      Panel.element("p", {class: "muted empty"}, ["No points yet."]));
    return container;
  }
  const transform = (value) => logarithmic ? Math.log10(Math.max(value, 1e-12)) : value;
  const smoothed = drawnSeries.map((item) => ({...item, shown: Panel.smoothValues(item.values, smoothing)}));
  const allSteps = smoothed.flatMap((item) => item.steps);
  const allValues = smoothed.flatMap((item) => item.shown.map(transform)).filter(Number.isFinite);
  let minimumStep = Math.min(...allSteps), maximumStep = Math.max(...allSteps);
  if (minimumStep === maximumStep) maximumStep = minimumStep + 1;
  let minimumValue = Math.min(...allValues), maximumValue = Math.max(...allValues);
  // Scale of the bulk of the points: the 2nd to 98th percentiles, the values outside drawn clipped at the plot edge
  let outliersClipped = false;
  if (ignoreOutliers && allValues.length >= 20) {
    const sorted = [...allValues].sort((first, second) => first - second);
    const lowest = sorted[Math.floor(sorted.length * 0.02)], highest = sorted[Math.ceil(sorted.length * 0.98) - 1];
    const spread = (highest - lowest) * 0.1;
    const robustMinimum = Math.max(minimumValue, lowest - spread), robustMaximum = Math.min(maximumValue, highest + spread);
    // Applied only when the outliers stretch the scale by a quarter or more, so that a plain curve keeps every point
    if (highest > lowest && maximumValue - minimumValue > 1.25 * (robustMaximum - robustMinimum)) {
      outliersClipped = true;
      minimumValue = robustMinimum;
      maximumValue = robustMaximum;
    }
  }
  if (minimumValue === maximumValue) { minimumValue -= 0.5; maximumValue += 0.5; }
  // Values never negative keep zero as their lower bound rather than a padding under it
  const padding = (maximumValue - minimumValue) * 0.05;
  minimumValue = minimumValue >= 0 && !logarithmic ? Math.max(0, minimumValue - padding) : minimumValue - padding;
  maximumValue += padding;
  // Rates never above 100 %: the padding stops at the top of the scale
  if (percent && !logarithmic && Math.max(...allValues) <= 1) maximumValue = Math.min(maximumValue, 1);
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
  // Step labels in thousands from ten thousand, with one decimal over a short range so that they differ
  const shortRange = maximumStep - minimumStep < 8;
  for (let tick = 0; tick <= 4; tick += 1) {
    const stepAtTick = minimumStep + (maximumStep - minimumStep) * tick / 4;
    add("text", {x: x(stepAtTick), y: height - 10, class: "chart-axis-label", "text-anchor": "middle"},
      Math.abs(stepAtTick) >= 1e4 ? `${(stepAtTick / 1000).toFixed(Math.abs(stepAtTick) >= 1e5 ? 0 : 1)}k`
        : shortRange ? stepAtTick.toFixed(1) : Math.round(stepAtTick));
  }

  // Vertical markers at given steps (a chosen threshold), their label at the top of the plot
  markers.filter((marker) => marker.step >= minimumStep && marker.step <= maximumStep).forEach((marker, index) => {
    add("line", {x1: x(marker.step), x2: x(marker.step), y1: margin.top, y2: margin.top + plotHeight,
      stroke: marker.colour, "stroke-width": 1.4, "stroke-dasharray": "4 3"});
    add("text", {x: Math.min(Math.max(x(marker.step), margin.left + 30), width - margin.right - 30),
      y: margin.top + 12 + index * 13, class: "chart-axis-label", "text-anchor": "middle", fill: marker.colour,
      style: `fill: ${marker.colour}`}, marker.label);
  });

  // One line per series, its points sampled down to the width of the chart and clipped to the plot
  Panel.chartCount = (Panel.chartCount || 0) + 1;
  const clipIdentifier = `chart-clip-${Panel.chartCount}`;
  const clipPath = add("clipPath", {id: clipIdentifier});
  const clipRectangle = document.createElementNS(svgNamespace, "rect");
  for (const [name, value] of Object.entries({x: margin.left, y: margin.top - 2, width: plotWidth, height: plotHeight + 4})) {
    clipRectangle.setAttribute(name, value);
  }
  clipPath.append(clipRectangle);
  const seriesGroups = new Map();
  smoothed.forEach((item) => {
    const colour = item.colour;
    const group = add("g", {"clip-path": `url(#${clipIdentifier})`, class: "chart-series"});
    seriesGroups.set(item.name, group);
    const addToGroup = (tag, attributes) => { const node = add(tag, attributes); group.append(node); return node; };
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
      addToGroup("polyline", {points: rawPoints.join(" "), fill: "none", stroke: colour, "stroke-width": 1, opacity: 0.25});
    }
    addToGroup("polyline", {points: points.join(" "), fill: "none", stroke: colour, "stroke-width": 1.6});
    if (item.steps.length <= 40) {
      item.steps.forEach((step, pointIndex) => addToGroup("circle", {cx: x(step), cy: y(item.shown[pointIndex]), r: 2.4,
        fill: colour}));
    }
  });

  // Hover line and tooltip with the value of every series at the nearest iteration
  const hoverLine = add("line", {y1: margin.top, y2: height - margin.bottom, class: "chart-hover", visibility: "hidden"});
  const hoverDots = smoothed.map((item) => add("circle", {r: 3.2, fill: item.colour, stroke: "#011627", "stroke-width": 1.2,
    visibility: "hidden"}));
  const tooltip = Panel.element("div", {class: "chart-tooltip", hidden: true});
  const nearestIndex = (item, step) => {
    let nearest = 0;
    for (let pointIndex = 0; pointIndex < item.steps.length; pointIndex += 1) {
      if (Math.abs(item.steps[pointIndex] - step) < Math.abs(item.steps[nearest] - step)) nearest = pointIndex;
    }
    return nearest;
  };
  // Cursor at an iteration: the hover line and a dot on each series, returning the nearest point of each series
  const showCursor = (step) => {
    const lineX = x(Math.min(Math.max(step, minimumStep), maximumStep));
    hoverLine.setAttribute("x1", lineX);
    hoverLine.setAttribute("x2", lineX);
    hoverLine.setAttribute("visibility", "visible");
    return smoothed.map((item, index) => {
      const nearest = nearestIndex(item, step);
      const value = item.shown[nearest];
      const dotY = y(value);
      const inside = Number.isFinite(dotY) && dotY >= margin.top - 2 && dotY <= margin.top + plotHeight + 2;
      hoverDots[index].setAttribute("cx", x(item.steps[nearest]));
      hoverDots[index].setAttribute("cy", inside ? dotY : 0);
      hoverDots[index].setAttribute("visibility", inside ? "visible" : "hidden");
      return {item, value, step: item.steps[nearest]};
    });
  };
  const hideCursor = () => {
    hoverLine.setAttribute("visibility", "hidden");
    hoverDots.forEach((dot) => dot.setAttribute("visibility", "hidden"));
    tooltip.hidden = true;
  };
  svg.addEventListener("mousemove", (event) => {
    const box = svg.getBoundingClientRect();
    const mouseX = (event.clientX - box.left) / box.width * width;
    const step = minimumStep + (mouseX - margin.left) / plotWidth * (maximumStep - minimumStep);
    // The values listed from the highest, at most eight, the others counted
    const points = showCursor(step).sort((first, second) => second.value - first.value);
    const lines = points.slice(0, 8).map(({item, value, step: pointStep}) => Panel.element("div", {}, [
      Panel.element("span", {class: "swatch", style: {background: item.colour}}),
      `${item.name}: ${formatValue(value)} @ ${Panel.format.integer(pointStep)}`]));
    if (points.length > 8) lines.push(Panel.element("div", {class: "muted"}, [`+ ${points.length - 8} more`]));
    tooltip.replaceChildren(...lines);
    tooltip.hidden = false;
    tooltip.style.left = `${Math.min(event.clientX - box.left + 12, box.width - 220)}px`;
    tooltip.style.top = `${event.clientY - box.top + 12}px`;
    if (syncGroup) Panel.chartCursor.dispatchEvent(new CustomEvent("move", {detail: {group: syncGroup, step, source: svg}}));
  });
  svg.addEventListener("mouseleave", () => {
    hideCursor();
    if (syncGroup) Panel.chartCursor.dispatchEvent(new CustomEvent("leave", {detail: {group: syncGroup, source: svg}}));
  });
  // The cursor of another chart of the group drawn here, the listeners dropped once the chart left the page
  if (syncGroup) {
    const onMove = (event) => {
      if (!svg.isConnected && container.dataset.drawn === "true") { Panel.chartCursor.removeEventListener("move", onMove); return; }
      if (event.detail.group === syncGroup && event.detail.source !== svg) showCursor(event.detail.step);
    };
    const onLeave = (event) => {
      if (!svg.isConnected && container.dataset.drawn === "true") { Panel.chartCursor.removeEventListener("leave", onLeave); return; }
      if (event.detail.group === syncGroup && event.detail.source !== svg) hideCursor();
    };
    Panel.chartCursor.addEventListener("move", onMove);
    Panel.chartCursor.addEventListener("leave", onLeave);
    requestAnimationFrame(() => { container.dataset.drawn = "true"; });
  }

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
  const legend = visibleSeries.length > 1 ? Panel.element("div", {class: "chart-legend"}, visibleSeries.map((item) =>
    Panel.element("button", {class: "legend-entry" + (hiddenNames.has(item.name) ? " hidden-series" : ""),
      title: hiddenNames.has(item.name) ? "Show this series" : "Hide this series",
      onclick: () => {
        const hidden = new Set(hiddenNames);
        if (hidden.has(item.name)) hidden.delete(item.name);
        else if (visibleSeries.length - hidden.size > 1) hidden.add(item.name);
        container.replaceWith(Panel.lineChart({...options, hiddenNames: hidden}));
      },
      onmouseenter: () => { svg.classList.add("highlighting"); seriesGroups.get(item.name)?.classList.add("highlighted"); },
      onmouseleave: () => { svg.classList.remove("highlighting"); seriesGroups.get(item.name)?.classList.remove("highlighted"); },
    }, [Panel.element("span", {class: "swatch", style: {background: item.colour}}), item.name]))) : null;
  const lastValues = drawnSeries.length === 1
    ? ` · last ${formatValue(drawnSeries[0].values[drawnSeries[0].values.length - 1])}` : "";
  const zoomNote = fullSeries ? " · zoomed, double-click to see every iteration" : "";
  const outlierNote = outliersClipped ? " · outliers clipped" : "";
  container.append(...[Panel.element("div", {class: "chart-title", title}, [title,
    Panel.element("span", {class: "muted"}, [lastValues + zoomNote + outlierNote])]), svg, tooltip, legend].filter(Boolean));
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
        [Panel.icon("arrow-up"), ".."]));
      for (const entry of answer.folders) {
        rows.push(Panel.element("div", {class: "picker-entry folder", onclick: () => load(`${answer.path}/${entry.name}`),
          ondblclick: mode === "folder" ? () => { chosen = `${answer.path}/${entry.name}`; closeButton.click(); } : null,
        }, [Panel.icon("folder"), entry.name]));
      }
      if (mode !== "folder") {
        for (const entry of answer.files) {
          rows.push(Panel.element("div", {class: "picker-entry file", onclick: (clickEvent) => {
            pathInput.value = `${answer.path}/${entry.name}`;
            for (const row of listing.querySelectorAll(".selected")) row.classList.remove("selected");
            clickEvent.currentTarget.classList.add("selected");
          }, ondblclick: () => { chosen = `${answer.path}/${entry.name}`; closeButton.click(); }},
          [Panel.icon("file"), entry.name, Panel.element("span", {class: "muted"}, [Panel.format.bytes(entry.size)])]));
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

// Searchable dropdown: a text field whose choices ({value, label, detail, group}) open in a list under it, filtered
// by the typed words, moved through with the arrow keys and chosen with Enter or a click; a typed value outside the
// choices is kept (a path, a value the comment does not name). 'options' is a list, or an async function giving it,
// read when the list first opens. The field is 'wrapper.input', so that the pages listen to it as to a text field.
Panel.combobox = function ({value = "", options = [], placeholder = "", monospace = false, emptyText = "No choice"}) {
  let choices = Array.isArray(options) ? options : null;
  let list = null, shown = [], highlighted = -1;
  const input = Panel.element("input", {type: "text", value, placeholder, autocomplete: "off", spellcheck: "false",
    style: monospace ? {fontFamily: "var(--mono)", fontSize: "12.5px"} : null});
  const chevron = Panel.element("button", {type: "button", class: "icon-button combobox-chevron", tabindex: "-1",
    title: "Show the choices"}, [Panel.icon("chevrons-up-down")]);
  const field = Panel.element("div", {class: "combobox-field"}, [input, chevron]);
  const wrapper = Panel.element("div", {class: "combobox"}, [field]);
  const place = () => {
    if (!list) return;
    const box = field.getBoundingClientRect();
    list.style.left = `${box.left}px`;
    list.style.width = `${Math.max(box.width, 320)}px`;
    const below = window.innerHeight - box.bottom;
    if (below < 240 && box.top > below) { list.style.top = ""; list.style.bottom = `${window.innerHeight - box.top + 4}px`; }
    else { list.style.bottom = ""; list.style.top = `${box.bottom + 4}px`; }
  };
  const close = () => {
    if (list) list.remove();
    list = null;
    window.removeEventListener("scroll", place, true);
  };
  const choose = (option) => {
    input.value = option.value;
    close();
    input.dispatchEvent(new Event("input", {bubbles: true}));
    input.dispatchEvent(new Event("change", {bubbles: true}));
  };
  const highlight = (index) => {
    highlighted = Math.max(0, Math.min(shown.length - 1, index));
    list?.querySelectorAll(".combobox-option").forEach((element, optionIndex) =>
      element.classList.toggle("highlighted", optionIndex === highlighted));
    list?.querySelectorAll(".combobox-option")[highlighted]?.scrollIntoView({block: "nearest"});
  };
  const draw = (filterText) => {
    if (!list) return;
    if (choices === null) {
      list.replaceChildren(Panel.element("div", {class: "loading"}, [Panel.icon("loader-circle", "spinning"),
        "Reading the choices…"]));
      return;
    }
    const words = filterText.toLowerCase().split(/\s+/).filter(Boolean);
    shown = choices.filter((option) => words.every((word) => (`${option.label ?? option.value} ${option.value} ` +
      `${option.detail || ""}`).toLowerCase().includes(word))).slice(0, 300);
    const elements = [];
    let lastGroup = null;
    shown.forEach((option, index) => {
      if (option.group && option.group !== lastGroup) {
        elements.push(Panel.element("div", {class: "combobox-group"}, [option.group]));
        lastGroup = option.group;
      }
      elements.push(Panel.element("div", {class: "combobox-option" + (option.value === input.value ? " selected" : ""),
        title: option.value, onmousedown: (event) => { event.preventDefault(); choose(option); },
        onmousemove: () => { if (highlighted !== index) highlight(index); }}, [
        Panel.element("span", {class: "option-label"}, [Panel.markWords(String(option.label ?? option.value), words)]),
        option.detail ? Panel.element("span", {class: "option-detail"}, [Panel.markWords(option.detail, words)]) : null]));
    });
    list.replaceChildren(...(elements.length ? elements : [Panel.element("div", {class: "combobox-empty"},
      [choices.length ? "No choice matches: the typed value is kept." : emptyText])]));
    highlighted = -1;
    if (words.length && shown.length) highlight(0);
  };
  const open = async (filterText) => {
    if (!list) {
      list = Panel.element("div", {class: "combobox-list"});
      document.body.append(list);
      place();
      window.addEventListener("scroll", place, true);
    }
    draw(filterText);
    if (choices === null) {
      try { choices = await options(); } catch (error) { choices = []; }
      draw(filterText);
    }
  };
  input.addEventListener("focus", () => open(""));
  input.addEventListener("click", () => { if (!list) open(""); });
  input.addEventListener("input", (event) => { if (event.isTrusted) open(input.value); });
  input.addEventListener("blur", () => setTimeout(close, 120));
  input.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown") { event.preventDefault(); if (!list) open(""); else highlight(highlighted + 1); }
    else if (event.key === "ArrowUp" && list) { event.preventDefault(); highlight(highlighted - 1); }
    else if (event.key === "Enter" && list && highlighted >= 0 && shown[highlighted]) {
      event.preventDefault(); choose(shown[highlighted]);
    } else if (event.key === "Escape" && list) { event.stopPropagation(); close(); }
  });
  chevron.addEventListener("mousedown", (event) => {
    event.preventDefault();
    if (list) close(); else { input.focus(); open(""); }
  });
  wrapper.input = input;
  wrapper.setOptions = (newOptions) => { choices = newOptions; if (list) draw(""); };
  return wrapper;
};

// Choices offered by the dropdowns, read once per opening of the panel page: the runs of the experiments folders and
// the launch files, newest activity first
Panel.suggestionRequests = {};
Panel.suggestRuns = function () {
  Panel.suggestionRequests.runs ||= Panel.api("/api/runs/list").then((answer) => answer.runs.map((run) => ({
    value: run.run_folder, group: run.task.replace(/_/g, " "), detail: run.run_name,
    label: `${[run.experiments_root.split("/").pop(), run.group].filter(Boolean).join(" / ")} · ` +
      `${run.last_checkpoint === null ? "no checkpoint" : `checkpoint ${Panel.format.integer(run.last_checkpoint)}`}`,
  }))).catch((error) => { delete Panel.suggestionRequests.runs; throw error; });
  return Panel.suggestionRequests.runs;
};
Panel.suggestConfigurations = function () {
  Panel.suggestionRequests.configurations ||= Panel.api("/api/configurations/list").then((answer) => answer.files
    .map((file) => ({value: file.path, label: file.name, group: file.task.replace(/_/g, " "),
      detail: file.folder.replace("vision_training/configurations/", "")})))
    .catch((error) => { delete Panel.suggestionRequests.configurations; throw error; });
  return Panel.suggestionRequests.configurations;
};

// Run folders a part of a model starts from: the shared pretrained models of pretrained_models/manifest.json, then the
// runs of the experiments folders
Panel.suggestPretrainedSources = async function () {
  const sharedModels = await fetch(Panel.fileUrl(`${Panel.information.repository_root}/pretrained_models/manifest.json`))
    .then((response) => response.ok ? response.json() : {models: {}}).catch(() => ({models: {}}));
  const shared = Object.entries(sharedModels.models || {}).map(([name, model]) => ({value: `pretrained_models/${name}`,
    label: name, group: "shared pretrained models",
    detail: `${model.task.replace(/_/g, " ")} · iteration ${Panel.format.integer(model.iteration)}`}));
  return [...shared, ...await Panel.suggestRuns()];
};

// Checkpoints of a run as dropdown choices, the last one first
Panel.suggestCheckpoints = async function (runFolder) {
  if (!runFolder) return [];
  const answer = await Panel.api("/api/inference/run_options", {query: {run: runFolder}});
  return answer.checkpoints.slice().reverse().map((checkpoint, index) => ({value: String(checkpoint.iteration),
    label: `Iteration ${Panel.format.integer(checkpoint.iteration)}${index === 0 ? " (last)" : ""}`,
    detail: `${Panel.format.megabytes(checkpoint.megabytes)} · saved ${Panel.format.ago(checkpoint.modified)}`}));
};

// Path field: a text input with a button opening the picker; with 'suggestions' ("runs" or "configurations") the field
// is a dropdown of the known runs or launch files, any other path still typed or browsed
Panel.pathInput = function ({value = "", mode = "file", extensions = "", placeholder = "", onChange = null,
                             suggestions = null}) {
  const suggestionSource = {runs: Panel.suggestRuns, configurations: Panel.suggestConfigurations,
    pretrained: Panel.suggestPretrainedSources}[suggestions];
  const combobox = suggestionSource ? Panel.combobox({value, placeholder: placeholder ||
    (suggestions === "configurations" ? "Choose a launch file or type its path" : "Choose a run or type its folder"),
    options: suggestionSource, monospace: true}) : null;
  const input = combobox ? combobox.input : Panel.element("input", {type: "text", value, placeholder,
    class: "path-field-input"});
  input.addEventListener("change", () => onChange && onChange(input.value));
  const button = Panel.element("button", {class: "small", type: "button", title: "Browse the folders of the machine",
    onclick: async () => {
      const path = await Panel.pickPath({start: input.value, mode, extensions});
      if (path) { input.value = path; input.dispatchEvent(new Event("change")); input.dispatchEvent(new Event("input")); }
    }}, [Panel.icon("folder-open"), "Browse"]);
  const wrapper = Panel.element("div", {class: "path-field"}, [combobox || input, button]);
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
// choice list for an argument with choices, a path field with a picker for a path (a dropdown of the runs for a run
// folder, of the launch files for a configuration), a dropdown of the checkpoints of the chosen run for an iteration,
// a text field otherwise (several values separated by spaces). The required arguments and those given come first, the
// other optional ones are folded under them; its values are read by getValues() as the launch route expects them.
Panel.argumentForm = function (parser, initialValues = {}, onChange = null) {
  const fields = {};
  const requiredRows = [];
  const optionalRows = [];
  const checkpointFields = [];
  let runField = null;
  for (const argument of parser.arguments) {
    const flag = argument.option_strings.length ? argument.option_strings.join(" / ") : argument.dest;
    const initial = initialValues[argument.dest];

    // The choices of the parser, or those its metavar names ('{True,False}' of an optional boolean)
    const metavarChoices = /^\{(.+)\}$/.exec(argument.metavar || "");
    const choices = argument.choices || (metavarChoices ? metavarChoices[1].split(",") : null);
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
    } else if (choices && !(argument.nargs === "+" || argument.nargs === "*")) {
      control = Panel.element("select", {}, [Panel.element("option", {value: ""},
        [`default (${argument.default ?? "see the help"})`]),
        ...choices.map((choice) => Panel.element("option", {value: String(choice)}, [String(choice)]))]);
      if (initial !== undefined) control.value = String(initial);
      fields[argument.dest] = () => control.value;
    } else {
      const pathMode = Panel.argumentPathMode(argument);
      const placeholder = argument.default !== null && argument.default !== undefined
        ? `default: ${Array.isArray(argument.default) ? argument.default.join(" ") : argument.default}`
        : (argument.nargs === "+" || argument.nargs === "*" ? "values separated by spaces" : "");
      const initialText = Array.isArray(initial) ? initial.join(" ") : (initial ?? "");
      const isRunFolder = /(experiment_folder|run_folder|^run$|teacher)/.test(argument.dest);
      const isConfiguration = /configuration/.test(argument.dest);
      if (pathMode && !(argument.nargs === "+" || argument.nargs === "*")) {
        control = Panel.pathInput({value: initialText, mode: pathMode, placeholder,
          extensions: isConfiguration ? ".yaml,.yml" : "",
          suggestions: isRunFolder && pathMode === "folder" ? "runs" : (isConfiguration ? "configurations" : null)});
        fields[argument.dest] = () => control.input.value;
        if (isRunFolder && pathMode === "folder" && !runField) runField = control.input;
      } else if (/^(iteration|iterations|checkpoint_iteration)$/.test(argument.dest) &&
        !(argument.nargs === "+" || argument.nargs === "*")) {
        const offersAll = /\ball\b/.test(argument.help || "");
        control = Panel.combobox({value: initialText, placeholder: placeholder || "Choose a checkpoint",
          options: async () => [...(offersAll ? [{value: "all", label: "All checkpoints",
            detail: "Every checkpoint, from the last saved one"}] : []), ...await Panel.suggestCheckpoints(
            runField?.value)], emptyText: "Choose the run first"});
        checkpointFields.push(control);
        fields[argument.dest] = () => control.input.value;
      } else {
        control = Panel.element("input", {type: "text", value: initialText, placeholder});
        fields[argument.dest] = () => control.value;
      }
    }
    control.addEventListener?.("change", () => onChange && onChange());
    control.addEventListener?.("input", () => onChange && onChange());
    const row = Panel.element("div", {class: "form-row" + (argument.required ? " required" : "")}, [
      Panel.element("label", {}, [Panel.humanizeName(argument.dest),
        argument.required ? Panel.element("span", {class: "required-mark", title: "Required"}, [" *"]) : "",
        Panel.element("span", {class: "flag"}, [flag])]),
      control, argument.help ? Panel.element("div", {class: "form-help"}, [argument.help]) : null]);
    (argument.required || initial !== undefined ? requiredRows : optionalRows).push(row);
  }

  // The checkpoints offered again for the run chosen
  if (runField) {
    runField.addEventListener("change", () => checkpointFields.forEach((field) => field.setOptions(null)));
    checkpointFields.forEach((field) => field.setOptions(null));
  }
  const optionalGroup = optionalRows.length ? Panel.element("details", {class: "argument-group",
    open: !requiredRows.length}, [Panel.element("summary", {}, [Panel.icon("sliders-horizontal"),
    `Optional settings (${optionalRows.length})`, Panel.element("span", {class: "muted", style: {fontWeight: 400}},
      [" · their defaults are used when left empty"])]), Panel.element("div", {class: "argument-form"}, optionalRows)])
    : null;
  const form = Panel.element("div", {}, [requiredRows.length ? Panel.element("div", {class: "argument-form"},
    requiredRows) : null, optionalGroup]);
  form.getValues = () => Object.fromEntries(Object.entries(fields).map(([dest, read]) => [dest, read()]));
  return form;
};

// Conversion of a console text to HTML: colours of the ANSI codes, links of the OSC 8 sequences (local files opened
// through the file route), and the progress lines rewritten in place (carriage returns) kept at their last state
Panel.ansiColours = {30: "#5f7e97", 31: "#ef5350", 32: "#addb67", 33: "#ecc48d", 34: "#82aaff", 35: "#c792ea",
  36: "#7fdbca", 37: "inherit", 90: "#637777", 91: "#ff5874", 92: "#c5e478", 93: "#ffcb8b", 94: "#a5c2ff", 95: "#d6a7f0",
  96: "#9ee8da", 97: "inherit"};
Panel.escapeHtml = function (text) {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
};

// Colour of an index of the 256-colour palette of the extended ANSI codes (38;5;n, 48;5;n), written by the rich
// panels and reports under a 256-colour terminal: the 16 colours of the panel theme, the 6 x 6 x 6 cube, the greys
Panel.paletteColour = function (index) {
  if (index < 8) return Panel.ansiColours[30 + index];
  if (index < 16) return Panel.ansiColours[90 + index - 8];
  if (index < 232) {
    const levels = [0, 95, 135, 175, 215, 255];
    const cubeIndex = index - 16;
    return `rgb(${levels[Math.floor(cubeIndex / 36)]},${levels[Math.floor(cubeIndex / 6) % 6]},${levels[cubeIndex % 6]})`;
  }
  const grey = 8 + 10 * (index - 232);
  return `rgb(${grey},${grey},${grey})`;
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
      for (let index = 0; index < codes.length; index += 1) {
        const code = codes[index];
        if (code === 0) { html += "</span>".repeat(openSpans); openSpans = 0; }
        else if (code === 1) { html += '<span style="font-weight:600">'; openSpans += 1; }
        // Extended text (38) or background (48) colour of the rich reports: 2;r;g;b in true colour, 5;n in 256
        // colours, its numbers read as part of it rather than as codes of their own (a 0 is not a reset there)
        else if ((code === 38 || code === 48) && (codes[index + 1] === 2 || codes[index + 1] === 5)) {
          const trueColour = codes[index + 1] === 2;
          const colour = trueColour ? `rgb(${codes[index + 2]},${codes[index + 3]},${codes[index + 4]})`
            : Panel.paletteColour(codes[index + 2]);
          html += `<span style="${code === 38 ? "color" : "background-color"}:${colour}">`;
          openSpans += 1;
          index += trueColour ? 4 : 2;
        }
        else if (Panel.ansiColours[code]) { html += `<span style="color:${Panel.ansiColours[code]}">`; openSpans += 1; }
        // Standard background colours (40 to 47, 100 to 107) of a 16-colour terminal, the white ones left to the theme
        else if (Panel.ansiColours[code - 10] && code !== 47 && code !== 107) {
          html += `<span style="background-color:${Panel.ansiColours[code - 10]}">`;
          openSpans += 1;
        }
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
  let offset = null, rawText = "", status = null, stopped = false, title = jobIdentifier;
  let following = true, newLineCount = 0, searchText = "", matchRanges = [], matchIndex = -1, errorRanges = [];
  const pre = Panel.element("pre", {class: "console", style: {height}});
  const header = Panel.element("div", {class: "console-header"});

  // Toolbar: search with its count, the error lines, following and download
  const matchCount = Panel.element("span", {class: "muted console-count"});
  const errorButton = Panel.element("button", {class: "small console-error-button", hidden: true,
    title: "Scroll to the first error line (traceback, exception, CUDA error)", onclick: () => {
      if (errorRanges.length) { following = false; drawFollow(); Panel.scrollConsoleToRange(pre, errorRanges[0]); }
    }}, []);
  const followButton = Panel.element("button", {class: "small", title: "Keep the end of the log in view as lines " +
    "arrive; scrolling up pauses it", onclick: () => {
      following = !following;
      if (following) { newLineCount = 0; pre.scrollTop = pre.scrollHeight; }
      drawFollow();
    }});
  const drawFollow = () => {
    followButton.classList.toggle("active", following);
    followButton.replaceChildren(Panel.icon(following ? "arrow-down-to-line" : "pause"), following ? "Following"
      : newLineCount ? `${Panel.format.integer(newLineCount)} new line${newLineCount === 1 ? "" : "s"}` : "Paused");
  };
  const moveMatch = (step) => {
    if (!matchRanges.length) return;
    matchIndex = (matchIndex + step + matchRanges.length) % matchRanges.length;
    following = false;
    drawFollow();
    drawHighlights();
    Panel.scrollConsoleToRange(pre, matchRanges[matchIndex]);
  };
  const search = Panel.searchField("Search the log", (text) => {
    searchText = text;
    matchIndex = -1;
    drawHighlights();
    if (matchRanges.length) moveMatch(1);
  }, {width: "240px"});
  search.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") { event.preventDefault(); moveMatch(event.shiftKey ? -1 : 1); }
  });
  const toolbar = Panel.element("div", {class: "console-toolbar"}, [search,
    Panel.element("button", {class: "small icon-only", title: "Previous match (Shift Enter)", onclick: () => moveMatch(-1)},
      [Panel.icon("chevron-up")]),
    Panel.element("button", {class: "small icon-only", title: "Next match (Enter)", onclick: () => moveMatch(1)},
      [Panel.icon("chevron-down")]), matchCount, Panel.element("span", {class: "spacer"}), errorButton, followButton,
    Panel.element("button", {class: "small", title: "Download the log as a text file", onclick: () => {
      const link = Panel.element("a", {href: URL.createObjectURL(new Blob([Panel.consolePlainText(rawText)],
        {type: "text/plain"})), download: `${title.replace(/[^\w.-]+/g, "_")}.log`});
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    }}, [Panel.icon("download"), "Download"])]);
  const container = Panel.element("div", {class: "job-console"}, [header, toolbar, pre]);

  // Marks of the matches and error lines, computed again after each new chunk since the console HTML is rewritten
  const drawHighlights = () => {
    errorRanges = Panel.findConsoleRanges(pre, Panel.consoleErrorPattern, true);
    matchRanges = searchText ? Panel.findConsoleRanges(pre, new RegExp(searchText.replace(/[.*+?^${}()|[\]\\]/g,
      "\\$&"), "gi"), false) : [];
    if (matchIndex >= matchRanges.length) matchIndex = matchRanges.length - 1;
    if (window.CSS && CSS.highlights) {
      CSS.highlights.set("console-error", new Highlight(...errorRanges));
      CSS.highlights.set("console-match", new Highlight(...matchRanges));
      CSS.highlights.set("console-current", new Highlight(...(matchIndex >= 0 ? [matchRanges[matchIndex]] : [])));
    }
    matchCount.textContent = searchText ? (matchRanges.length ? `${matchIndex + 1} / ${matchRanges.length}`
      : "no match") : "";
    errorButton.hidden = !errorRanges.length;
    errorButton.replaceChildren(Panel.icon("circle-alert"), `${errorRanges.length} error line` +
      `${errorRanges.length === 1 ? "" : "s"}`);
  };
  pre.addEventListener("scroll", () => {
    const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
    if (atBottom && !following) { following = true; newLineCount = 0; drawFollow(); }
    else if (!atBottom && following && pre.dataset.autoScrolling !== "true") { following = false; drawFollow(); }
  });
  drawFollow();
  const drawHeader = (job) => {
    title = job.title;
    header.replaceChildren(Panel.statusBadge(job.status), Panel.element("strong", {}, [job.title]),
      Panel.element("span", {class: "muted"}, [` started ${Panel.format.date(job.started || job.created)}`,
        job.ended ? ` · ended ${Panel.format.date(job.ended)}` : "",
        job.return_code !== null && job.return_code !== undefined ? ` · exit code ${job.return_code}` : ""]),
      Panel.element("span", {class: "spacer"}),
      job.status === "running" ? Panel.element("button", {class: "small", title: "Send Ctrl+C: a training saves a " +
        "checkpoint, then stops", onclick: async () => {
        await Panel.api("/api/jobs/stop", {body: {job: jobIdentifier, force: false}});
        Panel.toast("Interrupt sent: the job saves and stops.");
      }}, [Panel.icon("circle-stop"), "Stop"]) : null,
      job.status === "running" ? Panel.element("button", {class: "small danger", onclick: async () => {
        if (await Panel.confirm("Terminate the job", "The job is terminated without saving. Continue?", "Terminate")) {
          await Panel.api("/api/jobs/stop", {body: {job: jobIdentifier, force: true}});
        }
      }}, [Panel.icon("x"), "Terminate"]) : null,
      Panel.copyButton(() => pre.textContent, {label: "Copy", className: "small"}),
      Panel.element("a", {class: "button small", href: Panel.href("jobs", {job: jobIdentifier})},
        [Panel.icon("external-link"), "Job page"]));
  };
  const poll = async () => {
    if (stopped || !document.body.contains(container) && offset !== null) { stopped = true; return; }
    try {
      const [job, chunk] = await Promise.all([Panel.api("/api/jobs/job", {query: {job: jobIdentifier}}),
        Panel.api("/api/jobs/console", {query: {job: jobIdentifier, offset}})]);
      if (chunk.text) {
        const firstChunk = offset === null;
        rawText = (rawText + chunk.text).slice(-600000);
        const previousScroll = pre.scrollTop;
        pre.innerHTML = Panel.consoleToHtml(rawText);
        if (following) {
          pre.dataset.autoScrolling = "true";
          pre.scrollTop = pre.scrollHeight;
          requestAnimationFrame(() => { pre.dataset.autoScrolling = "false"; });
        } else {
          pre.scrollTop = previousScroll;
          if (!firstChunk) newLineCount += (chunk.text.match(/\n/g) || []).length;
          drawFollow();
        }
        drawHighlights();
        // A job that ended in error opens at its first error line
        if (firstChunk && ["failed", "lost"].includes(job.status) && errorRanges.length) {
          following = false;
          drawFollow();
          Panel.scrollConsoleToRange(pre, errorRanges[0]);
        }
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

// Lines of a console marked as errors: tracebacks, exception lines, CUDA errors, memory exhaustion and kills, never the
// metric names holding the word "Error" (a mean absolute error column)
Panel.consoleErrorPattern = new RegExp("^.*(Traceback \\(most recent call last\\)|^[ \\t\\-*>|]*[\\w.]*(Error|Exception)(:|$)|" +
  "CUDA error|out of memory|Segmentation fault|core dumped|^Killed$).*$", "gm");

// Text of a console without its ANSI codes and progress rewrites, as downloaded
Panel.consolePlainText = function (text) {
  const element = Panel.element("div", {html: Panel.consoleToHtml(text)});
  return element.textContent;
};

// Ranges of the text of a console matching a pattern, built over its text nodes so that the marks cross the colour
// spans; at most 2000 ranges so that a search of one letter stays fast
Panel.findConsoleRanges = function (pre, pattern, wholeLines) {
  const nodes = [], starts = [];
  let length = 0;
  const walker = document.createTreeWalker(pre, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) { nodes.push(walker.currentNode); starts.push(length); length += walker.currentNode.length; }
  const text = nodes.map((node) => node.data).join("");
  const locate = (position) => {
    let low = 0, high = nodes.length - 1;
    while (low < high) { const middle = (low + high + 1) >> 1; if (starts[middle] <= position) low = middle; else high = middle - 1; }
    return [nodes[low], Math.min(position - starts[low], nodes[low].length)];
  };
  const ranges = [];
  pattern.lastIndex = 0;
  let match;
  while ((match = pattern.exec(text)) !== null && ranges.length < 2000) {
    if (!match[0].length) { pattern.lastIndex += 1; continue; }
    if (wholeLines && !match[0].trim()) continue;
    const range = document.createRange();
    range.setStart(...locate(match.index));
    range.setEnd(...locate(match.index + match[0].length));
    ranges.push(range);
  }
  return ranges;
};

// Scroll of a console so that a range sits in the upper third of its view
Panel.scrollConsoleToRange = function (pre, range) {
  const rangeBox = range.getBoundingClientRect(), consoleBox = pre.getBoundingClientRect();
  pre.scrollTop += rangeBox.top - consoleBox.top - pre.clientHeight / 3;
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
// Slider of the size of the thumbnails of a gallery (100 to 400 pixels), the size kept in the browser
Panel.thumbnailSizeSlider = function (gallery) {
  const stored = Number(localStorage.getItem("panel.thumbnailSize")) || null;
  if (stored) gallery.style.setProperty("--thumbnail-size", `${stored}px`);
  const current = stored || parseInt(gallery.style.getPropertyValue("--thumbnail-size"), 10) || 180;
  return Panel.element("label", {class: "checkbox-label", title: "Size of the thumbnails"}, [Panel.icon("image"),
    Panel.element("input", {type: "range", min: 100, max: 400, step: 10, value: current, oninput: (event) => {
      gallery.style.setProperty("--thumbnail-size", `${event.target.value}px`);
      localStorage.setItem("panel.thumbnailSize", event.target.value);
    }})]);
};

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
// Zoom and pan of an enlarged image: the wheel zooms around the pointer (1 to 16 times), a drag pans, a double-click
// or reset() puts the image back; answers the frame holding the image and the zoom buttons
Panel.zoomableImage = function (image) {
  let scale = 1, offsetX = 0, offsetY = 0;
  const frame = Panel.element("div", {class: "zoom-frame", title: "Wheel to zoom, drag to move, double-click to reset"},
    [image]);
  const apply = () => {
    image.style.transform = `translate(${offsetX}px, ${offsetY}px) scale(${scale})`;
    frame.classList.toggle("zoomed", scale > 1);
    zoomLabel.textContent = `${Math.round(scale * 100)} %`;
  };
  // Zoom keeping the point under the pointer (or the centre) in place
  const zoomAt = (factor, pointX, pointY) => {
    const newScale = Math.min(16, Math.max(1, scale * factor));
    offsetX = pointX - (pointX - offsetX) * newScale / scale;
    offsetY = pointY - (pointY - offsetY) * newScale / scale;
    scale = newScale;
    if (scale === 1) { offsetX = 0; offsetY = 0; }
    apply();
  };
  const reset = () => { scale = 1; offsetX = 0; offsetY = 0; apply(); };
  // Position of a screen point from the top left of the image before its transform (the transform moves that corner
  // by the offset alone, its origin being the corner)
  const toImageOrigin = (clientX, clientY) => {
    const imageBox = image.getBoundingClientRect();
    return [clientX - imageBox.left + offsetX, clientY - imageBox.top + offsetY];
  };
  const centre = () => {
    const frameBox = frame.getBoundingClientRect();
    return toImageOrigin(frameBox.left + frameBox.width / 2, frameBox.top + frameBox.height / 2);
  };
  frame.addEventListener("wheel", (event) => {
    event.preventDefault();
    const [pointX, pointY] = toImageOrigin(event.clientX, event.clientY);
    zoomAt(Math.exp(-event.deltaY * 0.0015), pointX, pointY);
  }, {passive: false});
  frame.addEventListener("pointerdown", (event) => {
    if (scale === 1) return;
    event.preventDefault();
    const startX = event.clientX - offsetX, startY = event.clientY - offsetY;
    frame.setPointerCapture(event.pointerId);
    const move = (moveEvent) => { offsetX = moveEvent.clientX - startX; offsetY = moveEvent.clientY - startY; apply(); };
    frame.addEventListener("pointermove", move);
    frame.addEventListener("pointerup", () => frame.removeEventListener("pointermove", move), {once: true});
  });
  frame.addEventListener("dblclick", reset);
  const zoomLabel = Panel.element("span", {class: "muted zoom-label"}, ["100 %"]);
  const zoomButton = (icon, title, factor) => Panel.element("button", {class: "small icon-only", title, onclick: () => {
    const [pointX, pointY] = centre();
    zoomAt(factor, pointX, pointY);
  }}, [Panel.icon(icon)]);
  const controls = Panel.element("div", {class: "zoom-controls"}, [zoomButton("zoom-out", "Zoom out", 1 / 1.5), zoomLabel,
    zoomButton("zoom-in", "Zoom in", 1.5), Panel.element("button", {class: "small", title: "Back to the whole image",
      onclick: reset}, ["Fit"])]);
  return {frame, controls, reset};
};

Panel.showImage = function (paths, startIndex, captions = null, {overlay = null} = {}) {
  let index = startIndex;
  const image = Panel.element("img", {class: "lightbox-image", draggable: false});
  // An overlay over the image (the boxes of a detection), its holder zoomed and moved with the image
  const overlayHolder = overlay ? Panel.element("div", {class: "image-overlay"}) : null;
  const zoom = Panel.zoomableImage(overlay ? Panel.element("div", {class: "overlaid-image"}, [image, overlayHolder])
    : image);
  const caption = Panel.element("div", {class: "muted lightbox-caption"});
  const draw = () => {
    zoom.reset();
    image.src = Panel.fileUrl(paths[index]);
    if (overlay) overlayHolder.replaceChildren(overlay(index));
    caption.replaceChildren(captions ? Panel.element("div", {class: "lightbox-title"}, [captions[index]]) : "",
      `${index + 1} / ${paths.length} · `, Panel.element("a", {href: Panel.fileUrl(paths[index]), target: "_blank"},
        [paths[index]]));
  };
  const move = (step) => { index = (index + step + paths.length) % paths.length; draw(); };
  const onKey = (event) => {
    if (event.key === "ArrowRight") move(1);
    if (event.key === "ArrowLeft") move(-1);
  };
  document.addEventListener("keydown", onKey);
  draw();

  // Previous and next buttons and the zoom controls above the image, inside the dialog so that moving never closes it
  const navigation = Panel.element("div", {class: "row", style: {justifyContent: "center", marginBottom: "8px"}}, [
    paths.length > 1 ? Panel.element("button", {class: "small", onclick: () => move(-1)}, [Panel.icon("chevron-left"),
      "Previous"]) : null, zoom.controls,
    paths.length > 1 ? Panel.element("button", {class: "small", onclick: () => move(1)}, ["Next",
      Panel.icon("chevron-right")]) : null]);
  Panel.modal({title: "Image", content: Panel.element("div", {class: "lightbox"}, [navigation, zoom.frame, caption]),
    wide: true, buttons: [{label: "Close", value: null}]})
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

// Button running an asynchronous action, disabled with a spinner while it runs and showing its error as a toast
Panel.actionButton = function (label, action, {kind = "", title = "", icon = null} = {}) {
  const content = () => [icon ? Panel.icon(icon) : null, label];
  const button = Panel.element("button", {class: kind, title, onclick: async () => {
    button.disabled = true;
    button.replaceChildren(Panel.icon("loader-circle", "spinning"), label);
    try { await action(); } catch (error) { Panel.toast(error.message, "error"); } finally {
      button.disabled = false;
      button.replaceChildren(...content());
    }
  }}, content());
  return button;
};

// Loading placeholder of a part of a page
Panel.loading = function (text = "Loading…") {
  return Panel.element("div", {class: "loading muted"}, [Panel.icon("loader-circle", "spinning"), text]);
};
