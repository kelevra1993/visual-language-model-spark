/*
Documentation page of the control panel: the Markdown documents of the repository listed by folder and rendered
(headings with their table of contents, paragraphs, lists, tables, code blocks, images and links), the links to other
documents opened in the page and the images read from the repository.
*/
"use strict";

// Inline Markdown of a line: code, images, links, bold and italic, the relative paths resolved from the folder of the
// document
Panel.renderInlineMarkdown = function (text, folder, root) {
  const resolve = (target) => {
    if (/^[a-z]+:/i.test(target) || target.startsWith("#")) return {external: true, target};
    const parts = `${folder}/${target}`.split("/");
    const resolved = [];
    for (const part of parts) {
      if (part === "..") resolved.pop(); else if (part && part !== ".") resolved.push(part);
    }
    return {external: false, target: resolved.join("/")};
  };
  let html = Panel.escapeHtml(text);
  html = html.replace(/`([^`]+)`/g, (match, code) => `<code>${code}</code>`);
  html = html.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, (match, alternative, target) => {
    const resolved = resolve(target);
    const source = resolved.external ? resolved.target : Panel.fileUrl(`${root}/${resolved.target}`);
    return `<img src="${source}" alt="${alternative}" style="max-width:100%">`;
  });
  html = html.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (match, label, target) => {
    const [pathPart, anchor] = target.split("#");
    if (!pathPart) return `<a href="javascript:void(0)" data-anchor="${anchor}">${label}</a>`;
    const resolved = resolve(pathPart);
    if (resolved.external) return `<a href="${target}" target="_blank">${label}</a>`;
    if (resolved.target.endsWith(".md")) {
      return `<a href="${Panel.href("documentation", {path: resolved.target, anchor})}">${label}</a>`;
    }
    return `<a href="${Panel.fileUrl(`${root}/${resolved.target}`)}" target="_blank">${label}</a>`;
  });
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/(^|[^*])\*([^*]+)\*/g, "$1<em>$2</em>");
  return html;
};

// Anchor of a heading, as GitHub writes it
Panel.headingAnchor = function (text) {
  return text.toLowerCase().replace(/[^\w\- ]/g, "").trim().replace(/ /g, "-");
};

// Block Markdown of a document: headings, code blocks, tables, lists, quotes, raw HTML and paragraphs
Panel.renderMarkdown = function (text, folder, root) {
  const lines = text.split("\n");
  const blocks = [];
  let index = 0;
  while (index < lines.length) {
    const line = lines[index];
    if (line.startsWith("```")) {
      const code = [];
      index += 1;
      while (index < lines.length && !lines[index].startsWith("```")) { code.push(lines[index]); index += 1; }
      blocks.push(`<pre class="command-preview">${Panel.escapeHtml(code.join("\n"))}</pre>`);
      index += 1;
      continue;
    }
    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      const level = heading[1].length;
      blocks.push(`<h${Math.min(level + 1, 6)} id="${Panel.headingAnchor(heading[2])}" class="document-heading">` +
        `${Panel.renderInlineMarkdown(heading[2], folder, root)}</h${Math.min(level + 1, 6)}>`);
      index += 1;
      continue;
    }
    if (/^\s*\|/.test(line)) {
      const rows = [];
      while (index < lines.length && /^\s*\|/.test(lines[index])) { rows.push(lines[index]); index += 1; }
      const cells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((cell) => cell.trim());
      const body = rows.filter((row, rowIndex) => !(rowIndex === 1 && /^[\s|:-]+$/.test(row)));
      blocks.push(`<div class="table-wrapper"><table><thead><tr>${cells(body[0]).map((cell) =>
        `<th>${Panel.renderInlineMarkdown(cell, folder, root)}</th>`).join("")}</tr></thead><tbody>${body.slice(1)
        .map((row) => `<tr>${cells(row).map((cell) => `<td>${Panel.renderInlineMarkdown(cell, folder, root)}</td>`)
          .join("")}</tr>`).join("")}</tbody></table></div>`);
      continue;
    }
    if (/^\s*([-*]|\d+\.)\s+/.test(line)) {
      const items = [];
      const ordered = /^\s*\d+\./.test(line);
      while (index < lines.length && (/^\s*([-*]|\d+\.)\s+/.test(lines[index]) || /^\s{2,}\S/.test(lines[index]))) {
        const itemMatch = lines[index].match(/^(\s*)([-*]|\d+\.)\s+(.*)$/);
        if (itemMatch) items.push({depth: Math.floor(itemMatch[1].length / 2), text: itemMatch[3]});
        else if (items.length) items[items.length - 1].text += " " + lines[index].trim();
        index += 1;
      }
      const tag = ordered ? "ol" : "ul";
      blocks.push(`<${tag}>${items.map((item) => `<li style="margin-left:${item.depth * 18}px">` +
        `${Panel.renderInlineMarkdown(item.text, folder, root)}</li>`).join("")}</${tag}>`);
      continue;
    }
    if (line.startsWith(">")) {
      const quote = [];
      while (index < lines.length && lines[index].startsWith(">")) { quote.push(lines[index].replace(/^>\s?/, "")); index += 1; }
      blocks.push(`<blockquote class="muted">${Panel.renderInlineMarkdown(quote.join(" "), folder, root)}</blockquote>`);
      continue;
    }
    if (/^\s*<(p|img|div|br|details|summary|\/)/i.test(line)) {
      const raw = [];
      while (index < lines.length && lines[index].trim()) { raw.push(lines[index]); index += 1; }
      const htmlText = raw.join("\n").replace(/src="([^"]+)"/g, (match, target) => /^[a-z]+:/i.test(target) ? match
        : `src="${Panel.fileUrl(`${root}/${folder ? folder + "/" : ""}${target}`)}" style="max-width:100%"`);
      blocks.push(htmlText);
      continue;
    }
    if (!line.trim()) { index += 1; continue; }
    const paragraph = [];
    while (index < lines.length && lines[index].trim() && !/^(#|```|\s*\||\s*([-*]|\d+\.)\s|>)/.test(lines[index])) {
      paragraph.push(lines[index]);
      index += 1;
    }
    blocks.push(`<p>${Panel.renderInlineMarkdown(paragraph.join(" "), folder, root)}</p>`);
  }
  return blocks.join("\n");
};

Panel.registerPage({
  id: "documentation", section: "tools", title: "Documentation", order: 3, icon: "book-open",
  description: "The README and the references of the repository.",
  async render(container, parameters) {
    const answer = await Panel.api("/api/documentation/list");
    const root = answer.repository_root;
    const listHolder = Panel.element("div", {class: "file-list"});
    const documentHolder = Panel.element("div", {class: "document"});
    const search = Panel.searchField("Search the documents", () => drawList(), {width: "100%"});

    // Documents grouped by folder, every group open, each document as its title over its file name
    const drawList = () => {
      const words = search.input.value.toLowerCase().split(/\s+/).filter(Boolean);
      const shown = answer.documents.filter((document) => words.every((word) =>
        `${document.path} ${document.title}`.toLowerCase().includes(word)));
      const folders = [...new Set(shown.map((document) => document.folder))];
      listHolder.replaceChildren(...(folders.length ? folders.map((folder) => Panel.element("details",
        {class: "file-group", open: true, title: folder}, [
          Panel.element("summary", {class: "file-group-title"}, [Panel.icon("chevron-right"), folder === "."
            ? "Repository" : Panel.humanizeName(folder.split("/").pop()), Panel.element("span", {class: "count"},
            [String(shown.filter((document) => document.folder === folder).length)])]),
          ...shown.filter((document) => document.folder === folder).map((document) => Panel.element("div", {
            class: "file-entry stacked" + ((parameters.path || "README.md") === document.path ? " active" : ""),
            title: document.path, onclick: () => Panel.navigate("documentation", {path: document.path})}, [
            Panel.element("span", {class: "file-name"}, [document.title]),
            Panel.element("span", {class: "file-detail"}, [document.path.split("/").pop()])]))]))
        : [Panel.emptyState("search-x", "No document matches", "Search another word of its title or file name.")]));
    };
    drawList();
    container.append(Panel.element("div", {class: "columns"}, [
      Panel.element("div", {class: "column-side"}, [Panel.card("Documents", [Panel.element("div", {class: "stack"},
        [search]), listHolder], [], {icon: "book-open"})]),
      Panel.element("div", {class: "column-main"}, [Panel.card(null, [documentHolder])])]));
    const document_ = await Panel.api("/api/documentation/read", {query: {path: parameters.path || "README.md"}});
    const folder = document_.path.includes("/") ? document_.path.split("/").slice(0, -1).join("/") : "";
    documentHolder.innerHTML = Panel.renderMarkdown(document_.text, folder, root);
    for (const link of documentHolder.querySelectorAll("a[data-anchor]")) {
      link.addEventListener("click", () => documentHolder.querySelector(`#${CSS.escape(link.dataset.anchor)}`)
        ?.scrollIntoView({behavior: "smooth"}));
    }
    if (parameters.anchor) {
      setTimeout(() => documentHolder.querySelector(`#${CSS.escape(parameters.anchor)}`)?.scrollIntoView(), 50);
    }
  },
});
