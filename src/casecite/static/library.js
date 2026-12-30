"use strict";
// The library tab: upload case reports, convert them, and compare original with structured. Uses el() and $ from app.js.
let chosenCase = null, waiting = [], converting = false, busyId = null;
// One hue per field, used for its card and for its highlights in the original.
const HUES = { demographics: 250, chief_complaint: 340, history_of_present_illness: 15, past_medical_history: 40,
  medication_history: 90, exposures_risk_factors: 140, physical_exam_findings: 175, lab_findings: 205,
  imaging_findings: 280, other_investigations: 310 };

async function api(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "the server could not answer");
  return data;
}

async function refreshLibrary() {
  try {
    const data = await api(`/api/library?q=${encodeURIComponent($("libfind").value)}`);
    waiting = data.waiting;
    $("liblist").replaceChildren(...data.items.map((item) => {
      const busy = item.id === busyId;
      const button = el("button", `${item.id === chosenCase ? "on " : ""}${busy ? "busy" : item.status === "ready" ? "" : "new"}`);
      button.type = "button";
      button.dataset.id = item.id;
      button.title = item.id;
      const text = el("span", "text");
      text.append(el("b", "", item.id), el("small", "", busy ? "converting…" : item.status === "ready" ? item.disease
        : item.status === "new" ? "waiting to be converted" : "no diagnosis, not searchable"));
      button.append(el("span", "icon", item.uploaded ? "TXT" : "DB"), text);
      button.addEventListener("click", () => openCase(item.id));
      const row = el("li");
      row.append(button);
      return row;
    }));
    if (data.matching > data.items.length) $("liblist").append(el("li", "note", `${data.matching - data.items.length} more. Search by name to find them.`));
    $("convert").disabled = converting || !waiting.length;
    $("convert").textContent = waiting.length ? `Convert ${waiting.length} new file${waiting.length > 1 ? "s" : ""}` : "Convert new files";
    $("libcount").textContent = `${data.total.toLocaleString("en")} cases in the library`;
  } catch (error) {
    say(`Could not read the library: ${error.message}.`, true);
  }
}

function say(text, bad) {
  $("libnote").textContent = text;
  $("libnote").classList.toggle("error", !!bad);
}

function blank(text) {
  const box = el("div", "blank");
  box.append(el("i"), el("span", "", text));
  return box;
}

// Where an extracted item appears word for word in the report (ignoring case).
function locate(text, item) {
  const at = text.toLowerCase().indexOf(item.toLowerCase().replace(/[.;]$/, ""));
  return item.length >= 4 && at >= 0 ? [at, at + item.replace(/[.;]$/, "").length] : null;
}

function showOriginal(entry) {
  const box = $("liboriginal"), text = entry.text, marks = [];
  if (!text) return box.replaceChildren(blank("No original text was kept for this case."));
  Object.entries(entry.case?.structured_fields || {}).forEach(([key, value]) => {
    [value].flat().forEach((item) => {
      const span = item && locate(text, item);
      if (span) marks.push({ start: span[0], end: span[1], key, item });
    });
  });
  marks.sort((a, b) => a.start - b.start);
  const parts = [];
  let done = 0;
  marks.forEach((m) => {
    if (m.start < done) return;
    const mark = el("mark", "", text.slice(m.start, m.end));
    mark.style.setProperty("--h", HUES[m.key]);
    mark.title = m.key.replaceAll("_", " ");
    mark.dataset.item = m.item;
    parts.push(text.slice(done, m.start), mark);
    done = m.end;
  });
  box.replaceChildren(...parts, text.slice(done));
}

function flash(item) {
  const mark = [...$("liboriginal").querySelectorAll("mark")].find((m) => m.dataset.item === item);
  if (!mark) return;
  mark.scrollIntoView({ block: "center", behavior: "smooth" });
  mark.classList.add("flash");
  setTimeout(() => mark.classList.remove("flash"), 1400);
}

// A value in a card; clickable when it can be shown in the original.
function value(tag, text) {
  const node = el(tag, "", text);
  if ([...$("liboriginal").querySelectorAll("mark")].some((m) => m.dataset.item === text)) {
    node.className = "traced";
    node.title = "Show in the original";
    node.addEventListener("click", () => flash(text));
  }
  return node;
}

function showStructured(entry) {
  const box = $("libcase"), record = entry.case, dx = $("libdx");
  dx.replaceChildren();
  if (!record) return box.replaceChildren(blank("Not converted yet. Press Convert."));
  const label = record.predicted_disease || {};
  dx.append(el("b", label.class_key ? "" : "none", label.specific_label_for_encoder || "No diagnosis: not searchable"));
  if (label.group_disease && label.group_disease !== label.specific_label_for_encoder) dx.append(el("span", "", label.group_disease));
  const cards = el("div", "cards"), empty = [];
  Object.entries(record.structured_fields).forEach(([key, content]) => {
    const name = key.replaceAll("_", " ");
    if (!content.length) return empty.push(name);
    const card = el("article", "fcard"), title = el("h3", "", name);
    card.style.setProperty("--h", HUES[key]);
    card.style.animationDelay = `${cards.children.length * 60}ms`;
    card.append(title);
    if (Array.isArray(content)) {
      title.append(el("span", "", content.length));
      const list = el("ul");
      content.forEach((v) => list.append(value("li", v)));
      card.append(list);
      if (content.length > 6) card.classList.add("wide");
    } else {
      card.append(value("p", content));
      if (content.length > 110) card.classList.add("wide");
    }
    cards.append(card);
  });
  const foot = el("div", "libfoot");
  if (empty.length) foot.append(el("div", "", `Not reported: ${empty.join(", ")}.`));
  if (record.cut_at) foot.append(el("div", "error", `Long file: only the first ${record.cut_at} characters were read.`));
  if (record.removed_for_leak?.length) {
    const removed = el("details");
    removed.append(el("summary", "", `${record.removed_for_leak.length} item(s) removed because they named the diagnosis`),
      ...record.removed_for_leak.map((r) => el("p", "", r)));
    foot.append(removed);
  }
  if (entry.uploaded) foot.append(el("div", "", "Written by a language model. Check it against the original."));
  box.replaceChildren(cards, foot);
  box.scrollTop = 0;
}

function show(entry) {
  $("libname").textContent = entry.id;
  $("libsub").textContent = entry.case?.structured_fields ? "Highlights show where each fact came from" : "The report as written";
  showOriginal(entry);
  $("liboriginal").scrollTop = 0;
  showStructured(entry);
  $("libone").hidden = !entry.uploaded;
  $("libone").textContent = entry.case ? "Convert again" : "Convert";
  $("libone").disabled = converting;
  $("libdel").hidden = false;
  $("libdel").textContent = "Delete";
}

function clearView() {
  $("libname").textContent = "Original case";
  $("libsub").textContent = "The report as written";
  $("liboriginal").replaceChildren(blank("Upload a case report, or pick one from the list."));
  $("libcase").replaceChildren(blank("Its structured form will appear here."));
  $("libdx").replaceChildren();
  $("libone").hidden = $("libdel").hidden = true;
}

async function openCase(id) {
  chosenCase = id;
  document.querySelectorAll("#liblist button").forEach((b) => b.classList.toggle("on", b.dataset.id === id));
  try {
    const entry = await api(`/api/library/${encodeURIComponent(id)}`);
    if (chosenCase === id) show(entry);
  } catch (error) {
    say(`Could not open it: ${error.message}.`, true);
  }
}

async function addFiles(files) {
  const failed = [];
  let first = null;
  for (const file of files) {
    say(`Uploading ${file.name}…`);
    try {
      if (!/\.txt$/i.test(file.name)) throw new Error("only .txt files");
      const { id } = await api("/api/library", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: file.name, text: await file.text() }) });
      first = first || id;
    } catch (error) {
      failed.push(`${file.name}: ${error.message}`);
    }
  }
  $("libfind").value = "";
  say(failed.join("; "), failed.length);
  await refreshLibrary();
  if (first) openCase(first);
}

async function convertFiles(ids) {
  converting = true;
  $("convert").disabled = $("libone").disabled = true;
  const failed = [];
  $("libbar").hidden = false;
  for (const [i, id] of ids.entries()) {
    say(`Converting ${i + 1} of ${ids.length}…`);
    // part of the current file's step, so the bar moves as soon as it starts
    $("libbar").firstElementChild.style.width = `${(100 * (i + 0.4)) / ids.length}%`;
    busyId = id;
    await refreshLibrary();
    await openCase(id);
    $("libone").disabled = true;
    $("libdx").replaceChildren();
    $("libcase").replaceChildren(...[0, 1, 2].map(() => {
      const bar = el("div", "shimmer");
      bar.style.marginBottom = "10px";
      return bar;
    }));
    try {
      const entry = await api(`/api/library/${encodeURIComponent(id)}/convert`, { method: "POST" });
      if (chosenCase === id) show(entry);
    } catch (error) {
      failed.push(`${id}: ${error.message}`);
      if (chosenCase === id) openCase(id);
    }
    busyId = null;
    $("libbar").firstElementChild.style.width = `${(100 * (i + 1)) / ids.length}%`;
    await refreshLibrary();
  }
  $("libbar").hidden = true;
  $("libbar").firstElementChild.style.width = "0";
  converting = false;
  $("libone").disabled = false;
  say(failed.length ? `Not converted. ${failed.join("; ")}` : `Converted ${ids.length} file${ids.length > 1 ? "s" : ""}.`, failed.length);
  await refreshLibrary();
}

$("files").addEventListener("change", () => { addFiles([...$("files").files]); $("files").value = ""; });
["dragenter", "dragover"].forEach((name) => $("drop").addEventListener(name, (event) => { event.preventDefault(); $("drop").classList.add("over"); }));
["dragleave", "drop"].forEach((name) => $("drop").addEventListener(name, () => $("drop").classList.remove("over")));
$("drop").addEventListener("drop", (event) => { event.preventDefault(); addFiles([...event.dataTransfer.files]); });
$("convert").addEventListener("click", () => convertFiles(waiting));
$("libone").addEventListener("click", () => convertFiles([chosenCase]));
$("libfind").addEventListener("input", refreshLibrary);
$("libdel").addEventListener("click", async () => {
  if ($("libdel").textContent === "Delete") return void ($("libdel").textContent = "Click again to delete");
  try {
    await api(`/api/library/${encodeURIComponent(chosenCase)}`, { method: "DELETE" });
    chosenCase = null;
    clearView();
    say("");
    refreshLibrary();
  } catch (error) {
    say(`Could not delete it: ${error.message}.`, true);
  }
});

clearView();
