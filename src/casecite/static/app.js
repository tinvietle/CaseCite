"use strict";
const MAIN = [["chief_complaint", "Chief complaint", 2], ["history_of_present_illness", "History of present illness", 4],
  ["physical_exam_findings", "Physical exam", 3], ["lab_findings", "Laboratory", 3], ["imaging_findings", "Imaging", 2]];
const MORE = [["demographics", "Demographics", 1], ["exposures_risk_factors", "Exposures and risk factors", 2],
  ["past_medical_history", "Past medical history", 2], ["medication_history", "Medications", 2],
  ["other_investigations", "Other investigations", 2]];
const $ = (id) => document.getElementById(id);
let example = null, run = 0;

// Text always goes in through textContent: records and titles are never parsed as HTML.
function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function buildForm() {
  const add = (parent, [key, title, rows]) => {
    const label = el("label", "", title);
    label.htmlFor = key;
    const box = el("textarea");
    box.id = key;
    box.rows = rows;
    box.addEventListener("input", () => { example = null; markExample(); });
    const field = el("div", "field");
    field.append(label, box);
    parent.append(field);
  };
  MAIN.forEach((f) => add($("fields"), f));
  const more = el("details", "more");
  more.append(el("summary", "", "More fields: demographics, exposures, history"));
  MORE.forEach((f) => add(more, f));
  $("fields").append(more);
}

const fields = () => Object.fromEntries([...MAIN, ...MORE].map(([key]) => [key, $(key).value]));
const markExample = () => document.querySelectorAll(".example").forEach((b) => b.classList.toggle("on", b.dataset.id === example?.id));

function reset() {
  run += 1;
  $("results").replaceChildren();
  $("truth").hidden = true;
  $("verdict").hidden = true;
  $("agent").hidden = true;
  $("status").hidden = false;
}

async function loadExamples() {
  const list = await (await fetch("/api/examples")).json();
  list.forEach((item) => {
    const button = el("button", "example");
    button.type = "button";
    button.dataset.id = item.id;
    button.append(el("b", "", item.name), el("span", "", item.hint));
    button.addEventListener("click", () => {
      [...MAIN, ...MORE].forEach(([key]) => { $(key).value = item.fields[key] || ""; });
      example = item;
      markExample();
      reset();
    });
    $("examples").append(button);
  });
}

async function post(url, body) {
  const response = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail[0].msg.replace("Value error, ", "") : data.detail;
    throw new Error(detail || "the server could not answer");
  }
  return data;
}

async function explain(button, box, record, classKey) {
  const current = run;
  button.disabled = true;
  button.textContent = "Reading the record…";
  try {
    const data = await post("/api/explain", { fields: record, class_key: classKey });
    if (current !== run) return;
    box.replaceChildren();
    data.findings.forEach((f) => {
      const item = el("div", "finding");
      item.append(el("q", "", f.quote), el("p", "", f.reason));
      box.append(item);
    });
    if (data.against) box.append(el("p", "against", `Does not fit: ${data.against}`));
    if (!data.findings.length) box.append(el("p", "note error", "The model gave no quote that is really in the record. Check the supporting cases instead."));
    box.append(el("p", "note", "Quotes are checked against the record. The reasons are written by a small language model and can be wrong."
      + (data.dropped ? ` ${data.dropped} unverifiable item(s) removed.` : "")));
    button.hidden = true;
    return true;
  } catch (error) {
    box.replaceChildren(el("p", "note error", `Could not explain: ${error.message}.`));
    button.disabled = false;
    button.textContent = "Try again";
  }
}

function card(result, index, record) {
  const item = el("li");
  item.style.animationDelay = `${index * 130}ms`;
  item.dataset.key = result.class_key;
  const head = el("div", "head"), name = el("div", "name");
  name.append(el("h3", "", result.disease), el("span", "tag", result.group));
  head.append(el("span", "rank", index + 1), name);
  const ranks = el("div", "ranks");
  ranks.append(el("span", "tag", "Similar cases at"), ...result.cases.map((c) => el("b", "", `#${c.rank}`)),
    el("span", "tag", `of ${result.retrieved} retrieved`));
  const why = el("button", "why", "Why this one?"), box = el("div", "explain");
  why.type = "button";
  why.addEventListener("click", () => explain(why, box, record, result.class_key));
  item.explain = () => (why.hidden ? true : explain(why, box, record, result.class_key));
  const row = el("div", "row");
  row.append(ranks, why);
  const cases = el("details", "cases");
  cases.append(el("summary", "", `${result.cases.length} supporting case${result.cases.length > 1 ? "s" : ""}`));
  if (!result.cases.length) cases.append(el("p", "note", "Its cases are not under a licence that allows showing them here."));
  result.cases.forEach((c) => {
    const block = el("div", "case"), link = el("a", "", c.title || c.case_id);
    if (c.link.startsWith("https://")) { link.href = c.link; link.target = "_blank"; link.rel = "noopener"; }
    block.append(el("b", "pos", `#${c.rank} `), link, el("span", "tag", c.license ? ` · ${c.license}` : ""), el("pre", "", c.text));
    cases.append(block);
  });
  const caseRow = el("div", "row");
  caseRow.append(cases);
  item.append(head, row, box, caseRow);
  return item;
}

async function reviewAll(button, results, record) {
  const current = run, panel = $("verdict");
  button.disabled = true;
  try {
    for (const [i, card] of [...$("results").children].entries()) {
      button.textContent = `Explaining ${i + 1} of ${results.length}…`;
      if (!(await card.explain())) throw new Error("one explanation failed");
      if (current !== run) return;
    }
    button.textContent = "Verifier is choosing…";
    const data = await post("/api/verify", { fields: record });
    if (current !== run) return;
    const kept = results.filter((r) => data.keep.includes(r.class_key));
    const chips = el("div", "ranks");
    kept.forEach((r) => chips.append(el("b", "", r.disease)));
    panel.replaceChildren(el("h2", "", "Verifier's three"),
      kept.length ? chips : el("p", "note error", "The verifier gave no readable answer."),
      el("p", "", data.reason),
      el("p", "note", "A second opinion from a small model, in no particular order. It can be wrong; the five from retrieval are unchanged."));
    [...$("results").children].forEach((card) => card.classList.toggle("kept", data.keep.includes(card.dataset.key)));
  } catch (error) {
    panel.replaceChildren(el("p", "note error", `Review stopped: ${error.message}.`), button);
    button.disabled = false;
    button.textContent = "Try again";
  }
}

function showVerifier(results, record) {
  const button = el("button", "primary", "Review all five with AI agents");
  button.type = "button";
  button.addEventListener("click", () => reviewAll(button, results, record));
  const agent = el("button", "why wide", "Investigate with an agent");
  agent.type = "button";
  agent.addEventListener("click", () => investigate(agent, record));
  const choices = el("div", "choices");
  choices.append(button, agent);
  $("verdict").replaceChildren(choices);
  $("verdict").hidden = false;
}

const TOOL_NAMES = { search_cases: "Searched cases", compare: "Compared two diseases", read_case: "Read a similar case", finish: "Finish" };

function stepNode(step) {
  const item = el("li", step.ok ? "step" : "step rejected");
  const args = Object.values(step.args || {}).filter((v) => typeof v === "string").join(" · ");
  item.append(el("b", "", step.ok ? TOOL_NAMES[step.tool] || step.tool : `Call rejected (${step.tool})`), el("span", "tag", ` ${args}`));
  if (step.thought) item.append(el("p", "thought", step.thought));
  const more = el("details");
  more.append(el("summary", "", "Result"), el("p", "tag", step.result));
  item.append(more);
  return item;
}

function answerNode(answer) {
  const box = el("div", "answer");
  const chips = el("div", "ranks");
  answer.diseases.forEach((d) => chips.append(el("b", "", d)));
  box.append(el("h2", "", "Agent's shortlist"), answer.finished ? chips : el("p", "note error", "The agent reached its step limit without an answer."));
  if (answer.summary) box.append(el("p", "", answer.summary));
  answer.quotes.forEach((q) => { const f = el("div", "finding"); f.append(el("q", "", q)); box.append(f); });
  const { quotes, sentences } = answer.removed;
  box.append(el("p", "note", "Not ranked, and not a diagnosis. Retrieval's five are unchanged."
    + (quotes || sentences ? ` Guardrails removed ${quotes} unverifiable quote(s) and ${sentences} overconfident sentence(s).` : "")));
  return box;
}

async function investigate(button, record) {
  const current = run, panel = $("agent"), list = el("ol", "steps"), status = el("p", "note", "The agent is deciding…");
  button.disabled = true;
  panel.replaceChildren(el("h2", "", "Agent investigation"), list, status);
  panel.hidden = false;
  try {
    const response = await fetch("/api/investigate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ fields: record }) });
    if (!response.ok) throw new Error("the server could not start the agent");
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (current !== run) return reader.cancel();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        const event = JSON.parse(line);
        if (event.type === "step") list.append(stepNode(event));
        else if (event.type === "answer") status.replaceWith(answerNode(event));
        else if (event.type === "trace") continue;
        else throw new Error(event.detail);
      }
      if (done) break;
    }
  } catch (error) {
    status.textContent = `Investigation stopped: ${error.message}.`;
  } finally {
    button.disabled = false;
  }
}

function showTruth(results) {
  const truth = example.published, button = el("button", "", "Reveal the published diagnosis");
  button.type = "button";
  button.addEventListener("click", () => {
    const at = results.findIndex((r) => r.class_key === truth.class_key);
    const link = el("a", "", "source");
    if (truth.link.startsWith("https://")) { link.href = truth.link; link.target = "_blank"; link.rel = "noopener"; }
    $("truth").replaceChildren(el("b", "", `Published: ${truth.disease}. `),
      el("span", "", at >= 0 ? `Ranked #${at + 1}. ` : "Not in the top 5 this time. "), link, el("span", "tag", ` · ${truth.license}`));
    if (at >= 0) $("results").children[at].classList.add("match");
  });
  $("truth").replaceChildren(button);
  $("truth").hidden = false;
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  reset();
  const current = run, record = fields(), button = $("run");
  button.disabled = true;
  button.textContent = "Searching…";
  $("status").hidden = true;
  $("results").replaceChildren(...Array.from({ length: 5 }, () => el("li", "skeleton")));
  try {
    const { results } = await post("/api/predict", { fields: record });
    if (current !== run) return;
    $("results").replaceChildren(...results.map((r, i) => card(r, i, record)));
    showVerifier(results, record);
    if (example) showTruth(results);
    document.querySelector(".output").scrollIntoView({ behavior: "smooth" });
  } catch (error) {
    $("results").replaceChildren();
    $("status").hidden = false;
    $("status").replaceChildren(el("h2", "", "Search failed"), el("p", "error", error.message));
  } finally {
    button.disabled = false;
    button.textContent = "Find similar cases";
  }
});

$("clear").addEventListener("click", () => {
  $("form").reset();
  example = null;
  markExample();
  reset();
});

// Say which service is down, instead of letting a button fail without explanation.
async function checkHealth() {
  const answer = await (await fetch("/api/health")).json();
  const down = Object.entries(answer.services).filter(([, state]) => state !== "ok").map(([name]) => name.replace("_", " "));
  $("health").textContent = `Not available right now: ${down.join(", ")}.`;
  $("health").hidden = !down.length;
}

buildForm();
loadExamples();
checkHealth();
