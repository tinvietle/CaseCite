"use strict";
// The multi-agent tab, left to right: the record, one lane per specialist, then the reporter. Uses el(), $ and fields() from app.js.
(() => {
  let examples = [], running = false, members = [], reporter = null, selected = null, timer = 0;

  fetch("/api/examples").then((r) => r.json()).then((list) => {
    examples = list;
    list.forEach((item, i) => $("mrecord").append(new Option(item.name, i)));
    if (list.length) $("mrecord").value = "0";
  });

  function more(parent, title, text) {
    const details = el("details");
    details.append(el("summary", "", title), el("pre", "", text));
    parent.append(details);
  }

  // One agent: its box on the board, and the full log shown underneath when the box is chosen.
  function agent(title, cls) {
    const node = el("button", `node ${cls}`), head = el("div", "nodehead"), name = el("h3", "", title);
    const state = el("span", "state", "waiting"), track = el("div", "track"), thought = el("p", "thought");
    node.type = "button";
    head.append(name, state);
    node.append(head, track, thought);
    const member = { node, name, state, track, thought, title, log: el("ul", "log"), step: null };
    node.addEventListener("click", () => choose(member));
    return member;
  }

  function choose(member) {
    selected?.node.classList.remove("chosen");
    selected = member;
    member.node.classList.add("chosen");
    $("detail").hidden = false;
    $("detail").replaceChildren(el("h2", "", member.name.textContent), member.log);
  }

  const step = (member, text, cls = "") => {
    const chip = el("span", `step-chip ${cls}`, text);
    member.track.append(chip);
    return chip;
  };

  const line = (member, title, text) => {
    const item = el("li");
    item.append(el("b", "", title), el("div", "", text));
    member.log.append(item);
    return item;
  };

  function exchange(member, e) {
    if (e.phase === "call") {
      member.node.classList.add("busy");
      member.state.textContent = `thinking, turn ${e.turn}`;
      member.step = step(member, "thinking", "pending");
      const item = line(member, `Turn ${e.turn}: sent to Qwen`, `${e.prompt.length} characters`);
      more(item, "System prompt", e.system);
      more(item, "User prompt", e.prompt);
      return;
    }
    let reply = {};
    try { reply = JSON.parse(e.reply); } catch { /* shown raw below */ }
    const what = reply.tool === "read_case" ? `read_case ${reply.case_id}` : reply.tool || (reply.keep ? `keep ${reply.keep}` : "unreadable");
    const tokens = e.tokens.prompt_tokens ? `, ${e.tokens.prompt_tokens} tokens in` : "";
    const item = line(member, `Qwen: ${what}`, `${reply.thought || ""} (${e.seconds} s${tokens})`);
    more(item, "Raw reply", e.reply);
    member.step.className = "step-chip";
    member.step.textContent = reply.tool === "read_case" ? "read a case" : reply.tool === "finish" ? "report" : reply.keep ? "compared" : "unreadable";
    member.step.title = `${what} · ${e.seconds} s`;
    if (reply.thought) member.thought.textContent = reply.thought;
  }

  // Curves from the record to each lane and from each lane to the reporter.
  function wires() {
    const svg = $("wires"), board = $("board").getBoundingClientRect();
    if (!board.width) return;
    const source = $("source").firstElementChild, sink = reporter?.node;
    const curve = (from, to, cls) => {
      const a = from.getBoundingClientRect(), b = to.getBoundingClientRect();
      const x1 = a.right - board.left, y1 = a.top + a.height / 2 - board.top, x2 = b.left - board.left, y2 = b.top + b.height / 2 - board.top;
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path"), mid = (x1 + x2) / 2;
      path.setAttribute("d", `M${x1} ${y1} C${mid} ${y1} ${mid} ${y2} ${x2} ${y2}`);
      path.setAttribute("class", cls);
      return path;
    };
    const paths = [];
    members.forEach((m) => {
      const kept = m.node.classList.contains("kept") ? " kept" : "";
      if (source) paths.push(curve(source, m.node, m.node.classList.contains("busy") ? "flowing" : m.done ? `done${kept}` : ""));
      if (sink) paths.push(curve(m.node, sink, reporter.node.classList.contains("busy") ? "flowing" : reporter.done ? `done${kept}` : m.done ? "done" : ""));
    });
    svg.replaceChildren(...paths);
  }
  new ResizeObserver(wires).observe($("board"));

  function start(record, name) {
    reporter = agent("Reporter", "reporter");
    reporter.thought.textContent = "Waits for the five reports.";
    members = [];
    selected = null;
    $("detail").hidden = true;
    const card = el("div", "node source"), list = el("dl");
    Object.entries(record).filter(([, v]) => String(v || "").trim()).slice(0, 4).forEach(([k, v]) => {
      list.append(el("dt", "", k.replaceAll("_", " ")), el("dd", "", Array.isArray(v) ? v.join("; ") : v));
    });
    card.append(el("span", "state", "patient record"), el("h3", "", name), list, el("p", "found", "Searching 2,748 cases…"));
    $("source").replaceChildren(card);
    $("team").replaceChildren();
    $("report").replaceChildren(reporter.node);
    $("board").hidden = false;
    wires();
  }

  function answer(e) {
    reporter.done = true;
    reporter.node.classList.remove("busy");
    reporter.state.textContent = "done";
    reporter.thought.textContent = e.reason || "";
    const result = el("div", "result");
    result.append(el("h2", "", "Reporter's three"));
    e.diseases.forEach((d, i) => {
      const chip = el("b", "pick", d);
      chip.style.animationDelay = `${i * 0.25}s`;
      result.append(chip);
    });
    if (!e.diseases.length) result.append(el("p", "note error", "The reporter gave no readable answer."));
    result.append(el("p", "note", "In no particular order. Small models can be wrong; this is not a diagnosis."));
    $("report").append(result);
    members.forEach((m) => m.node.classList.add(e.diseases.includes(m.title) ? "kept" : "dropped"));
  }

  function show(e) {
    if (e.type === "answer") answer(e);
    else if (e.agent === "search") {
      members = e.candidates.map((c, i) => {
        const member = agent(c.disease, "lane");
        member.node.style.animationDelay = `${i * 0.12}s`;
        member.thought.textContent = `${c.cases.length} published case(s) to read`;
        return member;
      });
      $("team").replaceChildren(...members.map((m) => m.node));
      $("source").querySelector(".found").textContent = `Found ${members.length} candidate diseases.`;
    } else if (e.agent === "reporter") {
      if (e.phase === "call") {
        // The reporter's letters are shuffled, so show which lane is which.
        const letters = [...e.prompt.matchAll(/^CANDIDATE ([A-E]): (.*)$/gm)];
        letters.forEach(([, letter, disease]) => {
          const member = members.find((m) => m.title === disease);
          if (member) member.name.textContent = `${letter}. ${disease}`;
        });
        line(reporter, "Letters (shuffled order)", letters.map(([, letter, disease]) => `${letter} = ${disease}`).join(" · "));
        reporter.thought.textContent = "Comparing the five reports…";
      }
      exchange(reporter, e);
    } else {
      const member = members[e.agent];
      if (e.phase === "call" || e.phase === "reply") exchange(member, e);
      else if (e.phase === "read") {
        member.step.textContent = `read ${e.case_id}`;
        member.step.classList.add("read");
        more(line(member, "Tool: case returned", `${e.case_id}, ${e.text.length} characters`), "The case (a different person)", e.text);
      } else if (e.phase === "rejected") {
        member.step.textContent = "rejected";
        member.step.classList.add("bad");
        line(member, "Rejected", e.error);
      } else {
        member.done = true;
        member.node.classList.remove("busy");
        member.state.textContent = e.finished ? "reported" : "no report";
        member.thought.textContent = e.summary || "No summary.";
        if (e.fits.length) step(member, `${e.fits.length} quote${e.fits.length > 1 ? "s" : ""} for`, "quotes");
        const item = line(member, "Report", e.summary || "No summary.");
        e.fits.forEach((q) => { const f = el("div", "finding"); f.append(el("q", "", q)); item.append(f); });
        if (e.against) item.append(el("p", "against", `Does not fit: ${e.against}`));
        if (e.quotes_dropped) item.append(el("p", "note", `${e.quotes_dropped} quote(s) not in the record were removed.`));
      }
    }
    wires();
  }

  $("mgo").addEventListener("click", async () => {
    if (running) return;
    const chosen = $("mrecord").value, item = chosen === "" ? null : examples[chosen];
    const record = item ? item.fields : fields();
    running = true;
    $("mgo").disabled = true;
    start(record, item ? item.name : "Your record");
    const started = Date.now(), elapsed = () => Math.round((Date.now() - started) / 1000);
    timer = setInterval(() => { $("mnote").textContent = `Running the agents… ${elapsed()} s`; }, 500);
    let end = "";
    try {
      const response = await fetch("/api/multi", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ fields: record }) });
      if (!response.ok) throw new Error(item ? "the server could not start the agents" : "enter a record on the Search tab first");
      const reader = response.body.getReader(), decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
        const lines = buffer.split("\n");
        buffer = lines.pop();
        lines.forEach((text) => {
          const event = JSON.parse(text);
          if (event.type === "error") throw new Error(event.detail);
          show(event);
        });
        if (done) break;
      }
      end = `Finished in ${elapsed()} s. Click any agent to see what it was sent and what it returned.`;
      if (item?.published) end += ` Published diagnosis of this example: ${item.published.disease}.`;
    } catch (error) {
      end = `Stopped: ${error.message}.`;
      [...members, reporter].forEach((m) => m.node.classList.remove("busy"));
      wires();
    } finally {
      clearInterval(timer);
      $("mnote").textContent = end;
      running = false;
      $("mgo").disabled = false;
    }
  });
})();
