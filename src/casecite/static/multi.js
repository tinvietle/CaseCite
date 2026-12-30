"use strict";
// The multi-agent tab: one card per specialist, then the reporter. Uses el(), $ and fields() from app.js.
(() => {
  let examples = [], running = false, members = [], reporter = null;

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

  function card(title) {
    const node = el("div", "panel member"), state = el("span", "state", "waiting"), log = el("ul", "log");
    node.append(state, el("h3", "", title), log);
    return { node, state, log };
  }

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
  }

  function show(e) {
    if (e.type === "answer") {
      const panel = el("div", "panel");
      panel.append(el("h2", "", "Reporter's three"));
      const chips = el("div", "ranks");
      e.diseases.forEach((d) => chips.append(el("b", "", d)));
      panel.append(e.diseases.length ? chips : el("p", "note error", "The reporter gave no readable answer."));
      if (e.reason) panel.append(el("p", "", e.reason));
      panel.append(el("p", "note", "In no particular order. Small models can be wrong; this is not a diagnosis."));
      $("report").append(panel);
      members.forEach((m) => m.node.classList.toggle("kept", e.diseases.includes(m.disease)));
    } else if (e.agent === "search") {
      members = e.candidates.map((c) => Object.assign(card(c.disease), { disease: c.disease }));
      $("team").replaceChildren(...members.map((m) => m.node));
    } else if (e.agent === "reporter") {
      if (!reporter) {
        reporter = card("Reporter: compares the five reports");
        const holder = el("div");
        holder.append(reporter.node);
        $("report").append(holder);
      }
      if (e.phase === "call") {
        // The reporter's letters are shuffled, so show which card is which.
        const letters = [...e.prompt.matchAll(/^CANDIDATE ([A-E]): (.*)$/gm)];
        letters.forEach(([, letter, disease]) => {
          const member = members.find((m) => m.disease === disease);
          if (member) member.node.querySelector("h3").textContent = `${letter}. ${disease}`;
        });
        line(reporter, "Letters (shuffled order)", letters.map(([, letter, disease]) => `${letter} = ${disease}`).join(" · "));
      }
      exchange(reporter, e);
      if (e.phase === "reply") { reporter.node.classList.remove("busy"); reporter.state.textContent = "done"; }
    } else {
      const member = members[e.agent];
      if (e.phase === "call" || e.phase === "reply") exchange(member, e);
      else if (e.phase === "read") more(line(member, "Tool: case returned", `${e.case_id}, ${e.text.length} characters`), "The case (a different person)", e.text);
      else if (e.phase === "rejected") line(member, "Rejected", e.error);
      else {
        member.node.classList.remove("busy");
        member.state.textContent = e.finished ? "reported" : "no report";
        const item = line(member, "Report", e.summary || "No summary.");
        e.fits.forEach((q) => { const f = el("div", "finding"); f.append(el("q", "", q)); item.append(f); });
        if (e.against) item.append(el("p", "against", `Does not fit: ${e.against}`));
        if (e.quotes_dropped) item.append(el("p", "note", `${e.quotes_dropped} quote(s) not in the record were removed.`));
      }
    }
  }

  $("mgo").addEventListener("click", async () => {
    if (running) return;
    const chosen = $("mrecord").value, item = chosen === "" ? null : examples[chosen];
    const record = item ? item.fields : fields();
    running = true;
    reporter = null;
    members = [];
    $("mgo").disabled = true;
    $("team").replaceChildren();
    $("report").replaceChildren();
    $("mnote").textContent = "Searching, then running the agents…";
    const started = Date.now();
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
      $("mnote").textContent = `Finished in ${Math.round((Date.now() - started) / 1000)} s.`;
      if (item?.published) $("mnote").textContent += ` Published diagnosis of this example: ${item.published.disease}.`;
    } catch (error) {
      $("mnote").textContent = `Stopped: ${error.message}.`;
    } finally {
      running = false;
      $("mgo").disabled = false;
    }
  });
})();
