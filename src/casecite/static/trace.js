"use strict";
// The agent tab: shows each exchange between the program and the model. Uses el(), $ and fields() from app.js.
(() => {
  const NODES = [["start", "Search the cases"], ["decide", "Model picks a tool"], ["check", "Code checks the call"],
    ["act", "Tool runs"], ["guard", "Guardrails"]];
  const TOOLS = ["read_case", "finish"];
  let examples = [], running = false;

  NODES.forEach(([id, title]) => {
    const node = el("li");
    node.dataset.node = id;
    node.append(el("b", "", id), el("span", "", title));
    $("flow").append(node);
  });
  const light = (id) => document.querySelectorAll("#flow li").forEach((n) => n.classList.toggle("on", n.dataset.node === id));

  fetch("/api/examples").then((r) => r.json()).then((list) => {
    examples = list;
    list.forEach((item, i) => $("record").append(new Option(item.name, i)));
    if (list.length) $("record").value = "0";
  });

  // The conversation runs left to right: one column for the search, one per turn, one for the result.
  let column = null;
  function newColumn(title, cls = "") {
    column = el("div", `column ${cls}`);
    column.append(el("h3", "turn", title));
    $("chat").append(column);
  }
  const follow = () => $("chat").scrollTo({ left: $("chat").scrollWidth, behavior: "smooth" });

  function say(who, text, cls = "") {
    const box = el("div", `msg ${cls}`);
    box.append(el("span", "who", who), el("div", "", text));
    column.append(box);
    follow();
    return box;
  }

  function more(box, title, text, open = false) {
    const details = el("details");
    details.open = open;
    details.append(el("summary", "", title), el("pre", "", text));
    box.append(details);
  }

  const call = (tool, args) => `${tool}(${Object.entries(args || {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ")})`;

  // The JSON schema, rewritten as one line per tool and argument.
  function tools(schema) {
    const kind = (p) => (p.$ref ? kind(schema.$defs[p.$ref.split("/").pop()])
      : p.enum ? `one of: ${p.enum.join(" | ")}`
      : p.type === "array" ? `a list of up to ${p.maxItems}, each ${kind(p.items)}`
        : `text, up to ${p.maxLength} characters`);
    return (schema.anyOf || [schema]).map((option) => {
      const args = Object.entries(option.properties).filter(([name]) => name !== "tool" && name !== "thought");
      return [option.properties.tool.enum[0], ...args.map(([name, p]) => `    ${name}: ${kind(p)}`)].join("\n");
    }).join("\n\n");
  }

  function show(e) {
    if (e.type === "answer") {
      light("");
      if (!column.classList.contains("result-column")) newColumn("Result", "result-column");
      const box = say("Final answer", e.diseases.length ? e.diseases.join(" · ") : "No answer.", "good");
      box.append(el("div", "note", `Ended because: ${e.stopped}. Not ranked, not a diagnosis.`));
      if (e.summary) more(box, "Summary shown to the user", e.summary, true);
      if (e.quotes.length) more(box, "Quotes found word for word in the record", e.quotes.join("\n"), true);
      return;
    }
    if (e.type !== "trace") return;
    light(e.node);
    if (e.node === "start" && e.phase === "call") {
      newColumn("Search");
      say("Program → search", e.call, "right");
    }
    else if (e.node === "start") {
      const box = say("Search → program", `Five candidate diseases in ${e.seconds} s`);
      more(box, "What came back", e.shortlist.map((r) => `${r.disease}: ${r.cases.map((c) => `${c.id} (#${c.rank})`).join(", ")}`).join("\n"), true);
    } else if (e.node === "decide" && e.phase === "call") {
      newColumn(`Turn ${e.turn}`);
      const box = say("Program → model", "Here is the record and what happened so far. Choose one tool.", "right");
      TOOLS.forEach((t) => box.append(el("span", e.offered.includes(t) ? "chip" : "chip off", t)));
      if (e.why) box.append(el("div", "note", e.why));
      box.append(el("div", "note", Object.entries(e.letters).map(([k, v]) => `${k} = ${v}`).join(" · ")));
      more(box, "System prompt (role, tools, rules)", e.system);
      more(box, `User prompt: this case so far (${e.prompt.length} characters)`, e.prompt);
      more(box, "What the model is allowed to write", tools(e.schema));
      more(box, "The same as JSON schema", JSON.stringify(e.schema));
    } else if (e.node === "decide") {
      let reply = {};
      try { reply = JSON.parse(e.reply); } catch { /* shown raw below */ }
      const { thought, tool, ...args } = reply;
      const box = say("Model → program", thought ? `“${thought}”` : "(unreadable reply)");
      if (tool) box.append(el("pre", "", call(tool, args)));
      const tokens = e.tokens.prompt_tokens ? `, ${e.tokens.prompt_tokens} tokens in, ${e.tokens.completion_tokens} out` : "";
      box.append(el("div", "note", `${e.seconds} s${tokens}`));
      more(box, "Raw reply", e.reply);
    } else if (e.node === "check") {
      say("Code check", e.ok ? `Accepted: ${e.tool}` : `Rejected: ${e.error}. Nothing runs.`, e.ok ? "good" : "bad");
    } else if (e.node === "act" && e.phase === "call") {
      const box = say("Program → tool", "", "right");
      box.append(el("pre", "", call(e.tool, e.args)), el("div", "note", `Inside: ${e.call}`));
    } else if (e.node === "act") {
      const box = say("Tool → program", `${e.tool} answered in ${e.seconds} s`);
      box.append(el("pre", "", e.result));
    } else if (e.node === "guard") {
      newColumn("Result", "result-column");
      const dropped = e.quotes_dropped.length + e.sentences_dropped.length;
      const box = say("Guardrails", dropped ? `Removed ${e.quotes_dropped.length} quote(s) not in the record and ${e.sentences_dropped.length} overconfident sentence(s).` : "Nothing removed.", dropped ? "bad" : "good");
      if (e.quotes_dropped.length) more(box, "Removed quotes", e.quotes_dropped.join("\n"), true);
      if (e.sentences_dropped.length) more(box, "Removed sentences", e.sentences_dropped.join("\n"), true);
      more(box, "What the model asked to show", JSON.stringify(e.asked, null, 1));
    }
  }

  $("go").addEventListener("click", async () => {
    if (running) return;
    const chosen = $("record").value, record = chosen === "" ? fields() : examples[chosen].fields;
    running = true;
    $("go").disabled = true;
    $("chat").replaceChildren();
    column = null;
    $("tracenote").textContent = "Running…";
    try {
      const response = await fetch("/api/investigate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ fields: record }) });
      if (!response.ok) throw new Error(chosen === "" ? "enter a record on the Search tab first" : "the server could not start the agent");
      const reader = response.body.getReader(), decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
        const lines = buffer.split("\n");
        buffer = lines.pop();
        lines.forEach((line) => {
          const event = JSON.parse(line);
          if (event.type === "error") throw new Error(event.detail);
          show(event);
        });
        if (done) break;
      }
      $("tracenote").textContent = "Finished.";
    } catch (error) {
      light("");
      $("tracenote").textContent = `Stopped: ${error.message}.`;
    } finally {
      running = false;
      $("go").disabled = false;
    }
  });
})();
