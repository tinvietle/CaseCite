"use strict";
// Uses el(), $ and fields() from app.js.
(() => {
  const canvas = $("canvas"), ctx = canvas.getContext("2d"), tip = $("tip");
  let data = null, view = { scale: 1, x: 0, y: 0 }, selected = null, query = null, drag = null;
  let turn = { yaw: 0.6, pitch: 0.35 };
  // Motion: "grow" spreads the dots out from the middle, "reach" draws the neighbour lines outwards.
  let grow = 1, reach = 1, frame = 0, pulse = 0;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  function animate(set, ms) {
    cancelAnimationFrame(frame);
    if (still) { set(1); return draw(); }
    let start = null;
    const tick = (now) => {
      start ??= now;
      const t = Math.min(1, (now - start) / ms);
      set(1 - (1 - t) ** 3);
      draw();
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
  }
  const spread = () => { grow = 0; reach = 1; animate((t) => { grow = t; }, 900); };
  const solid = () => $("dims").value === "3";

  const hue = new Map();
  const siteHue = new Map();
  const bySite = () => $("colourby").value === "site";
  const colour = (node, alpha = 0.8) => {
    if (!bySite()) return `hsl(${hue.get(node.group)} 65% 52% / ${alpha})`;
    return siteHue.has(node.site) ? `hsl(${siteHue.get(node.site)} 70% 50% / ${alpha})` : `hsl(225 8% 60% / ${alpha * 0.5})`;
  };
  const screen = (p) => {
    const size = Math.min(canvas.clientWidth, canvas.clientHeight) - 40;
    let u = p.x, v = 1 - p.y, depth = 0;
    if (solid()) {
      // turn around the vertical axis, then tilt; depth is only used for drawing order and dot size
      const [a, b, c] = p.p3, cy = Math.cos(turn.yaw), sy = Math.sin(turn.yaw), cp = Math.cos(turn.pitch), sp = Math.sin(turn.pitch);
      const x = a * cy + c * sy, z = c * cy - a * sy;
      u = 0.5 + x * 0.85;
      v = 0.5 - (b * cp - z * sp) * 0.85;
      depth = b * sp + z * cp;
    }
    u = 0.5 + (u - 0.5) * grow;
    v = 0.5 + (v - 0.5) * grow;
    return [(canvas.clientWidth - size) / 2 + u * size * view.scale + view.x, 20 + v * size * view.scale + view.y, depth];
  };

  function dot(p, radius, fill, ring) {
    const [x, y, depth] = screen(p);
    ctx.beginPath();
    ctx.arc(x, y, radius * (1 + depth * 0.7), 0, 2 * Math.PI);
    ctx.fillStyle = fill;
    ctx.fill();
    if (ring) { ctx.lineWidth = 2; ctx.strokeStyle = ring; ctx.stroke(); }
  }

  function draw() {
    if (!data || $("map").hidden) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = canvas.clientWidth * ratio;
    canvas.height = canvas.clientHeight * ratio;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const chosen = $("group").value, ink = getComputedStyle(document.body).color;
    (solid() ? [...data.nodes].sort((a, b) => screen(a)[2] - screen(b)[2]) : data.nodes).forEach((n) => dot(n, chosen && n.group === chosen ? 4.5 : 3,
      chosen && n.group !== chosen ? "hsl(225 10% 60% / 0.18)" : colour(n)));
    const link = (from, to) => {
      const [x1, y1] = screen(from), [x2, y2] = screen(to);
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 + (x2 - x1) * reach, y1 + (y2 - y1) * reach);
      ctx.lineWidth = 1; ctx.strokeStyle = "hsl(243 60% 60% / 0.55)"; ctx.stroke();
    };
    if (selected !== null) {
      const node = data.nodes[selected];
      node.near.forEach(([i]) => link(node, data.nodes[i]));
      node.near.forEach(([i]) => dot(data.nodes[i], 5, colour(data.nodes[i], 1), ink));
      dot(node, 8, colour(node, 1), ink);
    }
    if (query) {
      query.near.forEach((i) => link(query, data.nodes[i]));
      query.near.forEach((i) => dot(data.nodes[i], 5, colour(data.nodes[i], 1), ink));
      const [qx, qy] = screen(query);
      ctx.beginPath();
      ctx.arc(qx, qy, 10 + pulse * 22, 0, 2 * Math.PI);
      ctx.lineWidth = 3; ctx.strokeStyle = `hsl(45 95% 50% / ${1 - pulse})`; ctx.stroke();
      dot(query, 10, "hsl(45 95% 55%)", ink);
    }
  }

  function at(event) {
    const box = canvas.getBoundingClientRect(), mx = event.clientX - box.left, my = event.clientY - box.top;
    let best = null, distance = 64;
    data.nodes.forEach((n, i) => {
      const [x, y] = screen(n), d = (x - mx) ** 2 + (y - my) ** 2;
      if (d < distance) { best = i; distance = d; }
    });
    return [best, mx, my];
  }

  function overview() {
    const percent = (v) => `${Math.round(v * 100)}%`;
    $("side").replaceChildren(el("h2", "", "How well do diseases cluster?"),
      el("p", "", `Of each case's ${data.k} nearest neighbours, ${percent(data.overall.group)} share its broad group and ${percent(data.overall.class_key)} its specific disease.`),
      el("p", "note", "Measured in the full embedding, not on the flat picture. Click a group to highlight it, or a dot to see its neighbours."));
    data.groups.forEach((g) => {
      const row = el("button", "grouprow");
      row.type = "button";
      row.append(el("span", "", `${g.name} (${g.cases})`), el("b", "", percent(g.purity)));
      row.addEventListener("click", () => { $("group").value = g.name; draw(); });
      $("side").append(row);
    });
  }

  function siteTable() {
    const percent = (v) => `${Math.round(v * 100)}%`;
    const table = el("div");
    Object.entries(data.compare).forEach(([name, row]) => {
      const line = el("div", "grouprow");
      line.append(el("span", "", name), el("b", "", `${percent(row.share)} vs ${percent(row.chance)}`));
      table.append(line);
    });
    $("side").replaceChildren(el("h2", "", "Do cases group by body site?"),
      el("p", "", `Share of ${data.k} nearest neighbours with the same label, against random chance:`), table,
      el("p", "note", "Body sites come from simple keyword rules on the same text that is embedded, so some agreement is expected."));
    Object.entries(data.sites).sort((a, b) => b[1] - a[1]).forEach(([site, count]) => {
      const line = el("div", "grouprow"), key = el("span", "", `${site} (${count})`);
      const swatch = el("i", "swatch");
      swatch.style.background = siteHue.has(site) ? `hsl(${siteHue.get(site)} 70% 50%)` : "hsl(225 8% 60%)";
      line.append(key, swatch);
      $("side").append(line);
    });
  }

  function beat(now) {
    pulse = (now % 1400) / 1400;
    if (query && !$("map").hidden) draw();
    if (query) requestAnimationFrame(beat);
  }

  function choose(index) {
    selected = index;
    if (index === null) { if (bySite()) siteTable(); else overview(); return draw(); }
    const node = data.nodes[index], list = el("ol"), back = el("button", "why", "Back to groups");
    back.type = "button";
    back.addEventListener("click", () => choose(null));
    const source = el("a", "", node.title || node.id);
    if (node.link.startsWith("https://")) { source.href = node.link; source.target = "_blank"; source.rel = "noopener"; }
    node.near.forEach(([i, similarity]) => {
      const other = data.nodes[i], item = el("li"), jump = el("button", "", `${other.disease}${other.group === node.group ? "" : ` (${other.group})`}`);
      jump.type = "button";
      jump.addEventListener("click", () => choose(i));
      item.append(jump, el("span", "tag", ` · similarity ${similarity}`));
      list.append(item);
    });
    $("side").replaceChildren(back, el("h2", "", node.disease), el("p", "tag", `${node.group} · ${node.site}`), source,
      el("p", "", "Nearest cases from other papers:"), list);
    animate((t) => { reach = t; grow = 1; }, 500);
  }

  async function load() {
    if (data) return spread();
    const response = await fetch("/api/map");
    if (!response.ok) { $("mapnote").textContent = "No map yet. Run scripts/make_map.py, then reload."; return; }
    data = await response.json();
    const names = data.groups.map((g) => g.name).sort();
    Object.keys(data.sites).filter((s) => s !== "No clear site").forEach((s, i) => siteHue.set(s, i * 40));
    names.forEach((name, i) => { hue.set(name, Math.round((i * 137.5) % 360)); $("group").append(new Option(name, name)); });
    $("mapnote").textContent = `${data.nodes.length} train cases. Close dots are usually similar, but the flat picture distorts distances.`;
    overview();
    spread();
  }

  document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t === tab));
    $("search").hidden = tab.dataset.tab !== "search";
    $("map").hidden = tab.dataset.tab !== "map";
    $("trace").hidden = tab.dataset.tab !== "trace";
    $("multi").hidden = tab.dataset.tab !== "multi";
    $("library").hidden = tab.dataset.tab !== "library";
    if (tab.dataset.tab === "library") refreshLibrary();
    if (tab.dataset.tab === "map") load();
  }));

  $("locate").addEventListener("click", async () => {
    $("locate").disabled = true;
    $("mapnote").textContent = "Embedding the record…";
    try {
      const { nearest } = await post("/api/locate", { fields: fields() });
      const near = nearest.map((id) => data.nodes.findIndex((n) => n.id === id)).filter((i) => i >= 0);
      // The record is not re-projected: it is drawn in the middle of its 10 nearest cases.
      const middle = (key) => near.map((i) => data.nodes[i][key]).sort((a, b) => a - b)[Math.floor(near.length / 2)];
      const centre = [0, 1, 2].map((k) => near.map((i) => data.nodes[i].p3[k]).sort((a, b) => a - b)[Math.floor(near.length / 2)]);
      query = { x: middle("x"), y: middle("y"), p3: centre, near };
      $("mapnote").textContent = "Yellow dot: your record, placed at the middle of its 10 nearest cases.";
      if (!still) requestAnimationFrame(beat);
      animate((t) => { reach = t; grow = 1; }, 700);
    } catch (error) {
      $("mapnote").textContent = `Could not place the record: ${error.message}.`;
    }
    $("locate").disabled = false;
    draw();
  });
  $("group").addEventListener("change", draw);
  $("dims").addEventListener("change", () => {
    view = { scale: 1, x: 0, y: 0 };
    if (data) {
      const kept = data.preserved[`${$("dims").value}d`];
      $("mapnote").textContent = `This view keeps ${Math.round(kept * 100)}% of each case's true 10 nearest neighbours close.`
        + (solid() ? " Drag to rotate, Shift-drag to move, scroll to zoom." : "");
    }
    spread();
  });
  $("colourby").addEventListener("change", () => choose(null));
  $("reset").addEventListener("click", () => { view = { scale: 1, x: 0, y: 0 }; query = null; $("group").value = ""; choose(null); });
  canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, moved: false, pan: e.shiftKey }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!data) return;
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
      if (drag.moved) {
        if (solid() && !drag.pan) {
          turn = { yaw: turn.yaw + dx * 0.008, pitch: Math.max(-1.5, Math.min(1.5, turn.pitch + dy * 0.008)) };
        } else { view.x += dx; view.y += dy; }
        drag.x = e.clientX; drag.y = e.clientY; draw();
      }
      return;
    }
    const [i, mx, my] = at(e);
    tip.hidden = i === null;
    if (i !== null) {
      tip.textContent = `${data.nodes[i].disease} · ${data.nodes[i].group}`;
      tip.style.left = `${Math.min(mx + 12, canvas.clientWidth - 270)}px`;
      tip.style.top = `${my + 12}px`;
    }
  });
  canvas.addEventListener("pointerup", (e) => { if (data && drag && !drag.moved) choose(at(e)[0]); drag = null; });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (!data) return;
    const box = canvas.getBoundingClientRect(), mx = e.clientX - box.left, my = e.clientY - box.top;
    const size = Math.min(canvas.clientWidth, canvas.clientHeight) - 40;
    const ox = (canvas.clientWidth - size) / 2, oy = 20;
    const next = Math.min(20, Math.max(1, view.scale * (e.deltaY < 0 ? 1.2 : 1 / 1.2))), f = next / view.scale;
    view = { scale: next, x: mx - ox - (mx - ox - view.x) * f, y: my - oy - (my - oy - view.y) * f };
    draw();
  }, { passive: false });
  window.addEventListener("resize", draw);
})();
