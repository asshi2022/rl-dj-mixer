"use strict";

const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const NAMES = {
  "agent awr+ppo": "Agent: imitation, then PPO",
  "agent awr": "Agent: imitation only",
  "agent ppo": "Agent: PPO from scratch",
  "agent awr+ppo, foreign context": "Agent shown other songs",
  "one random recipe": "One random recipe",
  "crossfade": "Plain crossfade",
  "DJ rules": "DJ rules",
  "best of 10 random": "Best of 10 random",
  "best of 30 random": "Best of 30 random",
};

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function shape(tag, attributes, text) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

const sentence = (name) => name[0].toUpperCase() + name.slice(1).replaceAll("_", " ");

// ---------------------------------------------------------------- one tooltip for all charts

function tip(event, text) {
  const box = $("tip");
  box.hidden = !text;
  if (!text) return;
  box.textContent = text;
  const x = Math.min(event.clientX + 14, window.innerWidth - box.offsetWidth - 8);
  const y = event.clientY + 18 + box.offsetHeight > window.innerHeight ? event.clientY - box.offsetHeight - 12 : event.clientY + 18;
  box.style.left = `${x}px`;
  box.style.top = `${y}px`;
}

function hover(node, text) {
  node.onpointermove = (event) => tip(event, text);
  node.onpointerleave = () => tip(null, "");
  return node;
}

function ticks(low, high, count = 5) {
  const rough = (high - low) / count, power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * power).find((s) => s >= rough);
  const out = [];
  for (let v = Math.ceil(low / step - 1e-9) * step; v <= high + step * 1e-6; v += step) out.push(Number(v.toFixed(6)));
  return out;
}

// ---------------------------------------------------------------- charts

/** Horizontal rows: a dot (with an interval or single runs) or a bar from zero. */
function rowChart(id, rows, { bars = false, digits = 2, label = 190 } = {}) {
  const svg = $(id), width = 560, right = 56, step = 30, top = 6;
  const all = rows.flatMap((r) => [r.value, ...(r.interval || []), ...(r.runs || [])]);
  const high = Math.max(...all), low = bars ? Math.min(0, ...all) : Math.min(...all);
  const pad = (high - low) * 0.06, from = bars ? low : low - pad, to = high + pad;
  const x = (v) => label + ((v - from) / (to - from)) * (width - label - right);
  const bottom = top + rows.length * step;
  const drawing = [];
  for (const t of ticks(from, to)) {
    drawing.push(shape("line", { class: "grid", x1: x(t), x2: x(t), y1: top, y2: bottom }));
    drawing.push(shape("text", { x: x(t), y: bottom + 18, "text-anchor": "middle" }, t));
  }
  rows.forEach((r, k) => {
    const y = top + k * step + step / 2, kind = r.main ? "mark main" : "mark";
    drawing.push(shape("text", { x: label - 12, y: y + 5, "text-anchor": "end", class: r.main ? "strong" : "" }, r.name));
    if (bars) {
      drawing.push(shape("rect", { class: kind, x: x(Math.min(0, r.value)), y: y - 8, width: Math.max(1, Math.abs(x(r.value) - x(0))), height: 16, rx: 2 }));
    } else {
      if (r.interval) drawing.push(shape("line", { class: r.main ? "range main" : "range", x1: x(r.interval[0]), x2: x(r.interval[1]), y1: y, y2: y }));
      for (const v of r.runs || []) drawing.push(shape("circle", { class: "run", cx: x(v), cy: y, r: 3 }));
      drawing.push(shape("circle", { class: kind, cx: x(r.value), cy: y, r: 6 }));
    }
    drawing.push(shape("text", { x: width - 4, y: y + 5, "text-anchor": "end", class: r.main ? "strong" : "" }, r.value.toFixed(digits)));
    const spread = r.interval ? `, 95% interval ${r.interval.map((v) => v.toFixed(digits)).join(" to ")}`
      : r.runs ? `, single runs ${r.runs.map((v) => v.toFixed(digits)).join(", ")}` : "";
    drawing.push(hover(shape("rect", { class: "hit", x: 0, y: y - step / 2, width, height: step }), `${r.name}: ${r.value.toFixed(digits)}${spread}`));
  });
  svg.setAttribute("viewBox", `0 0 ${width} ${bottom + 26}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", rows.map((r) => `${r.name} ${r.value.toFixed(digits)}`).join(", "));
  svg.replaceChildren(...drawing);
}

/** Lines: [{name, points: [[x, y]], kind: "a" | "b" | "quiet", label}]. */
function lineChart(id, lines, { xName, yName, width = 560, height = 320, domain, xTicks, format = (v) => v.toFixed(2) }) {
  const svg = $(id), left = 50, right = 16, top = 10, bottom = height - 46;
  const points = lines.flatMap((l) => l.points);
  const span = (k) => { const v = points.map((p) => p[k]); return [Math.min(...v), Math.max(...v)]; };
  const [x0, x1] = domain ? domain[0] : span(0);
  let [y0, y1] = domain ? domain[1] : span(1);
  if (!domain) { const pad = (y1 - y0) * 0.06 || 1; y0 -= pad; y1 += pad; }
  const x = (v) => left + ((v - x0) / (x1 - x0)) * (width - left - right);
  const y = (v) => bottom - ((v - y0) / (y1 - y0)) * (bottom - top);
  const drawing = [];
  for (const t of ticks(y0, y1)) {
    drawing.push(shape("line", { class: "grid", x1: left, x2: width - right, y1: y(t), y2: y(t) }));
    drawing.push(shape("text", { x: left - 8, y: y(t) + 5, "text-anchor": "end" }, t));
  }
  for (const t of xTicks || ticks(x0, x1)) drawing.push(shape("text", { x: x(t), y: bottom + 20, "text-anchor": "middle" }, t.toLocaleString("en")));
  drawing.push(shape("text", { x: (left + width - right) / 2, y: height - 6, "text-anchor": "middle" }, xName));
  for (const l of lines) {
    drawing.push(shape("path", { class: `line ${l.kind}`, d: `M${l.points.map((p) => `${x(p[0]).toFixed(1)} ${y(p[1]).toFixed(1)}`).join("L")}` }));
    if (l.dots) for (const p of l.points) drawing.push(shape("circle", { class: `dot ${l.kind}`, cx: x(p[0]), cy: y(p[1]), r: 4 }));
  }
  const focus = shape("circle", { class: "focus", r: 5, visibility: "hidden" });
  const area = shape("rect", { class: "hit", x: left, y: top, width: width - left - right, height: bottom - top });
  area.onpointermove = (event) => {
    const box = svg.getBoundingClientRect(), k = width / box.width;
    const px = (event.clientX - box.left) * k, py = (event.clientY - box.top) * k;
    let best = null;
    for (const l of lines) for (const p of l.points) {
      const far = (x(p[0]) - px) ** 2 + (y(p[1]) - py) ** 2;
      if (!best || far < best.far) best = { far, l, p };
    }
    focus.setAttribute("cx", x(best.p[0]));
    focus.setAttribute("cy", y(best.p[1]));
    focus.setAttribute("visibility", "visible");
    tip(event, `${best.l.name}: ${yName} ${format(best.p[1])}, ${xName.toLowerCase()} ${best.p[0].toLocaleString("en")}`);
  };
  area.onpointerleave = () => { focus.setAttribute("visibility", "hidden"); tip(null, ""); };
  drawing.push(focus, area);
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `${yName} by ${xName.toLowerCase()}: ${lines.map((l) => l.name).join(", ")}`);
  svg.replaceChildren(...drawing);
  const seen = new Set();
  const legend = el("div", { className: "legend" });
  for (const l of lines) {
    if (seen.has(l.label || l.name)) continue;
    seen.add(l.label || l.name);
    legend.append(el("span", {}, el("i", { className: `key ${l.kind}` }), l.label || l.name));
  }
  svg.before(legend);
}

function table(node, caption, head, rows) {
  node.replaceChildren(el("caption", { textContent: caption }),
    el("thead", {}, el("tr", {}, ...head.map((h) => el("th", { scope: "col", textContent: h })))),
    el("tbody", {}, ...rows.map((row) => el("tr", { className: row.main ? "main" : "" },
      ...row.cells.map((c, k) => el(k ? "td" : "th", { textContent: c, ...(k ? {} : { scope: "row" }) }))))));
}

// ---------------------------------------------------------------- the page

function show({ dataset, classifier, agent, extra }) {
  const variant = agent.chosen.replace(/_\d+$/, "");
  const skip = (name) => name.endsWith("foreign context") && name !== `agent ${variant}, foreign context`;
  const methods = Object.entries(agent.methods).filter(([name]) => !skip(name)).map(([name, m]) => ({
    name: name.endsWith("foreign context") ? "Agent shown other songs" : NAMES[name] || sentence(name),
    value: m.reward, interval: m.reward_95, runs: m.seeds, main: name === `agent ${variant}`,
  })).sort((p, q) => q.value - p.value);
  rowChart("methods-chart", methods);

  const rules = agent.methods["DJ rules"], mine = agent.methods[`agent ${variant}`];
  $("agent-words").textContent = `On ${agent.pairs} pairs of songs by artists it never met, the agent's first and only recipe earns ${mine.reward.toFixed(2)} points on average. Written DJ rules earn ${rules.reward.toFixed(2)}, the best of 30 random recipes ${agent.methods["best of 30 random"].reward.toFixed(2)}.`
    + (extra ? ` A decision takes ${extra.decision_ms.toFixed(1)} ms.` : "");

  if (extra) {
    const line = (name, kind, values) => ({ name, kind, dots: true, points: Object.entries(values).map(([k, v]) => [Number(k), v]) });
    lineChart("tries-chart", [line("Agent", "a", extra.best_of_agent), line("Random recipes", "b", extra.best_of_random)],
      { xName: "Tries per pair", yName: "points", height: 300, xTicks: [1, 5, 10, 20, 30] });
  } else {
    $("tries-chart").closest("figure").hidden = true;
  }
  lineChart("curve-chart", Object.entries(agent.curves).map(([name, points]) => {
    const warm = name.startsWith("awr");
    return { name: `${warm ? "Started from imitation" : "Started from zero"}, run ${Number(name.split("_")[1]) + 1}`,
             label: warm ? "Started from imitation" : "Started from zero", kind: warm ? "a" : "b", points };
  }), { xName: "Transitions rendered for training", yName: "points", width: window.innerWidth < 720 ? 560 : 1080, height: 340 });

  const best = classifier.models[classifier.chosen].test;
  const percent = (v) => `${(v * 100).toFixed(1)}%`;
  $("classifier-words").textContent = `A pair fits when the best of 30 random recipes earns more than ${classifier.threshold_reward.toFixed(2)} points. The chosen model, ${classifier.chosen}, gets ${percent(best.accuracy)} of ${classifier.n[2]} unseen pairs right.`;
  table($("classifier-table"), "Scores on the test songs", ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC AUC", "95% interval"],
    Object.entries(classifier.models).map(([name, m]) => ({ main: name === classifier.chosen,
      cells: [sentence(name), ...["accuracy", "precision", "recall", "f1", "roc_auc"].map((k) => m.test[k].toFixed(3)), m.test_auc_95.map((v) => v.toFixed(3)).join(" to ")] })));
  const roc = (name, kind, label) => ({ name: label, kind, points: classifier.models[name].roc[0].map((v, k) => [v, classifier.models[name].roc[1][k]]) });
  lineChart("roc-chart", [roc(classifier.chosen, "a", sentence(classifier.chosen)), roc("pre-score rule", "b", "Rule without learning"),
    { name: "Guessing", kind: "quiet", points: [[0, 0], [1, 1]] }],
  { xName: "False alarms", yName: "found", domain: [[0, 1], [0, 1]], height: 400 });
  rowChart("importance-chart", Object.entries(classifier.importance).map(([name, value]) => ({ name: sentence(name), value })), { bars: true, digits: 3 });
  const [[tn, fp], [fn, tp]] = best.confusion;
  table($("confusion-table"), "Right and wrong answers of the chosen model", ["", "Model says it fits", "Model says it does not"],
    [{ cells: ["Really fits", tp, fn] }, { cells: ["Does not fit", fp, tn] }]);

  const genres = Object.entries(dataset.genres).map(([g, n]) => `${g} ${n}`).join(", ");
  $("dataset-words").textContent = `${dataset.tracks} songs by ${dataset.artists} artists from the Free Music Archive: ${genres}. ${dataset.rejected} more were rejected during cleaning. ${dataset.split.train} songs were used for training, ${dataset.split.val} for validation, ${dataset.split.test} for the test, and no artist is in two parts.`;
  $("note").hidden = true;
  $("report").hidden = false;
}

fetch("/api/results").then((answer) => answer.json()).then((data) => {
  if (data.agent) show(data);
  else $("note").textContent = "There are no results yet. Train the models first: python -m highlights_detector.ml.night";
}).catch((error) => {
  console.error(error);
  $("note").textContent = "The results could not be shown. Check that the mixer is running and reload the page.";
});
