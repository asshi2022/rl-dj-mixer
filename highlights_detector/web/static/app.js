"use strict";

const $ = (id) => document.getElementById(id);
const LEAD_IN_S = 8; // "Hear the transition" starts this long before it

const chosen = { a: null, b: null };
let source = "youtube";
let listed = []; // tracks in the list now
let request = 0; // only the newest search may fill the list
let job = null; // the mix on screen
let busy = false;

// ---------------------------------------------------------------- helpers

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function clock(seconds) {
  const s = Math.max(0, Math.floor(seconds || 0));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

async function api(url, options) {
  let answer;
  try {
    answer = await fetch(url, options);
  } catch {
    throw Object.assign(new Error("The mixer is not running. Start it again in the terminal."), { offline: true });
  }
  const data = await answer.json().catch(() => ({}));
  if (!answer.ok) {
    const text = typeof data.detail === "string" ? data.detail : "Something went wrong. Details are in the server window.";
    throw Object.assign(new Error(text), { status: answer.status });
  }
  return data;
}

function showError(text) {
  $("error").textContent = text || "";
  $("error").hidden = !text;
}

const same = (x, y) => Boolean(x && y && x.source === y.source && x.id === y.id);
const byline = (t) => [t.channel, t.duration && clock(t.duration)].filter(Boolean).join(", ");

// ---------------------------------------------------------------- tracks A and B

function drawSlots() {
  for (const side of ["a", "b"]) {
    const track = chosen[side];
    const empty = side === "a" ? "The mix starts with this song" : "The mix ends with this song";
    $(`slot-${side}`).replaceChildren(
      el("span", { className: "letter", textContent: side.toUpperCase() }),
      el("div", { className: "words" },
        el("div", { className: "title", textContent: track ? track.title : empty }),
        el("div", { className: "by", textContent: track ? byline(track) : "" })),
    );
  }
  const missing = ["a", "b"].filter((side) => !chosen[side]);
  $("make").disabled = busy || missing.length > 0;
  $("swap").disabled = busy || missing.length === 2;
  $("hint").hidden = busy || missing.length === 0;
  $("hint").textContent = missing.length === 2
    ? "Pick track A and track B from the list below."
    : `Now pick track ${(missing[0] || "").toUpperCase()}.`;
  for (const button of document.querySelectorAll("#list .set button")) {
    button.setAttribute("aria-pressed", same(chosen[button.dataset.side], listed[button.dataset.index]));
  }
}

function prepare(track) {
  // the server downloads and analyses the song while the other one is being chosen
  const { source, id } = track;
  api("/api/prepare", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ source, id }),
  }).catch(() => {}); // the mix itself reports problems
}

function choose(side, track) {
  const other = side === "a" ? "b" : "a";
  if (same(chosen[other], track)) chosen[other] = chosen[side]; // the song moves over
  chosen[side] = track;
  prepare(track);
  drawSlots();
  if (source === "advice" && side === "a") find();
}

$("swap").onclick = () => {
  [chosen.a, chosen.b] = [chosen.b, chosen.a];
  drawSlots();
};

// ---------------------------------------------------------------- finding songs

function drawList(tracks) {
  listed = tracks;
  $("list").replaceChildren(...tracks.map((track, index) => {
    const youtube = track.source === "youtube";
    const title = youtube
      ? el("a", { className: "title", textContent: track.title, target: "_blank", rel: "noopener",
                  href: `https://www.youtube.com/watch?v=${track.id}` })
      : el("div", { className: "title", textContent: track.title });
    const set = ["a", "b"].map((side) => {
      const button = el("button", { className: `set-${side}`, type: "button", textContent: `Set as ${side.toUpperCase()}` });
      button.dataset.side = side;
      button.dataset.index = index;
      button.setAttribute("aria-label", `Set ${track.title} as track ${side.toUpperCase()}`);
      button.onclick = () => choose(side, track);
      return button;
    });
    const row = el("li", {},
      el("div", { className: "words" }, title, el("div", { className: "by", textContent: byline(track) })),
      ...(track.chance === undefined ? [] : [el("div", { className: "chance", textContent: `${Math.round(track.chance * 100)}% match` })]),
      el("div", { className: "set" }, ...set));
    if (youtube) row.prepend(el("img", { src: `https://i.ytimg.com/vi/${track.id}/mqdefault.jpg`, alt: "", loading: "lazy" }));
    return row;
  }));
  drawSlots();
}

async function find() {
  const mine = ++request;
  const query = $("query").value.trim();
  const local = source === "local";
  if (source === "advice") return advise(mine);
  if (!local && !query) {
    drawList([]);
    $("note").textContent = "Search by song name, or paste a link to a video.";
    return;
  }
  $("note").textContent = local ? "Looking through your files…" : "Searching YouTube…";
  try {
    const found = await api(`/api/${local ? "library" : "search"}?q=${encodeURIComponent(query)}`);
    if (mine !== request) return;
    drawList(found.tracks);
    if (!found.tracks.length) {
      $("note").textContent = local && !query ? "No audio files yet. Add one to start." : "Nothing found. Try other words.";
    } else if (local && found.total > found.tracks.length) {
      $("note").textContent = `Showing ${found.tracks.length} of ${found.total} files. Search to narrow them down.`;
    } else {
      $("note").textContent = "";
    }
  } catch (error) {
    if (mine !== request) return;
    drawList([]);
    $("note").textContent = error.message;
  }
}

async function advise(mine) {
  drawList([]);
  const a = chosen.a;
  if (!a) {
    $("note").textContent = "Pick track A first. Then this list shows which of the prepared songs suit it.";
    return;
  }
  try {
    for (;;) {
      const found = await api(`/api/suggest?source=${a.source}&id=${encodeURIComponent(a.id)}`);
      if (mine !== request) return;
      if (found.ready) {
        drawList(found.tracks);
        $("note").textContent = found.tracks.length
          ? "Prepared songs that should join A best. The match is the classifier's estimate."
          : "There are no prepared songs on this computer.";
        return;
      }
      $("note").textContent = "Listening to track A. This takes up to a minute.";
      await new Promise((next) => setTimeout(next, 1000));
      if (mine !== request) return;
    }
  } catch (error) {
    if (mine === request) $("note").textContent = error.message;
  }
}

function look(where) {
  source = where;
  const local = where === "local";
  for (const name of ["youtube", "local", "advice"]) $(`from-${name}`).setAttribute("aria-pressed", name === where);
  $("find").hidden = where === "advice";
  $("query").placeholder = local ? "Song or artist" : "Song name or YouTube link";
  $("query").setAttribute("aria-label", $("query").placeholder);
  $("query").value = "";
  $("upload").hidden = !local;
  drawList([]);
  find();
}

$("from-youtube").onclick = () => look("youtube");
$("from-local").onclick = () => look("local");
$("from-advice").onclick = () => look("advice");
$("find").onsubmit = (event) => {
  event.preventDefault();
  find();
};

$("upload").querySelector("input").onchange = async (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  const body = new FormData();
  body.append("file", file);
  $("note").textContent = `Adding ${file.name}…`;
  try {
    await api("/api/upload", { method: "POST", body });
    if (source !== "local") return;
    $("query").value = "";
    await find(); // the newest file comes first
  } catch (error) {
    $("note").textContent = error.message;
  }
};

// ---------------------------------------------------------------- making the mix

function setBusy(value) {
  busy = value;
  $("work").hidden = !value;
  drawSlots();
}

function drawProgress(state, since) {
  const percent = Math.round(state.progress * 100);
  $("stage").textContent = state.stage;
  $("elapsed").textContent = clock((Date.now() - since) / 1000);
  const bar = document.querySelector(".bar");
  bar.firstElementChild.style.width = `${percent}%`;
  bar.setAttribute("aria-valuenow", percent);
}

async function follow(id) {
  let since = Date.now();
  setBusy(true);
  for (;;) {
    let state;
    try {
      state = await api(`/api/mixes/${id}`);
    } catch (error) {
      setBusy(false);
      if (!error.offline) history.replaceState(null, "", location.pathname);
      showError(error.message);
      return;
    }
    if (state.started) since = state.started * 1000;
    if (state.status === "done") {
      setBusy(false);
      showMix(state);
      return;
    }
    if (state.status === "error") {
      setBusy(false);
      history.replaceState(null, "", location.pathname);
      showError(state.error);
      return;
    }
    drawProgress(state, since);
    await new Promise((next) => setTimeout(next, 700));
  }
}

const method = () => ($("methods").hidden ? "search" : document.querySelector("#methods input:checked").value);

$("make").onclick = async () => {
  showError("");
  audio.pause();
  $("result").hidden = true;
  setBusy(true);
  drawProgress({ stage: "Starting", progress: 0 }, Date.now());
  const pick = ({ source, id, title, channel, duration }) => ({ source, id, title, channel, duration });
  try {
    const { id } = await api("/api/mixes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ a: pick(chosen.a), b: pick(chosen.b), method: method() }),
    });
    history.replaceState(null, "", `#mix=${id}`);
    follow(id);
  } catch (error) {
    setBusy(false);
    showError(error.message);
  }
};

// ---------------------------------------------------------------- player

const audio = $("audio");
const wave = $("wave");

function facts(mix) {
  const shift = mix.key_shift;
  const steps = Math.abs(shift) === 1 ? "1 semitone" : `${Math.abs(shift)} semitones`;
  return [
    `A plays at ${mix.a.bpm} BPM in ${mix.a.key}, B at ${mix.b.bpm} BPM in ${mix.b.key}.`,
    `The transition starts at ${clock(mix.transition_start)} and lasts ${mix.bars} bars.`,
    mix.beatmatched ? "The beats are matched." : "The tempos are too far apart to match, so it is a short blend.",
    shift ? `B is moved ${shift > 0 ? "up" : "down"} ${steps} to fit A.` : "",
  ].filter(Boolean).join(" ");
}

const PARTS = { vocals: "Vocals", drums: "Drums", bass: "Bass", other: "The rest" };
const SCORES = { // reward parts in words: [name, true when a high value is bad]
  vocal_overlap_penalty: ["Two voices at once", true],
  bass_overlap_penalty: ["Two basses at once", true],
  harmonic_clash_penalty: ["Notes that clash", true],
  dip_penalty: ["Sudden quiet", true],
  camelot_score: ["Keys fit", false],
  energy_score: ["Even energy", false],
  loudness_score: ["Even loudness", false],
  intent_bonus: ["B comes in with a lift", false],
};

function drawPlan(state) {
  const { mix } = state;
  $("plan").hidden = !mix.fades;
  if (!mix.fades) return; // a mix made before this was saved
  const NS = "http://www.w3.org/2000/svg", left = 76, width = 460, row = 44, tall = 28;
  const names = Object.keys(PARTS);
  const shape = (tag, attributes, text) => {
    const node = document.createElementNS(NS, tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (text) node.textContent = text;
    return node;
  };
  const drawing = [];
  names.forEach((lane, k) => {
    const top = k * row + 8, bottom = top + tall;
    drawing.push(shape("text", { x: left - 10, y: bottom - 8, "text-anchor": "end" }, PARTS[lane]));
    drawing.push(shape("rect", { x: left, y: top, width, height: tall, class: "lane" }));
    for (const side of ["a", "b"]) {
      const [from, to] = mix.fades[side][lane].map((v) => left + v * width);
      const [before, after] = side === "a" ? [top, bottom] : [bottom, top];
      drawing.push(shape("path", { class: `line-${side}`, d: `M${left} ${before}H${from}L${to} ${after}H${left + width}` }));
    }
  });
  const base = names.length * row + 12;
  for (let bar = 0; bar <= mix.bars; bar += mix.bars > 8 ? 4 : mix.bars > 4 ? 2 : 1) {
    drawing.push(shape("text", { x: left + (bar / mix.bars) * width, y: base + 6, "text-anchor": "middle" }, bar));
  }
  $("fades").setAttribute("viewBox", `0 0 ${left + width + 12} ${base + 14}`);
  $("fades").replaceChildren(...drawing);
  const by = { agent: "Planned by the trained agent", search: "The best of 120 variants" }[state.method] || "Transition";
  $("parts").caption.textContent = `${by}, ${mix.reward.toFixed(1)} points`;
  $("parts").tBodies[0].replaceChildren(...Object.entries(SCORES).filter(([key]) => mix.parts[key] !== null && key in mix.parts)
    .map(([key, [name, bad]]) => {
      const meter = el("meter", { min: 0, max: 1, value: mix.parts[key], className: bad ? "bad" : "good" });
      return el("tr", {}, el("th", { scope: "row", textContent: name }), el("td", {}, meter),
        el("td", { className: "time", textContent: `${Math.round(mix.parts[key] * 100)}%` }));
    }));
}

function showMix(state) {
  job = state;
  const url = `/api/mixes/${state.id}/audio`;
  $("mix-title").textContent = `${state.a.title} + ${state.b.title}`;
  $("facts").textContent = facts(state.mix);
  $("total").textContent = clock(state.mix.duration);
  $("mp3").href = `${url}.mp3?download=true`;
  $("wav").href = `${url}.wav?download=true`;
  audio.src = `${url}.mp3`;
  $("result").hidden = false;
  drawPlan(state);
  drawWave();
}

function drawWave() {
  if (!job) return;
  const { mix } = job;
  const ratio = window.devicePixelRatio || 1;
  const width = wave.clientWidth, height = wave.clientHeight;
  if (!width) return;
  wave.width = Math.round(width * ratio);
  wave.height = Math.round(height * ratio);
  const g = wave.getContext("2d");
  g.scale(ratio, ratio);
  const css = getComputedStyle(document.documentElement);
  const colour = (name) => css.getPropertyValue(name).trim();
  const x = (seconds) => (seconds / mix.duration) * width;
  const from = x(mix.transition_start), to = x(mix.transition_end), now = x(audio.currentTime);

  const count = Math.min(mix.loudness.length, Math.floor(width / 3));
  const bars = new Path2D();
  for (let i = 0; i < count; i++) {
    const part = mix.loudness.slice(Math.floor(i * mix.loudness.length / count), Math.floor((i + 1) * mix.loudness.length / count));
    const tall = Math.max(2, Math.max(...part) * (height - 12));
    bars.rect(i * width / count, (height - tall) / 2, width / count - 1, tall);
  }
  // the cut runs from the transition's end at the top to its start at the bottom
  const sideA = new Path2D(), sideB = new Path2D();
  sideA.moveTo(0, 0); sideA.lineTo(to, 0); sideA.lineTo(from, height); sideA.lineTo(0, height); sideA.closePath();
  sideB.moveTo(to, 0); sideB.lineTo(width, 0); sideB.lineTo(width, height); sideB.lineTo(from, height); sideB.closePath();
  for (const [area, name] of [[sideA, "--a"], [sideB, "--b"]]) {
    g.save();
    g.clip(area);
    g.globalAlpha = 0.12;
    g.fillStyle = colour(name);
    g.fillRect(0, 0, width, height);
    g.globalAlpha = 0.45;
    g.fill(bars);
    g.beginPath();
    g.rect(0, 0, now, height);
    g.clip();
    g.globalAlpha = 1;
    g.fill(bars);
    g.restore();
  }
  g.strokeStyle = colour("--ink");
  g.lineWidth = 2;
  g.beginPath(); g.moveTo(to, 0); g.lineTo(from, height); g.stroke();
  g.fillStyle = colour("--ink");
  g.fillRect(Math.min(now, width - 2), 0, 2, height);

  $("now").textContent = clock(audio.currentTime);
  wave.setAttribute("aria-valuemin", 0);
  wave.setAttribute("aria-valuemax", Math.round(mix.duration));
  wave.setAttribute("aria-valuenow", Math.round(audio.currentTime));
  wave.setAttribute("aria-valuetext", `${clock(audio.currentTime)} of ${clock(mix.duration)}`);
}

function seek(seconds) {
  audio.currentTime = Math.min(Math.max(0, seconds), job.mix.duration - 0.1);
  drawWave();
}

function tick() {
  drawWave();
  if (!audio.paused) requestAnimationFrame(tick);
}

const start = () => audio.play().catch(() => showError("The mix could not be played. Try downloading it."));
$("play").onclick = () => (audio.paused ? start() : audio.pause());
$("jump").onclick = () => {
  seek(job.mix.transition_start - LEAD_IN_S);
  start();
};
audio.onplay = () => {
  $("play").textContent = "Pause";
  tick();
};
audio.onpause = () => ($("play").textContent = "Play");
audio.onseeked = drawWave;

wave.onpointerdown = (event) => {
  const move = (e) => {
    const box = wave.getBoundingClientRect();
    seek(((e.clientX - box.left) / box.width) * job.mix.duration);
  };
  wave.setPointerCapture(event.pointerId);
  wave.onpointermove = move;
  wave.onpointerup = wave.onpointercancel = () => (wave.onpointermove = null);
  move(event);
};
wave.onkeydown = (event) => {
  const step = { ArrowLeft: -5, ArrowRight: 5, PageDown: -30, PageUp: 30 }[event.key];
  if (step) seek(audio.currentTime + step);
  else if (event.key === "Home") seek(0);
  else if (event.key === "End") seek(job.mix.duration);
  else if (event.key === " ") $("play").click();
  else return;
  event.preventDefault();
};
new ResizeObserver(drawWave).observe(wave);

// ---------------------------------------------------------------- start

drawSlots();
api("/api/setup").then((has) => {
  $("methods").hidden = !has.agent;
  $("from-advice").hidden = !has.suggestions;
}).catch(() => {});
const opened = location.hash.match(/^#mix=([0-9a-f]{32})$/);
if (opened) {
  api(`/api/mixes/${opened[1]}`).then((state) => {
    Object.assign(chosen, { a: state.a, b: state.b });
    drawSlots();
  }).catch(() => {});
  follow(opened[1]);
}
