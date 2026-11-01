"use strict";

const $ = (id) => document.getElementById(id);
const SIDES = ["first", "second"];
const HEARD = 0.95; // share of a clip that must have been played
const clips = { first: new Audio(), second: new Audio() };
const heard = { first: false, second: false };
let listener = "", todo = [];

function showError(text) {
  $("error").textContent = text || "";
  $("error").hidden = !text;
}

async function post(url, body) {
  let answer;
  try {
    answer = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch {
    throw new Error("The mixer is not running. Start it again in the terminal.");
  }
  const data = await answer.json().catch(() => ({}));
  if (!answer.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Something went wrong. Details are in the server window.");
  return data;
}

const title = (side) => (clips[side].paused ? `Play the ${side}` : `Pause the ${side}`);

function draw() {
  const ready = heard.first && heard.second;
  for (const button of document.querySelectorAll(".answer")) button.disabled = !ready;
  $("wait").textContent = ready ? "Which one sounds more natural?" : "Listen to both to the end, then choose.";
  for (const side of SIDES) $(`play-${side}`).textContent = title(side);
}

function next() {
  for (const side of SIDES) clips[side].pause();
  $("trial").hidden = !todo.length;
  $("thanks").hidden = todo.length > 0;
  if (!todo.length) return;
  const now = todo[0];
  $("count").textContent = `${now.number} of ${now.of}`;
  $("songs").textContent = `${now.a}, then ${now.b}`;
  for (const side of SIDES) {
    heard[side] = false;
    $(`bar-${side}`).value = 0;
    clips[side].src = `/api/listening/clip?${new URLSearchParams({ listener, pair: now.pair, which: side })}`;
  }
  draw();
}

for (const side of SIDES) {
  const other = side === "first" ? "second" : "first", audio = clips[side];
  $(`play-${side}`).onclick = () => {
    if (!audio.paused) return audio.pause();
    clips[other].pause();
    audio.play().catch(() => showError("The clip could not be played."));
  };
  audio.ontimeupdate = () => {
    if (!audio.duration) return;
    $(`bar-${side}`).value = audio.currentTime / audio.duration;
    if (audio.currentTime / audio.duration > HEARD && !heard[side]) {
      heard[side] = true;
      draw();
    }
  };
  audio.onplay = audio.onpause = audio.onended = draw;
}

$("start").onsubmit = async (event) => {
  event.preventDefault();
  showError("");
  listener = $("listener").value.trim().split(/\s+/).join(" ");
  try {
    todo = (await post("/api/listening", { listener })).comparisons;
    $("start").hidden = true;
    next();
  } catch (error) {
    showError(error.message);
  }
};

for (const button of document.querySelectorAll(".answer")) {
  button.onclick = async () => {
    showError("");
    for (const b of document.querySelectorAll(".answer")) b.disabled = true;
    try {
      await post("/api/listening/votes", { listener, pair: todo[0].pair, answer: button.dataset.answer });
      todo.shift();
      next();
    } catch (error) {
      showError(error.message);
      draw();
    }
  };
}
