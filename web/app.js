"use strict";
// Smoke or Cloud, the page side of src/web_demo.py. No library and no network: everything comes from
// this computer. Decisions are read from package.json; nothing is decided here.

const $ = id => document.getElementById(id);
const METHODS = [["yolo", "YOLO alone"], ["strict", "YOLO, stricter"], ["ours", "Our system"]];
const STEP = 4;                 // minutes between two pictures of a camera
const SPEEDS = [["Slow", 2200], ["Normal", 1200], ["Fast", 600]];
let state = null, pack = null, sound = null;
let method = "yolo", speed = 1200, timer = null;
let reached = {};              // the furthest picture played so far, so the timeline keeps no spoilers
let clock = 0, camera = 0, frame = 0, picked = null, question = -1, right = 0, asked = 0;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "style") node.style.cssText = value;
    else if (value === true) node.setAttribute(key, "");
    else if (value !== false && value != null) node.setAttribute(key, value);
  }
  node.append(...children.filter(c => c != null));
  return node;
}
const minutes = m => { const n = Math.abs(Math.round(m)); return m < 0 ? `${n} min before the fire` : n === 0 ? "The fire starts" : `${n} min after the start`; };
const shortTime = m => m < 0 ? `${Math.round(-m)} min before` : `${Math.round(m)} min after`;
const url = (cam, kind, file) => `packages/${pack.name}/${cam.id}/${kind}/${file}`;
const cssUrl = path => `url("${encodeURI(path)}")`;

// --- what a method says about one picture --------------------------------------------------------

function verdictOf(shot, m) {               // learn | false | old | real | quiet
  if (shot.filling) return "learn";
  const alarms = shot[m].filter(b => b.alarm);
  if (!alarms.length) return "quiet";
  if (shot.minute < 0) return "false";
  return alarms.every(b => b.old) ? "old" : "real";
}
const frameAt = (cam, minute) => { let k = 0; cam.frames.forEach((f, i) => { if (f.minute <= minute + 1) k = i; }); return k; };
function score(m, minute) {
  let wrong = 0, found = 0;
  for (const cam of pack.cameras) {
    const seen = cam.frames.slice(0, frameAt(cam, minute) + 1).map(f => verdictOf(f, m));
    wrong += seen.filter(v => v === "false").length;
    found += seen.includes("real");
  }
  return { wrong, found };
}

// --- a picture with boxes; two images on top of each other make the change soft --------------------

class Shot {
  constructor(node, onpick) {
    this.node = node; this.onpick = onpick; this.images = [el("img", { alt: "" }), el("img", { alt: "" })];
    this.layer = el("div", { style: "position:absolute;inset:0" });
    node.append(...this.images, this.layer);
    this.front = 0; this.ratio = 1.5; this.path = null;
    new ResizeObserver(() => this.fit()).observe(node.parentElement);
  }
  fit() {                                   // the largest size that keeps the shape of the picture
    const box = this.node.parentElement, foot = box.querySelector(":scope > p");
    const w = box.clientWidth, h = box.clientHeight - (foot ? foot.offsetHeight : 0);
    if (!w || !h) return;
    const width = Math.min(w, h * this.ratio);
    this.node.style.width = `${width}px`; this.node.style.height = `${width / this.ratio}px`;
    if (foot) this.node.style.justifySelf = this.node.style.alignSelf = "center";
  }
  show(path, boxes) {
    if (path !== this.path) {
      this.path = path;
      const next = this.images[1 - this.front];
      next.onload = () => {
        if (this.path !== path) return;
        this.images[this.front].classList.remove("on"); next.classList.add("on");
        this.front = 1 - this.front;
        const ratio = next.naturalWidth / next.naturalHeight;
        if (Math.abs(ratio - this.ratio) > .001) { this.ratio = ratio; this.fit(); }
      };
      next.src = path;
    }
    this.layer.replaceChildren(...boxes.map(b => {
      const [x1, y1, x2, y2] = b.box, tag = this.onpick ? "button" : "span";
      return el(tag, { class: `box ${b.look}${y1 < .08 ? " low" : ""}${x1 > .7 ? " right" : ""}`, "aria-label": b.label || "box",
        style: `left:${x1 * 100}%;top:${y1 * 100}%;width:${(x2 - x1) * 100}%;height:${(y2 - y1) * 100}%`,
        onclick: () => this.onpick && this.onpick(b.index) }, b.label ? el("b", {}, b.label) : null);
    }));
  }
}
function boxesOf(shot, m, labels) {
  return shot[m].map((b, index) => {
    const alarm = b.alarm && !shot.filling;
    if (!alarm && m !== "ours") return null;
    const look = !alarm ? "quiet" : shot.minute < 0 || b.old ? "alarm false" : "alarm";
    return { box: b.box, index, look, label: !labels ? "" : alarm ? `Alarm ${b.conf.toFixed(2)}` : m === "ours" ? { "seen before": "Seen before", "no pixel change": "Nothing changed", "too weak": "Too weak" }[b.reason] || "" : "" };
  }).filter(Boolean);
}

// --- playing ---------------------------------------------------------------------------------------

function stop() { clearInterval(timer); timer = null; document.querySelectorAll(".play").forEach(b => { b.textContent = "Play"; }); }
function play() {
  const room = document.body.dataset.room;
  if (timer) return stop();
  if (room === "watch" && clock >= lastMinute()) clock = firstMinute();
  if (room === "fire" && frame >= cam().frames.length - 1) frame = 0;
  draw();
  timer = setInterval(() => step(1), speed);
  document.querySelectorAll(".play").forEach(b => { b.textContent = "Pause"; });
}
function step(d) {
  const room = document.body.dataset.room;
  if (room === "watch") { clock = Math.min(lastMinute(), Math.max(firstMinute(), clock + d * STEP)); if (clock === lastMinute() && d > 0) stop(); }
  if (room === "fire") { frame = Math.min(cam().frames.length - 1, Math.max(0, frame + d)); picked = null; if (frame === cam().frames.length - 1 && d > 0) stop(); }
  draw(true);
}
const cam = () => pack.cameras[camera];
const firstMinute = () => Math.min(...pack.cameras.map(c => c.frames[0].minute));
const lastMinute = () => firstMinute() + STEP * Math.ceil((Math.max(...pack.cameras.map(c => c.frames.at(-1).minute)) - firstMinute() - 1) / STEP);

function controls(node, track) {
  node.replaceChildren(
    el("button", { class: "play", onclick: play }, timer ? "Pause" : "Play"), track,
    el("div", { class: "speed" }, ...SPEEDS.map(([name, ms]) => el("button", { "aria-pressed": speed === ms, onclick: () => { speed = ms; if (timer) { stop(); play(); } else draw(); } }, name))));
  node.querySelectorAll(".speed button").forEach((b, i) => b.setAttribute("aria-pressed", String(SPEEDS[i][1] === speed)));
}
function track(key, columns, now, cellOf, go) {   // one row per method, one cell per picture
  const known = reached[key] = Math.max(reached[key] || 0, now);
  const start = columns.findIndex(m => m >= 0);
  const node = el("div", { class: "track", style: `grid-template-columns:auto repeat(${columns.length}, 1fr)` });
  for (const [m, name] of METHODS) {
    node.append(el("span", { class: `name${m === method ? " on" : ""}` }, name));
    columns.forEach((minute, i) => node.append(el("button", { class: `cell ${i <= known ? cellOf(m, i) : ""}${i === now && m === method ? " now" : ""}${i > now ? " later" : ""}`,
      tabindex: -1, title: minutes(minute), "aria-label": `${name}, ${minutes(minute)}`, onclick: () => { method = m; go(i); } })));
  }
  node.append(el("span"), el("span", { class: "mark", style: `grid-column: span ${start}` }, `${Math.round(-columns[0])} min before`),
    el("span", { class: "mark start", style: `grid-column: span ${columns.length - start}` }, "The fire starts"));
  return node;
}

// --- sound: two short tones for every new alarm ----------------------------------------------------

function ring(real) {
  if (!sound) return;
  [0, .16].forEach((at, i) => {
    const o = sound.createOscillator(), g = sound.createGain(), t = sound.currentTime + at;
    o.frequency.value = real ? 880 - i * 220 : 440; o.type = "triangle";
    g.gain.setValueAtTime(.0001, t); g.gain.exponentialRampToValueAtTime(.25, t + .01); g.gain.exponentialRampToValueAtTime(.0001, t + .15);
    o.connect(g).connect(sound.destination); o.start(t); o.stop(t + .16);
  });
}

// --- rooms -----------------------------------------------------------------------------------------

let tiles = [], fireShot = null, photoShot = null;

function buildWatch() {
  tiles = pack.cameras.map((c, i) => {
    const shot = el("div", { class: "shot" }), status = el("span");
    const node = el("button", { class: "tile", onclick: () => { camera = i; frame = frameAt(c, clock); picked = null; location.hash = "fire"; } },
      shot, el("p", {}, el("span", {}, c.place), status));
    $("tiles").append(node);
    return { node, status, shot: new Shot(shot) };
  });
}
const STATUS = { learn: "Learning the view", quiet: "", false: "False alarm", old: "Still the false place", real: "Fire alarm" };
function drawWatch(moved) {
  let rings = null;
  pack.cameras.forEach((c, i) => {
    const shot = c.frames[frameAt(c, clock)], v = verdictOf(shot, method), t = tiles[i];
    t.shot.show(url(c, "thumbs", shot.file), boxesOf(shot, method, false));
    const look = v === "real" ? "alarm" : v === "false" || v === "old" ? "false" : "";
    t.node.className = `tile ${look}`;
    if (look && moved) { void t.node.offsetWidth; t.node.classList.add("ring"); rings = rings === "real" ? rings : v; }
    t.status.textContent = v === "quiet" ? c.date.split(" ").at(-1) : STATUS[v];
    t.node.setAttribute("aria-label", `${c.place}, ${c.date}. ${STATUS[v] || "Quiet"}. Open this camera.`);
  });
  if (rings) ring(rings === "real");
  $("watch-clock").textContent = minutes(clock); $("watch-clock").classList.toggle("after", clock >= 0);
  $("score").tBodies[0].replaceChildren(...METHODS.map(([m, name]) => {
    const s = score(m, clock);
    return el("tr", { class: m === method ? "on" : "" }, el("td", {}, el("button", { "aria-pressed": String(m === method), onclick: () => { method = m; draw(); } }, name)),
      el("td", {}, String(s.wrong)), el("td", {}, `${s.found} of ${pack.cameras.length}`));
  }));
  const calls = [];
  pack.cameras.forEach(c => c.frames.slice(0, frameAt(c, clock) + 1).forEach((f, k, all) => {
    const v = verdictOf(f, method);
    if (v === "false") calls.push([f.minute, c.place, "Nothing there", ""]);
    if (v === "real" && !all.slice(0, k).some(g => verdictOf(g, method) === "real")) calls.push([f.minute, c.place, "Fire", "real"]);
  }));
  calls.sort((a, b) => b[0] - a[0]);
  $("log").replaceChildren(...(calls.length ? calls.slice(0, 14).map(([m, place, what, look]) => el("li", { class: look }, el("span", {}, `${what}, ${place}`), el("span", {}, shortTime(m))))
    : [el("li", { class: "none" }, el("span", {}, "No call so far"))]));
  const columns = []; for (let m = firstMinute(); m <= lastMinute(); m += STEP) columns.push(m);
  controls($("watch-player"), track("watch", columns, columns.indexOf(clock), (m, i) => {
    const all = pack.cameras.map(c => verdictOf(c.frames[frameAt(c, columns[i])], m));
    return all.every(v => v === "learn") ? "learn" : all.includes("real") ? "real" : all.includes("false") ? "false" : all.includes("old") ? "old" : "";
  }, i => { clock = columns[i]; draw(); }));
}

function why(shot, b) {                       // [headline, look, sentence]
  const sure = b && `YOLO is ${Math.round(b.conf * 100)}% sure.`;
  if (shot.filling) return ["Learning the view", "", "The first three pictures only fill the memory. No method may ring yet."];
  if (!b) return ["Quiet", "", method === "ours" ? "YOLO found nothing worth a look." : "Nothing in this picture is above the threshold."];
  if (b.alarm) {
    const head = shot.minute < 0 ? ["False alarm", ""] : b.old ? ["Alarm, wrong place", ""] : ["Fire alarm", "real"];
    if (shot.minute >= 0 && b.old) return [...head, `${sure} It rang at this place before the fire too, so this says nothing about the fire.`];
    if (method !== "ours") return [...head, `${sure} The alarm rings from ${Math.round(pack.thresholds[method === "yolo" ? "tuned" : "same_budget"] * 100)}% on. It does not know what was here before.`];
    if (b.held) return [...head, "The alarm started here earlier, and there is still something to see. It stays on."];
    return [...head, `${sure} ${b.memory > 0 ? `In the last three pictures it was at most ${Math.round(b.memory * 100)}% sure here` : "In the last three pictures there was nothing here"}, and the pixels changed ${b.ratio} times as much as around the box.`];
  }
  if (b.reason === "seen before") return ["Not new, no alarm", "", `${sure} But it already saw something here in the last three pictures, with ${Math.round(b.memory * 100)}%. Smoke would be new.`];
  if (b.reason === "no pixel change") return ["Nothing changed, no alarm", "", `${sure} This box is new, but the pixels changed only ${b.ratio} times as much as around it. ${pack.pixel_ratio} is needed.`];
  return ["Too weak, no alarm", "", `${sure} That is not enough, even for something new.`];
}
function drawFire(moved) {
  const c = cam(), shot = c.frames[frame], boxes = boxesOf(shot, method, true);
  const order = [...boxes].sort((a, b) => b.look.includes("alarm") - a.look.includes("alarm") || shot[method][b.index].conf - shot[method][a.index].conf);
  if (!boxes.some(b => b.index === picked)) picked = order.length ? order[0].index : null;
  fireShot.show(url(c, "frames", shot.file), boxes.map(b => b.index === picked ? { ...b, look: `${b.look} picked` } : b));
  const v = verdictOf(shot, method);
  if (moved && (v === "real" || v === "false" || v === "old")) ring(v === "real");
  $("fire-camera").value = camera;
  $("fire-clock").textContent = minutes(shot.minute); $("fire-clock").classList.toggle("after", shot.minute >= 0);
  $("fire-switch").replaceChildren(...METHODS.map(([m, name]) => el("button", { role: "radio", "aria-checked": String(m === method), onclick: () => { method = m; picked = null; draw(); } }, name)));
  const b = picked == null ? null : shot[method][picked], [head, look, text] = why(shot, b);
  const parts = [el("p", { class: `head ${look}` }, head), el("p", {}, text)];
  if (b) {
    const same = shot.ours.find(o => o.panel && o.box.every((q, i) => Math.abs(q - b.box[i]) < .002));
    const path = same && cssUrl(url(c, "panels", same.panel));
    if (path && method === "ours") parts.push(el("div", { class: "panels" }, ...["Now", "4 min earlier", "What changed"].map((name, i) => el("figure", {}, el("div", { style: `background-image:${path};background-position:${i * 50}% 50%` }), el("figcaption", {}, name))),
      el("p", { class: "ratio" }, el("strong", {}, `${same.ratio.toFixed(1)}×`), `the change around the box.${pack.pixel_ratio ? ` ${pack.pixel_ratio.toFixed(1)}× is needed for a new alarm.` : ""}`)));
    else parts.push(lens(c, shot, b));
  }
  $("why").replaceChildren(...parts);
  controls($("fire-player"), track(c.id, c.frames.map(f => f.minute), frame, (m, i) => { const w = verdictOf(c.frames[i], m); return w === "quiet" ? "" : w; }, i => { frame = i; picked = null; draw(); }));
}
function lens(c, shot, b) {                   // the box enlarged, cut from the same picture
  const [x1, y1, x2, y2] = b.box, k = Math.max((x2 - x1) * 2.4, (y2 - y1) * 2.4 * fireShot.ratio ** -1 * 1.6, .11), h = k / 1.6 * fireShot.ratio;
  const left = Math.min(1 - k, Math.max(0, (x1 + x2 - k) / 2)), top = Math.min(1 - h, Math.max(0, (y1 + y2 - h) / 2));
  return el("div", { class: "lens", style: `background-image:${cssUrl(url(c, "frames", shot.file))};background-size:${100 / k}% ${100 / h}%;background-position:${left / (1 - k) * 100}% ${top / (1 - h) * 100}%` });
}

// --- a single photo --------------------------------------------------------------------------------

const ANSWER = {
  smoke: ["Smoke", "Something in this picture looks like smoke. One picture has no memory, so a camera would now compare it with the last three."],
  cloud: ["Not smoke", "YOLO pointed at something, but a closer look says cloud, haze or light."],
  clear: ["No smoke", "YOLO found nothing that looks like smoke."],
};
let result = null, chosen = 0;
function explain() {
  $("verdict").replaceChildren(el("h2", {}, "What happens to your photo"), el("ol", { class: "steps3" },
    el("li", {}, "YOLO points at everything that could be smoke, even when it is only 15% sure."),
    el("li", {}, "We measure each place: haze, edges, colour, texture, and where it stands against the horizon."),
    el("li", {}, "A small network looks at each place up close and with its surroundings. YOLO and this network decide together.")));
}
async function check(blob) {
  $("drop").hidden = true; $("photo-shot").hidden = false;
  photoShot.show(URL.createObjectURL(blob), []); photoShot.fit();                 // the photo itself while we wait
  $("verdict").replaceChildren(el("p", { class: "verdict" }, "Looking at it"));
  try {
    const reply = await fetch("api/photo", { method: "POST", body: blob }), data = await reply.json();
    if (!reply.ok) throw new Error(data.error);
    result = data; chosen = 0; drawPhoto();
  } catch (err) {
    $("photo-shot").hidden = true; $("drop").hidden = false;
    $("verdict").replaceChildren(el("p", { class: "verdict" }, "No answer"), el("p", {}, err.message));
  }
}
function drawPhoto() {
  $("drop").hidden = true; $("photo-shot").hidden = false;
  photoShot.show(result.image, result.boxes.map((b, index) => ({ box: b.box, index, look: (b.smoke ? "alarm" : "quiet") + (index === chosen ? " picked" : ""), label: b.smoke ? "Smoke" : "Not smoke" })));
  photoShot.fit();
  const b = result.boxes[chosen], [head, text] = ANSWER[result.answer];
  const parts = [el("p", { class: `verdict ${result.answer}` }, head), el("p", {}, text)];
  if (b) {
    const most = Math.max(...b.reasons.map(r => Math.abs(r.push)), .01);
    parts.push(el("p", {}, result.needed ? `This box scores ${Math.round(b.prob * 100)}%, and ${Math.round(result.needed * 100)}% is needed. YOLO alone was ${Math.round(b.conf * 100)}% sure.` : `YOLO is ${Math.round(b.conf * 100)}% sure about this box.`));
    if (b.reasons.length) parts.push(el("div", { class: "push" }, el("span", {}, "What the image shows"), el("span", { class: "legend" }, el("span", {}, "not smoke"), el("span", {}, "smoke")),
      ...b.reasons.flatMap(r => [el("span", {}, r.name[0].toUpperCase() + r.name.slice(1)), el("span", { class: "bar2" }, el("i", { class: r.push > 0 ? "smoke" : "", style: `${r.push > 0 ? "left" : "right"}:50%;width:${Math.abs(r.push) / most * 48}%` }))])));
    if (b.steps.length) parts.push(el("div", { class: "steps" }, ...b.steps.map(s => el("figure", {}, el("img", { src: s.image, alt: "" }), el("figcaption", {}, el("strong", {}, s.title), ` ${s.text}`)))));
  }
  $("verdict").replaceChildren(...parts);
}

// --- smoke or cloud? the question on the first page ------------------------------------------------

function nextQuestion() {
  if (!state.quiz.length) { $("quiz-text").textContent = "Tower cameras cannot always tell. Neither can people."; $("quiz-buttons").hidden = $("quiz-figure").hidden = true; return; }
  question = (question + 1) % state.quiz.length;
  if (question === 0) right = asked = 0;
  $("quiz-image").src = `quiz/${state.quiz[question].image}`;
  $("quiz-text").hidden = $("quiz-buttons").hidden = false; $("quiz-reveal").hidden = true;
}
function answer(smoke) {
  const q = state.quiz[question], ok = q.smoke === smoke;
  asked++; right += ok;
  $("quiz-text").hidden = $("quiz-buttons").hidden = true; $("quiz-reveal").hidden = false;
  $("quiz-answer").textContent = `${ok ? "Right." : "Wrong."} ${q.answer}`;
  $("quiz-score").textContent = `${right} of ${asked} right`;
  $("quiz-next").focus({ preventScroll: true });
}

// --- start -----------------------------------------------------------------------------------------

function draw(moved = false) {
  const room = document.body.dataset.room;
  if (!pack) return;
  if (room === "watch") drawWatch(moved);
  if (room === "fire") drawFire(moved);
}
function enter() {
  const room = ["home", "watch", "fire", "photo"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "home";
  stop();
  document.body.dataset.room = room;
  for (const r of ["home", "watch", "fire", "photo"]) $(r).hidden = r !== room;
  document.querySelectorAll(".bar nav a").forEach(a => a.hash === `#${room}` ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  if ((room === "watch" || room === "fire") && !pack) { $(room).replaceChildren(el("p", {}, "There is no package yet. Build one: python src/web_demo.py --build NAME FOLDER")); return; }
  draw();
  if ((room === "watch" && clock === firstMinute()) || (room === "fire" && frame === 0)) play();
}
async function openPackage(name) {
  pack = await (await fetch(`packages/${name}/package.json`)).json();
  pack.name = name; reached = {}; camera = 0; frame = 0; picked = null; clock = firstMinute();
  $("tiles").replaceChildren(); buildWatch();
  $("fire-camera").replaceChildren(...pack.cameras.map((c, i) => el("option", { value: i }, `${c.place}, ${c.date}`)));
  for (const kind of ["thumbs", "frames"]) for (const c of pack.cameras) for (const f of c.frames) new Image().src = url(c, kind, f.file);     // no waiting while playing
  draw();
}
async function start() {
  state = await (await fetch("api/state")).json();
  fireShot = new Shot($("fire-shot"), i => { picked = i; draw(); });
  photoShot = new Shot($("photo-shot"), i => { chosen = i; drawPhoto(); });
  $("package").replaceChildren(...state.packages.map(p => el("option", { value: p.name }, p.title)));
  $("package").parentElement.hidden = state.packages.length < 2;
  $("package").onchange = e => openPackage(e.target.value);
  $("fire-camera").onchange = e => { camera = +e.target.value; frame = 0; picked = null; draw(); };
  $("samples").replaceChildren(...state.samples.map(name => el("button", { "aria-label": `Check ${name}`, onclick: async e => {
    document.querySelectorAll("#samples button").forEach(b => b.setAttribute("aria-pressed", String(b === e.currentTarget)));
    check(await (await fetch(`samples/${encodeURIComponent(name)}`)).blob());
  } }, el("img", { src: `samples/${encodeURIComponent(name)}`, alt: "" }))));
  document.querySelector(".samples span").hidden = !state.samples.length;
  $("file").onchange = e => { if (e.target.files[0]) check(e.target.files[0]); e.target.value = ""; };
  for (const type of ["dragover", "dragleave", "drop"]) $("photo").addEventListener(type, e => { e.preventDefault(); $("drop").classList.toggle("over", type === "dragover"); if (type === "drop" && e.dataTransfer.files[0]) check(e.dataTransfer.files[0]); });
  $("quiz-buttons").onclick = e => { if (e.target.dataset.smoke) answer(e.target.dataset.smoke === "1"); };
  $("quiz-next").onclick = nextQuestion;
  $("choose").onclick = () => $("file").click();
  $("sound").onclick = () => { sound = sound ? (sound.close(), null) : new AudioContext(); $("sound").textContent = sound ? "Sound on" : "Sound off"; $("sound").setAttribute("aria-pressed", String(!!sound)); };
  $("full").onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  document.addEventListener("fullscreenchange", () => { $("full").textContent = document.fullscreenElement ? "Leave full screen" : "Full screen"; });
  document.addEventListener("keydown", e => {
    if (e.target.matches("select, input") || e.ctrlKey || e.metaKey || e.altKey) return;
    const room = document.body.dataset.room, playing = room === "watch" || room === "fire";
    if (playing && e.key === " ") { e.preventDefault(); play(); }
    else if (playing && e.key === "ArrowRight") { stop(); step(1); }
    else if (playing && e.key === "ArrowLeft") { stop(); step(-1); }
    else if (playing && "123".includes(e.key)) { method = METHODS[+e.key - 1][0]; picked = null; draw(); }
  });
  addEventListener("hashchange", enter);
  explain();
  nextQuestion();
  if (state.packages.length) await openPackage(state.packages[0].name);
  enter();
}
start();
