"use strict";
// Contrôle visuel : inspection station, performance report and method pages (no framework).

const $ = (sel, el = document) => el.querySelector(sel);
const NS = "http://www.w3.org/2000/svg";
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const nf = (v, d = 2) => (v == null || Number.isNaN(+v) ? "–" : Number(v).toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d }));
const pct = (v, d = 1) => (v == null ? "–" : `${nf(v * 100, d)} %`);
const partNo = (n) => String(n).padStart(4, "0");
const clock = (iso) => new Date(iso).toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const S = {
  status: null,
  product: null,
  view: null,
  snapshot: null,
  current: null,
  running: false,
  busy: false,
  showHeat: true,
  showMarks: true,
  report: null,
  perfProduct: null,
};

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const body = res.headers.get("content-type")?.includes("json") ? await res.json() : null;
  if (!res.ok) throw new Error(body?.detail || `Erreur ${res.status}`);
  return body;
}

function announce(text) {
  $("#announce").textContent = text;
}

const label = (key) => S.status?.categories.find((c) => c.key === key)?.label || key;
const defectLabel = (key) => S.status?.defect_labels[key] || key;

// ------------------------------------------------------------------------------------------------
// Product selector and routing
// ------------------------------------------------------------------------------------------------
function renderProducts() {
  const box = $("#products");
  box.innerHTML = S.status.categories.map((c) => `<button type="button" role="radio" data-key="${c.key}"
      aria-checked="${c.key === S.product}" ${c.available ? "" : 'disabled title="Modèle non entraîné"'}>${esc(c.label)}</button>`).join("");
  box.hidden = S.view === "methode";
}

$("#products").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-key]");
  if (!b || b.disabled || b.dataset.key === S.product) return;
  selectProduct(b.dataset.key);
});
$("#products").addEventListener("keydown", (e) => {
  if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
  const keys = S.status.categories.filter((c) => c.available).map((c) => c.key);
  const i = keys.indexOf(S.product) + (e.key === "ArrowRight" ? 1 : -1);
  const next = keys[(i + keys.length) % keys.length];
  selectProduct(next);
  $(`#products button[data-key="${next}"]`).focus();
});

function selectProduct(key) {
  stopLine();
  S.product = key;
  S.perfProduct = key;
  S.current = null;
  renderProducts();
  route();
}

const VIEWS = { poste: StationView, performances: PerformanceView, methode: MethodView };

function route() {
  const name = (location.hash.match(/^#\/(\w+)/) || [])[1];
  const view = VIEWS[name] ? name : "poste";
  if (view !== "poste") stopLine();
  S.view = view;
  document.querySelectorAll(".views a").forEach((a) => {
    if (a.dataset.view === view) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  renderProducts();
  VIEWS[view]();
}
window.addEventListener("hashchange", route);

// ------------------------------------------------------------------------------------------------
// Inspection station
// ------------------------------------------------------------------------------------------------
async function StationView() {
  document.title = "Poste d'inspection : contrôle visuel";
  const cat = S.status.categories.find((c) => c.key === S.product);
  const main = $("#main");
  if (!cat || !cat.available) {
    main.innerHTML = `<div class="page-head"><div><h1>Poste d'inspection</h1></div></div>
      <div class="notice">Aucun modèle entraîné. Lancer <code>python -m inspection.train</code> après avoir téléchargé le jeu de données.</div>`;
    return;
  }
  main.innerHTML = `
    <div class="page-head"><div><h1>Poste d'inspection</h1>
      <p>Chaque pièce est comparée à ce que le modèle a appris des pièces conformes. Les zones qui s'en écartent
      au-delà du seuil apparaissent sur la carte d'anomalie et décident du verdict. La ligne rejoue les images de test
      de MVTec AD, où les pièces défectueuses sont majoritaires : le taux de rejet n'est pas celui d'une production réelle.</p></div></div>
    <div class="station">
      <section class="camera" aria-label="Caméra d'inspection">
        <div class="cam-head"><span><span class="rec" id="rec"></span><b>Caméra 1</b></span><span id="cam-product">${esc(cat.label)}</span>
          <span class="grow"></span><span class="num" id="cam-part"></span></div>
        <div class="viewport-wrap"><div class="viewport" id="viewport">
          <img class="frame" id="frame" alt="" hidden><img class="heat" id="heat" alt="" hidden>
          <svg class="marks" id="marks" viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true"></svg>
          <div id="tags"></div>
          <div class="reticle" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
          <div class="viewport-empty" id="vp-empty">${cat.line ? "Démarrez la ligne ou inspectez la pièce suivante." : "Importez une image pour l'inspecter."}</div>
        </div></div>
        <div class="cam-foot">
          <label class="switch"><input type="checkbox" id="sw-heat" ${S.showHeat ? "checked" : ""}> Carte d'anomalie</label>
          <label class="switch"><input type="checkbox" id="sw-marks" ${S.showMarks ? "checked" : ""}> Contours des zones</label>
          <span class="grow"></span>
          <span class="ramp" aria-hidden="true"><span>normal</span><i></i><span>au-delà du seuil</span></span>
        </div>
      </section>
      <div class="side">
        <div class="controls">
          <button class="btn primary" id="run" type="button" ${cat.line ? "" : "disabled"}>Démarrer la ligne</button>
          <button class="btn" id="next" type="button" ${cat.line ? "" : "disabled"}>Inspecter la pièce suivante</button>
          <button class="btn" id="upload-btn" type="button">Importer une image</button>
          <input type="file" id="upload" accept="image/png,image/jpeg,image/bmp,image/tiff,image/webp" hidden>
          <span class="state"><span class="led" id="led"></span><span id="run-state">${cat.line ? "Ligne à l'arrêt" : "Ligne indisponible : jeu de test introuvable"}</span></span>
        </div>
        <p class="error" id="error" role="alert"></p>
        <section class="panel verdict" aria-labelledby="verdict-title">
          <div class="panel-head"><h2 id="verdict-title">Verdict</h2></div>
          <div class="panel-body" id="verdict"></div>
        </section>
        <dl class="counters" id="counters"></dl>
        <section class="panel" aria-labelledby="spc-title">
          <div class="panel-head"><h2 id="spc-title">Carte de contrôle du score</h2>
            <div class="legend"><span><i class="mark ok"></i>Conforme</span><span><i class="mark nok"></i>Non conforme</span>
            <span><i class="dash"></i>Seuil de décision</span><span><i class="dot-line"></i>Moyenne des pièces conformes</span></div></div>
          <div class="panel-body"><div class="chart" id="spc"></div>
            <button class="linkish" id="spc-toggle" type="button" aria-expanded="false">Voir en tableau</button>
            <div class="scroll-y" id="spc-table" hidden></div></div>
        </section>
      </div>
    </div>
    <section class="panel conveyor" aria-labelledby="belt-title">
      <div class="panel-head"><h2 id="belt-title">Convoyeur</h2><span class="muted small">Dernières pièces, la plus récente à gauche. Cliquer pour revoir une pièce.</span></div>
      <div class="belt" id="belt"></div>
    </section>`;

  $("#run").addEventListener("click", () => (S.running ? stopLine() : startLine()));
  $("#next").addEventListener("click", () => nextPart());
  $("#upload-btn").addEventListener("click", () => $("#upload").click());
  $("#upload").addEventListener("change", onUpload);
  $("#sw-heat").addEventListener("change", (e) => { S.showHeat = e.target.checked; $("#viewport").classList.toggle("hide-heat", !S.showHeat); });
  $("#sw-marks").addEventListener("change", (e) => { S.showMarks = e.target.checked; $("#viewport").classList.toggle("hide-marks", !S.showMarks); });
  $("#viewport").classList.toggle("hide-heat", !S.showHeat);
  $("#viewport").classList.toggle("hide-marks", !S.showMarks);
  $("#spc-toggle").addEventListener("click", (e) => {
    const t = $("#spc-table");
    t.hidden = !t.hidden;
    e.target.setAttribute("aria-expanded", String(!t.hidden));
    e.target.textContent = t.hidden ? "Voir en tableau" : "Masquer le tableau";
  });
  $("#belt").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-id]");
    if (b) showRecord(+b.dataset.id);
  });

  S.snapshot = await api(`/api/station/${S.product}`);
  const shown = S.current && S.current.category === S.product ? S.current : S.snapshot.last;
  renderVerdict(shown, false);
  if (shown) await renderCamera(shown);
  renderProcess();
}

function setRunning(on) {
  S.running = on;
  const run = $("#run");
  if (!run) return;
  run.textContent = on ? "Arrêter la ligne" : "Démarrer la ligne";
  $("#led").classList.toggle("on", on);
  $("#rec").classList.toggle("live", on);
  $("#run-state").textContent = on ? "Ligne en marche : une pièce environ toutes les 1,5 s" : "Ligne à l'arrêt";
}

async function startLine() {
  setRunning(true);
  while (S.running && S.view === "poste") {
    if (document.hidden) { await sleep(500); continue; }
    const t0 = performance.now();
    const ok = await nextPart();
    if (!ok) break;
    await sleep(Math.max(250, 1500 - (performance.now() - t0)));
  }
  setRunning(false);
}

function stopLine() {
  if (S.running) setRunning(false);
}

async function nextPart() {
  if (S.busy) return true;
  S.busy = true;
  try {
    const r = await api(`/api/line/${S.product}/next`, { method: "POST" });
    await accept(r);
    return true;
  } catch (err) {
    showError(err.message);
    return false;
  } finally {
    S.busy = false;
  }
}

async function onUpload(e) {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  stopLine();
  const form = new FormData();
  form.append("file", file);
  S.busy = true;
  try {
    const r = await api(`/api/inspect/${S.product}`, { method: "POST", body: form });
    await accept(r);
  } catch (err) {
    showError(err.message);
  } finally {
    S.busy = false;
  }
}

function showError(msg) {
  const el = $("#error");
  if (el) el.textContent = msg;
}

async function accept(r) {
  if (S.view !== "poste" || r.category !== S.product) return;
  showError("");
  S.snapshot = await api(`/api/station/${S.product}`);
  await renderCamera(r);
  renderVerdict(r, true);
  renderProcess();
  announce(`Pièce ${partNo(r.part)} : ${r.nok ? "non conforme" : "conforme"}, score ${nf(r.score)} pour un seuil de ${nf(r.threshold)}.`);
}

async function showRecord(id) {
  stopLine();
  try {
    const r = await api(`/api/records/${id}`);
    await renderCamera(r);
    renderVerdict(r, false);
    renderProcess();
  } catch (err) {
    showError(err.message);
  }
}

function preload(src) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = img.onerror = () => resolve();
    img.src = src;
  });
}

async function renderCamera(r) {
  S.current = r;
  await Promise.all([preload(r.frame), preload(r.heat)]);
  if (S.view !== "poste" || !$("#frame")) return;
  const frame = $("#frame"), heat = $("#heat");
  frame.src = r.frame;
  heat.src = r.heat;
  frame.alt = `Pièce ${partNo(r.part)} vue par la caméra`;
  frame.hidden = heat.hidden = false;
  $("#vp-empty").hidden = true;
  $("#cam-part").textContent = `Pièce ${partNo(r.part)}, ${clock(r.at)}`;
  const marks = $("#marks");
  marks.innerHTML = r.regions.map((g) => `<path class="outline" d="${g.path}"/><rect class="box" x="${g.x}" y="${g.y}" width="${g.w}" height="${g.h}"/>`).join("");
  $("#tags").innerHTML = r.regions.map((g, i) => `<span class="zone-tag" style="left:${g.x * 100}%;top:${g.y * 100}%">${i + 1}</span>`).join("");
}

function renderVerdict(r, fresh) {
  const box = $("#verdict");
  if (!box) return;
  if (!r) {
    box.innerHTML = `<div class="stamp-zone"><div class="stamp idle"><b>En attente</b><span>Aucune pièce inspectée</span></div></div>
      <p class="muted small" style="align-self:center">La première pièce inspectée apparaîtra ici avec son verdict, les zones hors tolérance et l'étiquette du jeu de test.</p>`;
    return;
  }
  const cls = r.nok ? "nok" : "ok";
  const max = Math.max(r.threshold * 2, r.score * 1.08);
  const zones = r.regions.length
    ? `<ol class="zones">${r.regions.map((g, i) => `<li><span class="zone-n">${i + 1}</span><span>${nf(g.area * 100, g.area < 0.01 ? 2 : 1)} % de l'image, pic à ${nf(g.peak)} fois le seuil</span></li>`).join("")}</ol>`
    : `<p class="small muted" style="margin-top:4px">Aucune : toute la pièce reste sous le seuil.</p>`;
  let truth;
  if (!r.truth) {
    truth = `<p class="small muted" style="margin-top:4px">Image importée : pas d'étiquette pour vérifier le verdict.</p>`;
  } else {
    const kind = r.truth.nok ? `<span class="mark nok"></span>${esc(r.truth.label)} <span class="muted">(pièce défectueuse)</span>`
                             : `<span class="mark ok"></span>Pièce conforme`;
    const agree = r.correct ? `<span class="agree ok">Verdict confirmé</span>`
      : r.nok ? `<span class="agree ko">Fausse alerte</span>` : `<span class="agree ko">Défaut non détecté</span>`;
    truth = `<div class="truth">${kind}${agree}</div>`;
  }
  const file = r.truth?.file ? `<span>Fichier : ${esc(r.truth.file.split("/").slice(-2).join("/"))}</span>` : "";
  box.innerHTML = `
    <div class="stamp-zone"><div class="stamp ${cls}${fresh && !reducedMotion() ? " fresh" : ""}"><b>${r.nok ? "Non conforme" : "Conforme"}</b>
      <span>${esc(label(r.category))}, pièce ${partNo(r.part)}, ${clock(r.at)}</span></div></div>
    <div class="v-score">
      <dl class="readout"><div><dt>Score d'anomalie</dt><dd>${nf(r.score)}</dd></div><div><dt>Seuil de décision</dt><dd>${nf(r.threshold)}</dd></div></dl>
      <div class="gauge" role="img" aria-label="Score ${nf(r.score)}, seuil ${nf(r.threshold)}">
        <div class="track"></div><div class="fill ${cls}" style="width:${Math.min(100, (r.score / max) * 100)}%"></div>
        <div class="tick" style="left:${(r.threshold / max) * 100}%"><span>seuil</span></div></div>
    </div>
    <div><h3>Zones hors tolérance</h3>${zones}</div>
    <div><h3>Étiquette du jeu de test</h3>${truth}</div>
    <div class="meta-line"><span>Inspection en ${nf(r.latency_ms, 0)} ms</span><span>${r.source === "import" ? "Image importée" : "Pièce de la ligne"}</span>${file}</div>`;
}

function renderProcess() {
  const snap = S.snapshot;
  if (!snap || !$("#counters")) return;
  const c = snap.counters;
  $("#counters").innerHTML = `
    <div><dt>Pièces inspectées</dt><dd>${c.inspected}</dd></div>
    <div><dt>Rejetées</dt><dd>${c.rejected} <small>${c.reject_rate == null ? "" : pct(c.reject_rate, 0)}</small></dd></div>
    <div><dt>Verdicts confirmés</dt><dd>${c.agreement == null ? "–" : pct(c.agreement, 0)} <small>${c.checked ? `sur ${c.checked}` : ""}</small></dd></div>
    <div><dt>Latence médiane</dt><dd>${c.latency_median_ms == null ? "–" : nf(c.latency_median_ms, 0)} <small>ms</small></dd></div>`;
  drawSPC();
  const belt = $("#belt");
  const items = [...snap.history].reverse();
  belt.innerHTML = items.length ? items.map((h) => {
    const wrong = h.correct === false;
    return `<button type="button" data-id="${h.id}" aria-pressed="${S.current?.id === h.id}"
        aria-label="Pièce ${partNo(h.part)}, ${h.nok ? "non conforme" : "conforme"}${wrong ? ", verdict contredit par l'étiquette" : ""}">
      <img src="${h.thumb}" alt="" loading="lazy"><span class="cap"><i class="mark ${h.nok ? "nok" : "ok"}"></i>${partNo(h.part)}${wrong ? '<span class="x">écart</span>' : ""}</span></button>`;
  }).join("") : `<div class="belt-empty">Le convoyeur est vide.</div>`;
}

function niceTicks(lo, hi, count = 5) {
  const span = hi - lo || 1;
  const step0 = span / count;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count) || 10 * mag;
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}

// Decimals needed to print every tick of a series exactly once (0.25 steps need 2, 0.5 steps need 1).
function tickDecimals(ticks) {
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : 1;
  for (let d = 0; d < 4; d++) if (Math.abs(Math.round(step * 10 ** d) - step * 10 ** d) < 1e-6) return d;
  return 3;
}

// Pushes labels apart vertically so none overlap (positions are text baselines, in px).
function spreadLabels(items, minGap = 13) {
  const sorted = [...items].sort((a, b) => a.y - b.y);
  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i].y - sorted[i - 1].y < minGap) sorted[i].y = sorted[i - 1].y + minGap;
  }
  return items;
}

function svgEl(tag, attrs = {}, parent) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (parent) parent.appendChild(el);
  return el;
}

function drawSPC() {
  const box = $("#spc");
  const snap = S.snapshot;
  const cat = S.status.categories.find((c) => c.key === S.product);
  const hist = snap.history;
  box.innerHTML = "";
  const W = Math.max(300, box.clientWidth), H = 210;
  const m = { l: 40, r: 92, t: 12, b: 28 };
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img",
    "aria-label": `Score des ${hist.length} dernières pièces, seuil ${nf(cat.threshold)}` }, box);
  const scores = hist.map((h) => h.score);
  const lo = Math.min(cat.mean - 3 * cat.std, ...scores);
  const hi = Math.max(cat.threshold * 1.15, ...scores);
  const ticks = niceTicks(lo, hi, 5);
  const dec = tickDecimals(ticks);
  const y0 = Math.min(ticks[0], lo), y1 = Math.max(ticks[ticks.length - 1], hi);
  const y = (v) => m.t + (1 - (v - y0) / (y1 - y0)) * (H - m.t - m.b);
  const n = Math.max(hist.length, 20);
  const step = (W - m.l - m.r) / (n - 1 || 1);
  const x = (i) => m.l + i * step;
  const grid = svgEl("g", { class: "grid" }, svg);
  const axis = svgEl("g", { class: "axis" }, svg);
  ticks.forEach((t) => {
    svgEl("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }, grid);
    svgEl("text", { x: m.l - 6, y: y(t) + 4, "text-anchor": "end" }, axis).textContent = nf(t, dec);
  });
  const refs = spreadLabels([
    { v: cat.threshold, cls: "ref", label: `Seuil ${nf(cat.threshold)}`, strong: true, y: y(cat.threshold) + 4 },
    { v: cat.mean, cls: "ref-2", label: `Moyenne ${nf(cat.mean)}`, strong: false, y: y(cat.mean) + 4 },
  ]);
  refs.forEach((r) => {
    svgEl("line", { class: r.cls, x1: m.l, x2: W - m.r + 6, y1: y(r.v), y2: y(r.v) }, svg);
    svgEl("text", { class: `ref-label${r.strong ? "" : " soft"}`, x: W - m.r + 10, y: r.y }, svg).textContent = r.label;
  });
  if (!hist.length) {
    svgEl("text", { class: "axis", x: (W - m.r + m.l) / 2, y: m.t + 18, "text-anchor": "middle" }, svg).textContent = "Aucune pièce inspectée";
    $("#spc-table").innerHTML = "";
    return;
  }
  if (hist.length > 1) {
    svgEl("polyline", { class: "series-line", points: hist.map((h, i) => `${x(i)},${y(h.score)}`).join(" ") }, svg);
  }
  // Part numbers on the x axis: as many as fit (about 46 px each), counted back from the newest part.
  const labelEvery = Math.max(1, Math.ceil(46 / step));
  hist.forEach((h, i) => {
    if ((hist.length - 1 - i) % labelEvery === 0) {
      svgEl("text", { class: "axis", x: x(i), y: H - 8, "text-anchor": "middle" }, svg).textContent = partNo(h.part);
    }
    if (S.current?.id === h.id) svgEl("circle", { class: "pt-sel", cx: x(i), cy: y(h.score), r: 9 }, svg);
    if (h.nok) svgEl("rect", { class: "pt-nok", x: x(i) - 5, y: y(h.score) - 5, width: 10, height: 10 }, svg);
    else svgEl("circle", { class: "pt-ok", cx: x(i), cy: y(h.score), r: 5 }, svg);
  });
  const cross = svgEl("line", { class: "cross", y1: m.t, y2: H - m.b, visibility: "hidden" }, svg);
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.hidden = true;
  box.appendChild(tip);
  hist.forEach((h, i) => {
    const hit = svgEl("rect", { class: "hit", x: x(i) - step / 2, y: m.t, width: Math.max(step, 8), height: H - m.t - m.b }, svg);
    hit.addEventListener("mouseenter", () => {
      cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
      const truth = h.truth ? (h.truth.nok ? defectLabel(h.truth.defect_type) : "pièce conforme") : "image importée";
      tip.innerHTML = `<b>Pièce ${partNo(h.part)}</b>, ${clock(h.at)}<br>Score <b>${nf(h.score)}</b> pour un seuil de ${nf(h.threshold)}<br>
        ${h.nok ? "Non conforme" : "Conforme"}, étiquette : ${esc(truth)}`;
      tip.hidden = false;
      const left = (x(i) / W) * box.clientWidth;
      tip.style.left = `${Math.min(left + 12, box.clientWidth - tip.offsetWidth - 4)}px`;
      tip.style.top = `${Math.max(0, (y(h.score) / H) * box.clientHeight - tip.offsetHeight - 10)}px`;
    });
    hit.addEventListener("mouseleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); });
    hit.addEventListener("click", () => showRecord(h.id));
  });
  $("#spc-table").innerHTML = `<table class="table-view"><thead><tr><th>Pièce</th><th>Heure</th><th>Score</th><th>Verdict</th><th>Étiquette</th></tr></thead><tbody>${
    [...hist].reverse().map((h) => `<tr><td>${partNo(h.part)}</td><td>${clock(h.at)}</td><td>${nf(h.score)}</td><td>${h.nok ? "Non conforme" : "Conforme"}</td>
      <td>${h.truth ? esc(h.truth.nok ? defectLabel(h.truth.defect_type) : "Conforme") : "Image importée"}</td></tr>`).join("")}</tbody></table>`;
}

let resizeTimer;
let lastWidth = 0;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (Math.abs(window.innerWidth - lastWidth) < 4) return;
    lastWidth = window.innerWidth;
    if (S.view === "poste" && S.snapshot) drawSPC();
    if (S.view === "performances" && S.report) renderDetail();
  }, 150);
});

// ------------------------------------------------------------------------------------------------
// Performance report
// ------------------------------------------------------------------------------------------------
async function PerformanceView() {
  document.title = "Performances : contrôle visuel";
  const main = $("#main");
  main.innerHTML = `<div class="page-head"><div><h1>Performances sur le jeu de test</h1>
    <p>Mesurées sur les images de test de MVTec AD, jamais vues pendant l'apprentissage ni pour régler le seuil.
    Le seuil vient uniquement de pièces conformes : aucune pièce défectueuse n'a servi à le choisir.</p></div></div>
    <div id="perf"><p class="muted">Chargement du rapport…</p></div>`;
  try {
    S.report = S.report || (await api("/api/report"));
  } catch (err) {
    $("#perf").innerHTML = `<div class="notice">${esc(err.message)}</div>`;
    return;
  }
  const m = S.report.metrics;
  const cats = Object.values(m.categories);
  if (!S.perfProduct || !m.categories[S.perfProduct]) S.perfProduct = cats[0].category;
  const lat = S.report.latency?.backends?.torch;
  $("#perf").innerHTML = `
    <dl class="kpis">
      <div class="panel kpi"><dt>Séparation conformes / défectueuses</dt><dd>${nf(m.mean.image_auroc, 3)}</dd><p>AUROC image, moyenne des ${cats.length} produits (1 = parfaite)</p></div>
      <div class="panel kpi"><dt>Localisation des défauts</dt><dd>${nf(m.mean.pixel_auroc, 3)}</dd><p>AUROC pixel, par rapport aux masques annotés</p></div>
      <div class="panel kpi"><dt>Pièces défectueuses détectées</dt><dd>${pct(m.mean.recall, 1)}</dd><p>Rappel au seuil, moyenne des produits</p></div>
      <div class="panel kpi"><dt>Temps d'inspection</dt><dd>${lat ? `${nf(lat.median_ms / 1000, 2)} s` : "–"}</dd><p>${lat ? `médiane par pièce, processeur ${esc(cpuName(S.report.latency.cpu))}` : "lancer scripts/latency.py"}</p></div>
    </dl>
    <section class="panel summary" aria-labelledby="sum-title">
      <div class="panel-head"><h2 id="sum-title">Par produit, au seuil de décision</h2><span class="muted small">Seuil : moyenne + 3σ des scores de pièces conformes mises de côté</span></div>
      <div class="panel-body"><table><thead><tr><th>Produit</th><th>Images de test</th><th>AUROC image</th><th>AUROC pixel</th>
        <th>Exactitude</th><th>Défauts détectés</th><th>Conformes acceptées</th></tr></thead><tbody>${cats.map((c) => `
        <tr data-key="${c.category}" class="${c.category === S.perfProduct ? "current" : ""}"><td>${esc(c.label)}</td>
        <td>${c.test.images} <span class="muted small">(${c.test.good} conformes)</span></td><td>${nf(c.image_auroc, 3)}</td><td>${nf(c.pixel_auroc, 3)}</td>
        <td>${pct(c.at_threshold.accuracy)}</td><td>${pct(c.at_threshold.recall)}</td><td>${pct(c.at_threshold.specificity)}</td></tr>`).join("")}</tbody></table></div>
    </section>
    <div class="tabs" role="tablist" aria-label="Détail par produit">${cats.map((c) => `<button role="tab" type="button" data-key="${c.category}" aria-selected="${c.category === S.perfProduct}">${esc(c.label)}</button>`).join("")}</div>
    <div id="detail" role="tabpanel"></div>
    ${variantsHTML()}`;
  $(".tabs").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-key]");
    if (!b) return;
    S.perfProduct = b.dataset.key;
    // Keep the product selector in the top bar on the same product as the tab.
    if (S.status.categories.some((c) => c.key === S.perfProduct && c.available)) {
      S.product = S.perfProduct;
      S.current = null;
      renderProducts();
    }
    document.querySelectorAll(".tabs button").forEach((t) => t.setAttribute("aria-selected", t.dataset.key === S.perfProduct));
    document.querySelectorAll(".summary tbody tr").forEach((tr) => tr.classList.toggle("current", tr.dataset.key === S.perfProduct));
    renderDetail();
  });
  renderDetail();
}

const cpuName = (s) => String(s || "").replace(/\((R|TM)\)/g, "").replace(/^\s*\d+(st|nd|rd|th) Gen\s+/i, "").replace(/\s+CPU\b.*$/i, "").replace(/\s+/g, " ").trim();

function variantsHTML() {
  const v = S.report.variants;
  if (!v) return "";
  const rows = v.variants.map((x) => `<tr><td>${esc(x.label)}${x.chosen ? ' <span class="muted small">(retenu)</span>' : ""}</td>
    <td>${nf(x.mean.image_auroc, 3)}</td><td>${nf(x.mean.pixel_auroc, 3)}</td><td>${pct(x.mean.accuracy)}</td><td>${pct(x.mean.recall)}</td>
    <td>${pct(x.categories.screw?.recall)}</td></tr>`).join("");
  return `<section class="panel summary" style="margin-top:22px" aria-labelledby="var-title">
    <div class="panel-head"><h2 id="var-title">Cadrage de l'image</h2><span class="muted small">Même méthode, même protocole</span></div>
    <div class="panel-body"><table><thead><tr><th>Variante</th><th>AUROC image</th><th>AUROC pixel</th><th>Exactitude</th><th>Défauts détectés</th><th>Défauts détectés (vis)</th></tr></thead>
    <tbody>${rows}</tbody></table>
    <p class="note" style="margin-top:10px">Le recadrage central traite moins de pixels, mais il coupe la pointe et la tête des vis, où se trouvent
    beaucoup de défauts : la pleine image est retenue.</p></div></section>`;
}

function renderDetail() {
  const box = $("#detail");
  if (!box) return;
  const c = S.report.metrics.categories[S.perfProduct];
  const t = c.at_threshold.confusion;
  const th = c.threshold;
  const calib = th.mean != null ? `<div class="calib">
      <p>Seuil <b>${nf(th.value)}</b> = moyenne <b>${nf(th.mean)}</b> + 3 × écart-type <b>${nf(th.std, 3)}</b></p>
      <p>calculés sur ${c.train.calibration_images} images conformes de calibration, jamais mémorisées ;
      mémoire de ${c.train.bank_size.toLocaleString("fr-FR")} descripteurs tirée de ${c.train.fit_images} images conformes.</p></div>` : "";
  box.innerHTML = `<div class="detail">
    <section class="panel span-8" aria-labelledby="h-dist"><div class="panel-head"><h2 id="h-dist">Distribution des scores</h2>
      <div class="legend"><span><i class="swatch" style="background:var(--series-1)"></i>Conformes</span><span><i class="swatch" style="background:var(--series-2)"></i>Défectueuses</span><span><i class="dash"></i>Seuil</span></div></div>
      <div class="panel-body"><div class="chart" id="hist"></div><button class="linkish" type="button" data-table="hist-table" aria-expanded="false">Voir en tableau</button><div class="scroll-y" id="hist-table" hidden></div></div></section>
    <section class="panel span-4" aria-labelledby="h-conf"><div class="panel-head"><h2 id="h-conf">Décisions au seuil</h2><span class="muted small">${c.test.images} pièces de test</span></div>
      <div class="panel-body"><div class="confusion" role="table" aria-label="Matrice de confusion">
        <div class="h" role="columnheader"></div><div class="h" role="columnheader">Verdict conforme</div><div class="h" role="columnheader">Verdict non conforme</div>
        <div class="h" role="rowheader">Pièce conforme</div><div class="cell good" role="cell"><b>${t.tn}</b><span>acceptées</span></div><div class="cell ${t.fp ? "bad" : "good"}" role="cell"><b>${t.fp}</b><span>fausses alertes</span></div>
        <div class="h" role="rowheader">Pièce défectueuse</div><div class="cell ${t.fn ? "bad" : "good"}" role="cell"><b>${t.fn}</b><span>défauts manqués</span></div><div class="cell good" role="cell"><b>${t.tp}</b><span>rejetées à raison</span></div>
      </div>
      <p class="note" style="margin-top:12px">Exactitude ${pct(c.at_threshold.accuracy)}, précision ${pct(c.at_threshold.precision)}, rappel ${pct(c.at_threshold.recall)}.</p>
      ${calib}</div></section>
    <section class="panel span-5" aria-labelledby="h-roc"><div class="panel-head"><h2 id="h-roc">Courbe ROC</h2><span class="muted small">AUROC ${nf(c.image_auroc, 3)} ; le point marque le seuil retenu</span></div>
      <div class="panel-body"><div class="chart" id="roc"></div></div></section>
    <section class="panel span-7" aria-labelledby="h-types"><div class="panel-head"><h2 id="h-types">Par type de défaut</h2><span class="muted small">Part des pièces bien classées</span></div>
      <div class="panel-body"><div class="bars">${typeBars(c)}</div></div></section>
    <section class="panel span-12" aria-labelledby="h-ex"><div class="panel-head"><h2 id="h-ex">Exemples</h2><span class="muted small">Carte d'anomalie ; survoler pour voir la pièce seule</span></div>
      <div class="panel-body"><div class="examples">${examples(c)}</div></div></section>
  </div>`;
  box.querySelectorAll("[data-table]").forEach((b) => b.addEventListener("click", () => {
    const tbl = $(`#${b.dataset.table}`);
    tbl.hidden = !tbl.hidden;
    b.setAttribute("aria-expanded", String(!tbl.hidden));
    b.textContent = tbl.hidden ? "Voir en tableau" : "Masquer le tableau";
  }));
  drawHistogram(c);
  drawROC(c);
}

function typeBars(c) {
  const entries = Object.entries(c.per_type);
  const good = entries.filter(([k]) => k === "good");
  const defects = entries.filter(([k]) => k !== "good").sort((a, b) => b[1].rate - a[1].rate);
  return [...good, ...defects].map(([k, v]) => `<div class="bar-row"><span>${k === "good" ? "Conformes acceptées" : esc(v.label)}</span>
    <span class="track" role="img" aria-label="${pct(v.rate, 0)}"><i style="width:${v.rate * 100}%"></i></span>
    <span class="val">${v.correct}/${v.n}</span></div>`).join("");
}

function examples(c) {
  return (c.examples || []).map((e) => {
    const nok = e.score > c.threshold.value;
    return `<figure tabindex="0"><div class="pair"><img src="/examples/${c.category}/${e.name}_image.png" alt="" loading="lazy">
      <img class="heat" src="/examples/${c.category}/${e.name}_heat.png" alt="${esc(defectLabel(e.defect_type))}, carte d'anomalie" loading="lazy"></div>
      <figcaption><b>${esc(defectLabel(e.defect_type))}</b><br>score ${nf(e.score)}, ${nok ? "non conforme" : "conforme"}</figcaption></figure>`;
  }).join("");
}

function drawHistogram(c) {
  const box = $("#hist");
  const scores = S.report.scores[c.category] || [];
  box.innerHTML = "";
  if (!scores.length) return;
  const thr = c.threshold.value;
  const vals = scores.map((s) => s.score);
  const lo = Math.min(...vals), hi = Math.max(...vals, thr);
  const nb = 26;
  const width = (hi - lo) / nb || 1;
  const bins = Array.from({ length: nb }, (_, i) => ({ a: lo + i * width, b: lo + (i + 1) * width, good: 0, bad: 0 }));
  scores.forEach((s) => {
    const i = Math.min(nb - 1, Math.floor((s.score - lo) / width));
    bins[i][s.label ? "bad" : "good"] += 1;
  });
  const W = Math.max(320, box.clientWidth), H = 290;
  const m = { l: 36, r: 16, t: 22, b: 34 };
  const mid = m.t + (H - m.t - m.b) / 2;
  const maxCount = Math.max(...bins.map((b) => Math.max(b.good, b.bad)), 1);
  const half = (H - m.t - m.b) / 2 - 4;
  const x = (v) => m.l + ((v - lo) / (hi - lo)) * (W - m.l - m.r);
  const hy = (n) => (n / maxCount) * half;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img",
    "aria-label": `Distribution des scores : conformes au-dessus de l'axe, défectueuses en dessous, seuil ${nf(thr)}` }, box);
  const grid = svgEl("g", { class: "grid" }, svg);
  const yt = niceTicks(0, maxCount, 3).filter((v) => v > 0);
  yt.forEach((v) => {
    [mid - 2 - hy(v), mid + 2 + hy(v)].forEach((yy) => {
      svgEl("line", { x1: m.l, x2: W - m.r, y1: yy, y2: yy }, grid);
      svgEl("text", { class: "axis", x: m.l - 6, y: yy + 4, "text-anchor": "end" }, svg).textContent = v;
    });
  });
  const gap = 1;
  bins.forEach((b) => {
    const bx = x(b.a) + gap, bw = Math.max(1, x(b.b) - x(b.a) - 2 * gap);
    if (b.good) svgEl("path", { d: roundTop(bx, mid - 2, bw, hy(b.good), -1), fill: "var(--series-1)" }, svg);
    if (b.bad) svgEl("path", { d: roundTop(bx, mid + 2, bw, hy(b.bad), 1), fill: "var(--series-2)" }, svg);
  });
  svgEl("line", { x1: m.l, x2: W - m.r, y1: mid, y2: mid, stroke: "var(--rule-2)" }, svg);
  const xt = niceTicks(lo, hi, 6);
  xt.forEach((v) => { svgEl("text", { class: "axis", x: x(v), y: H - 14, "text-anchor": "middle" }, svg).textContent = nf(v, 1); });
  svgEl("text", { class: "axis", x: W - m.r, y: H - 1, "text-anchor": "end" }, svg).textContent = "score d'anomalie";
  svgEl("line", { class: "ref", x1: x(thr), x2: x(thr), y1: m.t - 8, y2: H - m.b + 4 }, svg);
  const tl = svgEl("text", { class: "ref-label", x: x(thr) + 6, y: m.t - 2 }, svg);
  tl.textContent = `Seuil ${nf(thr)}`;
  const nGood = scores.filter((s) => !s.label).length, nBad = scores.length - nGood;
  // Direct series labels go to whichever end of the axis their bars leave free.
  const seriesLabel = (key, text, yy) => {
    const wpx = text.length * 6.5 + 8;
    // Cost of a side: its tallest bar under the label, or "blocked" if the threshold line crosses the label.
    const tallest = (from, to) => (x(thr) > from - 4 && x(thr) < to + 4 ? 1e6 : 0)
      + Math.max(0, ...bins.filter((b) => x(b.b) > from && x(b.a) < to).map((b) => b[key]));
    const right = tallest(W - m.r - wpx, W - m.r) < tallest(m.l, m.l + wpx);
    svgEl("text", { class: "ref-label soft", x: right ? W - m.r : m.l + 4, y: yy, "text-anchor": right ? "end" : "start" }, svg).textContent = text;
  };
  seriesLabel("good", `Conformes (${nGood})`, m.t + 10);
  seriesLabel("bad", `Défectueuses (${nBad})`, H - m.b - 6);
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.hidden = true;
  box.appendChild(tip);
  bins.forEach((b) => {
    const hit = svgEl("rect", { class: "hit", x: x(b.a), y: m.t, width: Math.max(2, x(b.b) - x(b.a)), height: H - m.t - m.b }, svg);
    hit.addEventListener("mouseenter", () => {
      tip.innerHTML = `Score ${nf(b.a)} à ${nf(b.b)}<br><b>${b.good}</b> conforme${b.good > 1 ? "s" : ""}, <b>${b.bad}</b> défectueuse${b.bad > 1 ? "s" : ""}`;
      tip.hidden = false;
      const left = (x(b.b) / W) * box.clientWidth;
      tip.style.left = `${Math.min(left + 8, box.clientWidth - tip.offsetWidth - 4)}px`;
      tip.style.top = "8px";
    });
    hit.addEventListener("mouseleave", () => { tip.hidden = true; });
  });
  $("#hist-table").innerHTML = `<table class="table-view"><thead><tr><th>Score</th><th>Conformes</th><th>Défectueuses</th></tr></thead><tbody>${
    bins.filter((b) => b.good || b.bad).map((b) => `<tr><td>${nf(b.a)} à ${nf(b.b)}</td><td>${b.good}</td><td>${b.bad}</td></tr>`).join("")}</tbody></table>`;
}

function roundTop(x, base, w, h, dir) {
  // Bar growing from the baseline (dir -1 = up, +1 = down) with 2 px rounded data end.
  if (h <= 0) return "";
  const r = Math.min(2, w / 2, h);
  const end = base + dir * h;
  return `M${x},${base} V${end - dir * r} Q${x},${end} ${x + r},${end} H${x + w - r} Q${x + w},${end} ${x + w},${end - dir * r} V${base} Z`;
}

function drawROC(c) {
  const box = $("#roc");
  box.innerHTML = "";
  const W = Math.max(260, box.clientWidth), H = Math.round(Math.min(250, Math.max(210, W * 0.5)));
  const m = { l: 36, r: 12, t: 24, b: 34 };
  const x = (v) => m.l + v * (W - m.l - m.r);
  const y = (v) => m.t + (1 - v) * (H - m.t - m.b);
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img",
    "aria-label": `Courbe ROC, AUROC ${nf(c.image_auroc, 3)}` }, box);
  const grid = svgEl("g", { class: "grid" }, svg);
  [0, 0.5, 1].forEach((v) => {
    svgEl("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }, grid);
    svgEl("text", { class: "axis", x: m.l - 6, y: y(v) + 4, "text-anchor": "end" }, svg).textContent = nf(v, 1);
    svgEl("text", { class: "axis", x: x(v), y: H - 18, "text-anchor": "middle" }, svg).textContent = nf(v, 1);
  });
  svgEl("text", { class: "axis", x: W - m.r, y: H - 2, "text-anchor": "end" }, svg).textContent = "taux de fausses alertes";
  // Axis title above the y axis, outside the plot, so it never meets the curve or the threshold label.
  svgEl("text", { class: "axis", x: m.l - 22, y: m.t - 12 }, svg).textContent = "taux de détection";
  svgEl("line", { class: "ref-2", x1: x(0), y1: y(0), x2: x(1), y2: y(1) }, svg);
  const pts = c.roc.fpr.map((f, i) => `${x(f)},${y(c.roc.tpr[i])}`).join(" ");
  svgEl("polyline", { points: pts, fill: "none", stroke: "var(--series-1)", "stroke-width": 2, "stroke-linejoin": "round" }, svg);
  const t = c.at_threshold.confusion;
  const fpr = t.fp / (t.fp + t.tn || 1), tpr = t.tp / (t.tp + t.fn || 1);
  svgEl("circle", { cx: x(fpr), cy: y(tpr), r: 5, fill: "var(--ink)", stroke: "var(--panel)", "stroke-width": 2 }, svg);
  // Label below and to the right of the point (the area under a ROC curve is empty), flipped if it would overflow.
  const ly = y(tpr) + 16 > H - m.b - 4 ? y(tpr) - 9 : y(tpr) + 16;
  const lbl = svgEl("text", { class: "ref-label", x: x(fpr) + 9, y: ly }, svg);
  const fits = () => x(fpr) + 9 + lbl.getComputedTextLength() <= W - m.r;
  lbl.textContent = `Seuil retenu : ${pct(fpr, 0)} de fausses alertes, ${pct(tpr, 0)} de détection`;
  if (W < 460 || !fits()) lbl.textContent = `Seuil retenu (${pct(fpr, 0)} ; ${pct(tpr, 0)})`;
  if (!fits()) {
    lbl.setAttribute("x", Math.max(m.l + 4, W - m.r - lbl.getComputedTextLength()));
  }
}

// ------------------------------------------------------------------------------------------------
// Method
// ------------------------------------------------------------------------------------------------
function MethodView() {
  document.title = "Méthode : contrôle visuel";
  $("#main").innerHTML = `<div class="page-head"><div><h1>Comment le poste décide</h1>
    <p>La méthode PatchCore n'a besoin que de pièces conformes pour apprendre : c'est la situation réelle d'une ligne,
    où les défauts sont rares et changent de forme.</p></div></div>
    <div class="method">
      <div class="steps">
        <section class="panel step"><svg viewBox="0 0 300 110" aria-hidden="true">${stepArt(1)}</svg><h2>1. Apprendre les pièces conformes</h2>
          <p>Un réseau pré-entraîné (Wide ResNet-50) décrit chaque petite zone de l'image. Les descriptions des zones de
          quelques centaines de pièces conformes forment une mémoire, réduite à 1 % de ses éléments les plus représentatifs.</p></section>
        <section class="panel step"><svg viewBox="0 0 300 110" aria-hidden="true">${stepArt(2)}</svg><h2>2. Comparer chaque zone</h2>
          <p>Pour une nouvelle pièce, chaque zone est comparée à la plus proche de la mémoire. Plus elle en est loin, plus
          elle est anormale : c'est la carte d'anomalie, qui localise le défaut. Le score de la pièce est son point le plus haut.</p></section>
        <section class="panel step"><svg viewBox="0 0 300 110" aria-hidden="true">${stepArt(3)}</svg><h2>3. Décider avec une carte de contrôle</h2>
          <p>Des pièces conformes mises de côté, jamais mémorisées, donnent la dispersion normale du score. Le seuil est leur
          moyenne plus trois écarts-types, comme la limite haute d'une carte de contrôle.</p></section>
      </div>
      <div class="two-col">
        <section class="panel"><div class="panel-head"><h2>Données</h2></div><div class="panel-body prose">
          <p>Le jeu de données MVTec AD fournit des images de pièces industrielles, des pièces conformes pour l'apprentissage
          et, pour le test, des pièces conformes et défectueuses avec le contour exact de chaque défaut.</p>
          <p>Quatre produits sont inspectés : vis, écrou, câble et bois. Pour chacun, 85 % des images conformes d'apprentissage
          construisent la mémoire et 15 % fixent le seuil. Les images de test ne servent qu'à mesurer les performances.</p>
          <p>Les images sont publiées par MVTec Software GmbH sous licence CC BY-NC-SA 4.0 : usage non commercial,
          avec attribution (voir le pied de page).</p></div></section>
        <section class="panel"><div class="panel-head"><h2>Limites</h2></div><div class="panel-body prose">
          <ul>
            <li>Vis : près d'un quart des défauts restent sous le seuil, surtout les filets abîmés vus de côté et les pointes
            déformées. La séparation reste bonne (AUROC 0,95), mais ces défauts discrets se confondent avec la variabilité
            normale d'une vis à l'autre.</li>
            <li>Bois : le veinage varie beaucoup d'une planche à l'autre, et les 37 images conformes de calibration ne couvrent
            pas toute cette diversité ; le seuil est trop serré (11 conformes sur 19 rejetées au test). Plus d'images conformes,
            ou un seuil réglé sur la production réelle, corrigeraient ce point.</li>
            <li>Un modèle par produit et par cadrage : une nouvelle référence demande quelques centaines de photos de pièces conformes
            et quelques minutes de calcul, sans annotation.</li>
          </ul></div></section>
      </div>
    </div>`;
}

function stepArt(n) {
  const cell = (x, y, fill, extra = "") => `<rect x="${x}" y="${y}" width="16" height="16" rx="2" fill="${fill}" ${extra}/>`;
  if (n === 1) {
    let s = "";
    for (let i = 0; i < 3; i++) s += `<rect x="${10 + i * 14}" y="${14 + i * 10}" width="64" height="64" rx="4" fill="#dfe5eb" stroke="#b8c1cb"/>`;
    for (let r = 0; r < 4; r++) for (let c = 0; c < 6; c++) s += cell(150 + c * 22, 10 + r * 22, ["#257de0", "#5b9de8", "#8db9ef"][(r + c) % 3]);
    return s + `<path d="M98 55 H138" stroke="#48525e" stroke-width="1.5" marker-end="url(#a)"/><defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 0 L8 4 L0 8 Z" fill="#48525e"/></marker></defs>`;
  }
  if (n === 2) {
    let s = `<rect x="10" y="10" width="90" height="90" rx="4" fill="#dfe5eb" stroke="#b8c1cb"/>`;
    s += `<circle cx="70" cy="40" r="14" fill="rgba(245,110,40,.75)"/><circle cx="70" cy="40" r="7" fill="#ffc83c"/>`;
    s += `<rect x="62" y="32" width="16" height="16" fill="none" stroke="#161b22" stroke-width="1.5"/>`;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 5; c++) s += cell(170 + c * 22, 22 + r * 22, ["#257de0", "#5b9de8", "#8db9ef"][(r + c) % 3]);
    s += `<path d="M80 40 C120 40 140 20 168 30" fill="none" stroke="#dc3c3d" stroke-width="1.5" stroke-dasharray="4 3"/>`;
    return s + `<text x="112" y="72" font-size="11" fill="#48525e" font-family="Archivo">distance</text>`;
  }
  let s = "";
  const ys = [62, 58, 66, 60, 55, 63, 59, 64, 57, 61, 30, 60];
  s += `<line x1="10" y1="40" x2="290" y2="40" stroke="#161b22" stroke-width="1.5" stroke-dasharray="5 4"/>`;
  s += `<text x="252" y="34" font-size="11" fill="#161b22" font-family="Archivo">seuil</text>`;
  s += `<line x1="10" y1="60" x2="290" y2="60" stroke="#66717d" stroke-width="1.5" stroke-dasharray="1.5 3"/>`;
  s += `<polyline fill="none" stroke="#b8c1cb" stroke-width="1.5" points="${ys.map((v, i) => `${20 + i * 22},${v}`).join(" ")}"/>`;
  ys.forEach((v, i) => { s += v < 40 ? `<rect x="${15 + i * 22}" y="${v - 5}" width="10" height="10" fill="#dc3c3d"/>` : `<circle cx="${20 + i * 22}" cy="${v}" r="4.5" fill="#0aac23"/>`; });
  return s;
}

// ------------------------------------------------------------------------------------------------
// Start-up
// ------------------------------------------------------------------------------------------------
(async function init() {
  try {
    S.status = await api("/api/status");
  } catch (err) {
    $("#main").innerHTML = `<div class="notice">Le serveur d'inspection ne répond pas : ${esc(err.message)}</div>`;
    return;
  }
  $("#attribution").textContent = S.status.attribution;
  const first = S.status.categories.find((c) => c.available);
  S.product = first ? first.key : S.status.categories[0].key;
  S.perfProduct = S.product;
  lastWidth = window.innerWidth;
  route();
})();
