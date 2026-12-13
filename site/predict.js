// Predict page UI. The models, OpenCV preprocessing and Grad-CAM run in site/worker.js.
// Nothing is uploaded anywhere: images never leave the visitor's device.
"use strict";

const D = JSON.parse(document.getElementById("app-data").textContent);
const C = D.cfg;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v) => (v * 100).toFixed(1) + "%";
const pretty = (c) => D.classes[c] || c;
const icon = (n) => `<span class="material-icons" aria-hidden="true">${n}</span>`;

const state = { images: [], mode: "densenet", case: null, batch: 0, busy: false };
const DEV = new URLSearchParams(location.search).has("dev"); // ?dev=1: draw tumor boxes, keep heatmaps for tuning explain.js
let loadState = "loading"; // loading | ready | error
let nextId = 1;

// ---------- loading: OpenCV in a worker, ONNX Runtime here ----------
const sessions = {}, heads = {};
const worker = new Worker(`worker.js?v=${D.workerVersion}`);
const pending = new Map();
let reqId = 0, cvOk, cvFail;
const cvReady = new Promise((res, rej) => { cvOk = res; cvFail = rej; });
worker.onmessage = ({ data: m }) => {
  if (m.type === "ready") cvOk();
  else if (m.type === "error") cvFail(new Error(m.message));
  else if (m.type === "reply") {
    const p = pending.get(m.req);
    pending.delete(m.req);
    m.error ? p.reject(new Error(m.error)) : p.resolve(m.result);
  }
};
worker.onerror = (e) => cvFail(new Error(e.message));
const ask = (msg) => new Promise((resolve, reject) => {
  const req = ++reqId;
  pending.set(req, { resolve, reject });
  worker.postMessage({ ...msg, req });
});

const loaded = {};
async function fetchBytes(url) {
  for (let attempt = 0; ; attempt++) {
    try {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`${url}: ${r.status}`);
      const reader = r.body.getReader(), parts = [];
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(value);
        loaded[url] = (loaded[url] || 0) + value.length;
        renderStatus();
      }
      return new Uint8Array(await new Blob(parts).arrayBuffer());
    } catch (e) {
      loaded[url] = 0;
      if (attempt >= 1) throw e; // one retry: big files sometimes drop mid-download
    }
  }
}

async function loadAll() {
  try {
    ort.env.wasm.wasmPaths = D.ortBase;
    ort.env.wasm.numThreads = 1; // no cross-origin isolation on static hosting: threads are unavailable anyway
    const keys = Object.keys(D.models);
    await Promise.all([
      cvReady,
      ...keys.map(async (k) => {
        const [sess, head] = await Promise.all([
          fetchBytes(`models/${k}.onnx`).then((b) => ort.InferenceSession.create(b, { executionProviders: ["wasm"] })),
          fetch(`models/${k}_head.json`).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
        ]);
        for (const l of head.head) if (l.w_b64) { // base64 float32 [units][inputs] -> rows
          const flat = new Float32Array(Uint8Array.from(atob(l.w_b64), (ch) => ch.charCodeAt(0)).buffer);
          l.w = Array.from({ length: l.shape[0] }, (_, j) => flat.subarray(j * l.shape[1], (j + 1) * l.shape[1]));
        }
        sessions[k] = sess; heads[k] = head;
      }),
    ]);
    loadState = "ready";
  } catch (e) {
    console.error(e);
    loadState = "error";
  }
  renderStatus();
  renderAll();
}

/** Grad-CAM for the predicted class: backprop d(softmax_k) through the dense head by hand.
 *  The feature map feeds (max-pool) + global average pool, so d score / d map has a per-channel
 *  spatial mean of grad_c / (H*W): exactly the weights Grad-CAM needs. Matches inference._build_gradcam. */
function gradcam(feat, dims, probs, head) {
  const [, H, W, Ch] = dims;
  const k = probs.indexOf(Math.max(...probs));
  let grad = probs.map((p, j) => probs[k] * ((j === k ? 1 : 0) - p));
  // forward through the head to get the ReLU masks
  let v;
  const pool = head.find((l) => l.kind === "MaxPooling2D");
  if (pool) {
    const [ph, pw] = pool.pool, Hp = Math.floor(H / ph), Wp = Math.floor(W / pw);
    v = new Float64Array(Ch);
    for (let y = 0; y < Hp; y++) for (let x = 0; x < Wp; x++) for (let c = 0; c < Ch; c++) {
      let m = -Infinity;
      for (let dy = 0; dy < ph; dy++) for (let dx = 0; dx < pw; dx++) m = Math.max(m, feat[((y * ph + dy) * W + x * pw + dx) * Ch + c]);
      v[c] += m / (Hp * Wp);
    }
  } else {
    v = new Float64Array(Ch);
    for (let i = 0; i < H * W; i++) for (let c = 0; c < Ch; c++) v[c] += feat[i * Ch + c] / (H * W);
  }
  const dense = head.filter((l) => l.kind === "Dense"), pre = [];
  for (const l of dense) {
    const z = l.w.map((row, j) => row.reduce((s, wi, i) => s + wi * v[i], l.b[j]));
    pre.push(z);
    v = l.activation === "relu" ? z.map((x) => Math.max(x, 0)) : z;
  }
  for (let i = dense.length - 1; i >= 0; i--) {
    if (i < dense.length - 1 && dense[i].activation === "relu") grad = grad.map((g, j) => (pre[i][j] > 0 ? g : 0));
    const w = dense[i].w, next = new Float64Array(w[0].length);
    for (let j = 0; j < w.length; j++) { const g = grad[j]; if (g) for (let t = 0; t < next.length; t++) next[t] += w[j][t] * g; }
    grad = Array.from(next);
  }
  const cam = new Float32Array(H * W);
  let mx = 0;
  for (let i = 0; i < H * W; i++) {
    let s = 0;
    for (let c = 0; c < Ch; c++) s += feat[i * Ch + c] * grad[c];
    cam[i] = Math.max(0, s / (H * W));
    mx = Math.max(mx, cam[i]);
  }
  for (let i = 0; i < cam.length; i++) cam[i] /= mx + 1e-8;
  return { cam, H, W };
}


async function predict(img, key) {
  const S = C.IMG_SIZE;
  if (!img.pre) {
    const { pre, preImage } = await ask({ type: "pre", id: img.id, pixels: img.pixels });
    img.pre = pre;
    if (preImage) img.preUrl = toDataUrl(preImage, null, 0.92);
  }
  const x = new Float32Array(S * S * 3);
  for (let i = 0; i < S * S; i++) x[3 * i] = x[3 * i + 1] = x[3 * i + 2] = img.pre[i];
  const sess = sessions[key];
  const t0 = performance.now();
  const out = await sess.run({ [sess.inputNames[0]]: new ort.Tensor("float32", x, [1, S, S, 3]) });
  const ts = sess.outputNames.map((n) => out[n]);
  const featT = ts.find((t) => t.dims.length === 4), probT = ts.find((t) => t.dims.length === 2);
  const probs = Array.from(probT.data);
  const cam = gradcam(featT.data, featT.dims, probs, heads[key].head);
  const ms = performance.now() - t0;
  const { overlay, attention, heat, zones } = await ask({ type: "overlay", id: img.id, cam });
  const idx = probs.indexOf(Math.max(...probs));
  const f = Explain.features(heat, zones, S, attention, img.view, img.box);
  const ex = Explain.explain(f, { label: C.CLASS_NAMES[idx], confidence: probs[idx], truth: img.true_label, view: img.view, box: img.box, pretty });
  return {
    probs: Object.fromEntries(C.CLASS_NAMES.map((c, i) => [c, probs[i]])),
    label: C.CLASS_NAMES[idx], confidence: probs[idx], inference_ms: ms, attention, camUrl: toDataUrl(overlay, null, 0.92),
    f, ex, ...(DEV ? { heat, zones } : {}),
  };
}

// ---------- image pipeline ----------
async function decode(blob) {
  // trust the file signature, not the name or MIME type (like inference.load_image: JPEG, PNG or WebP only)
  const b = new Uint8Array(await blob.slice(0, 12).arrayBuffer());
  const isJpeg = b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff;
  const isPng = b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47;
  const isWebp = String.fromCharCode(...b.slice(0, 4)) === "RIFF" && String.fromCharCode(...b.slice(8, 12)) === "WEBP";
  if (!(isJpeg || isPng || isWebp)) throw new Error("type");
  const bmp = await createImageBitmap(blob, { imageOrientation: "from-image" }); // honours EXIF rotation like exif_transpose
  const cvs = new OffscreenCanvas(bmp.width, bmp.height);
  const ctx = cvs.getContext("2d");
  ctx.drawImage(bmp, 0, 0);
  return ctx.getImageData(0, 0, bmp.width, bmp.height);
}

function toDataUrl(imageData, size, quality = 0.88) {
  const scale = size ? Math.min(1, size / Math.max(imageData.width, imageData.height)) : 1;
  const src = document.createElement("canvas");
  src.width = imageData.width; src.height = imageData.height;
  src.getContext("2d").putImageData(imageData, 0, 0);
  const out = document.createElement("canvas");
  out.width = Math.max(1, Math.round(imageData.width * scale)); out.height = Math.max(1, Math.round(imageData.height * scale));
  out.getContext("2d").drawImage(src, 0, 0, out.width, out.height);
  return out.toDataURL("image/jpeg", quality);
}

// ---------- logic (ported from pages/predict.py) ----------
const keys = () => (state.mode === "both" ? Object.keys(D.models) : [state.mode]);
const active = () => state.images.map((img, i) => [i + 1, img]).filter(([, img]) => img.on);
const ready = () => loadState === "ready";

function combine(rs) {
  const probs = Object.fromEntries(C.CLASS_NAMES.map((c) => [c, rs.reduce((s, r) => s + r.probs[c], 0) / rs.length]));
  const label = C.CLASS_NAMES.reduce((a, b) => (probs[b] > probs[a] ? b : a));
  return { probs, label, confidence: probs[label] };
}

function modelResult(k) {
  const rs = active().map(([, img]) => img.results[k]);
  return rs.length && rs.every(Boolean) ? [rs, combine(rs)] : [null, null];
}

const barsHtml = (probs, label) => `<div class="bars">${[...C.CLASS_NAMES].sort((a, b) => probs[b] - probs[a]).map((c) =>
  `<div class="bar-row${c === label ? " top" : ""}"><span>${pretty(c)}</span>` +
  `<div class="bar" role="img" aria-label="${pretty(c)} ${pct(probs[c])}"><span style="--p:${(probs[c] * 100).toFixed(1)}%"></span></div>` +
  `<span class="v">${pct(probs[c])}</span></div>`).join("")}</div>`;

const truthChip = (label, truth) => !truth ? "" : label === truth
  ? `<span class="chip ok">${icon("check")}Correct</span>`
  : `<span class="chip bad">${icon("close")}Wrong, the label is ${pretty(truth).toLowerCase()}</span>`;

const VERDICT_ICON = { ok: "check", warn: "warning", unclear: "help", bad: "close" };
const verdictChip = (ex) => `<span class="chip ${ex.kind}">${icon(VERDICT_ICON[ex.kind])}${esc(ex.badge)}</span>`;

/** One line under a combined result: how many views had a believable reason. */
function reliabilityLine(rs, comb, truth, n) {
  const good = rs.filter((r) => r.ex.kind === "ok").length;
  if (!truth) return `${good} of ${n} views show plausible reasoning.`;
  const what = truth === "notumor" ? "spread evenly over the brain" : "looked at the tumor";
  if (comb.label !== truth) return `Wrong overall. ${good} of ${n} views ${what}.`;
  return good === n ? `Correct overall, and all ${n} views ${what}.` : `Correct overall, but only ${good} of ${n} views ${what}.`;
}

// ---------- renderers ----------
function renderStatus() {
  $("status").innerHTML = loadState === "loading"
    ? `<span class="chip" role="status"><span class="spinner" aria-hidden="true"></span>Loading models: ${Math.round(Object.values(loaded).reduce((a, b) => a + b, 0) / 1e6)} of ${D.downloadMb} MB…</span>`
    : loadState === "error"
      ? `<span class="chip bad" role="status">${icon("error")}The models could not load. Reload the page, or try another browser.</span>`
      : `<span class="chip ok" role="status">${icon("check_circle")}Ready, runs on your device</span>`;
}

function renderInput() {
  const box = $("input"), imgs = state.images;
  const dis = !ready() || state.busy ? " disabled" : "";
  if (!imgs.length) {
    box.innerHTML = `<div class="viewer wide"><div class="ticks"><i></i><i></i><i></i><i></i></div>
      <div class="drop" data-drop>${icon("center_focus_weak")}
      <strong>Drop 1–${C.MAX_IMAGES} MRI images of the same patient</strong>
      <p>Axial, coronal or sagittal. JPG, PNG or WebP, up to ${C.MAX_UPLOAD_MB} MB each. Processed on your device, never uploaded.</p>
      <button type="button" class="btn" data-act="pick"${!ready() ? " disabled" : ""}>${icon("upload_file")}<span>Choose images</span></button></div></div>`;
    return;
  }
  const caseName = state.case ? D.cases.find((c) => c.id === state.case)?.name : "";
  const slots = imgs.map((img, i) => `<div class="slot">
      <button type="button" class="slot-pick" data-act="toggle" data-id="${img.id}" aria-pressed="${img.on}"
        aria-label="Image ${i + 1}: ${img.on ? "included" : "not included"} in the result"><img src="${img.thumb}" alt=""><span class="num-badge">${i + 1}</span></button>
      <div class="slot-bar"><button type="button" class="icon-btn" data-act="remove" data-id="${img.id}" aria-label="Remove image ${i + 1}">${icon("close")}</button></div>
    </div>`).join("");
  const add = imgs.length < C.MAX_IMAGES
    ? `<button type="button" class="slot add" data-act="pick"${dis}>${icon("add_photo_alternate")}<span>Add another view</span></button>` : "";
  box.innerHTML = (caseName ? `<p class="t-small m-0 mb-2">Example case: <b>${esc(caseName)}</b></p>` : "") +
    `<div class="slots" data-drop>${slots}${add}</div>
     <div class="flex items-center gap-3 mt-3"><button type="button" class="btn btn-ghost" data-act="clear">${icon("restart_alt")}<span>Start over</span></button></div>`;
}

function renderSummary() {
  const box = $("summary"), imgs = active().map(([, i]) => i);
  if (!imgs.length) {
    box.innerHTML = "";
    return;
  }
  const done = keys().map(modelResult);
  if (state.busy || !done.every(([rs]) => rs)) {
    const n = imgs.filter((img) => keys().every((k) => img.results[k])).length;
    box.innerHTML = `<span class="chip" role="status"><span class="spinner" aria-hidden="true"></span>Analysing image ${Math.min(n + 1, imgs.length)} of ${imgs.length}…</span>`;
    return;
  }
  const multi = imgs.length > 1;
  const labels = new Set(imgs.map((i) => i.true_label));
  const truth = labels.size === 1 ? [...labels][0] : null;
  const cols = [];
  keys().forEach((k, j) => {
    const [rs, comb] = done[j], name = D.models[k];
    const chip = truthChip(comb.label, truth);
    const rel = multi ? `<p class="explain m-0">Note: ${esc(reliabilityLine(rs, comb, truth, rs.length))}</p>` : "";
    cols.push(`<div class="flex flex-col gap-3"><div class="verdict">${name}: ${pretty(comb.label)}</div>
      <div class="flex flex-wrap gap-2">${chip}</div>${rel}${barsHtml(comb.probs, comb.label)}</div>`);
  });
  let html = cols.length > 1 ? `<div class="pair">${cols.join("")}</div>` : cols[0];
  box.innerHTML = html;
}

function renderCards() {
  const box = $("cards"), act = active();
  if (!act.length) { box.innerHTML = ""; return; }
  const cards = act.map(([num, img]) => {
    const rs = Object.fromEntries(keys().map((k) => [k, img.results[k]]));
    const view = img.view ? " · " + img.view[0].toUpperCase() + img.view.slice(1) : "";
    const head = `<div class="rhead"><b>Image ${num}${view}</b></div>`;
    if (!Object.values(rs).every(Boolean)) {
      return `<article class="rcard" aria-busy="true">${head}<div class="shots"><figure class="shot"><div class="ph scan"></div><figcaption>Analysing…</figcaption></figure></div></article>`;
    }
    const shots = [[img.preUrl, "Preprocessed"]];
    for (const [k, r] of Object.entries(rs)) {
      shots.push([r.camUrl, `${D.short[k]} Heatmap`]);
    }
    const b = img.box ? `<i class="tbox" aria-hidden="true" title="Tumor location" style="left:${img.box[0] * 100}%;top:${img.box[1] * 100}%;width:${(img.box[2] - img.box[0]) * 100}%;height:${(img.box[3] - img.box[1]) * 100}%"></i>` : "";
    const figs = shots.map(([u, c]) => `<figure class="shot"><div class="pic"><img src="${u}" alt="Image ${num}">${b}</div><figcaption>${c}</figcaption></figure>`).join("");
    const brain = Object.entries(rs).filter(([, r]) => r.ex.inside != null).map(([k, r]) =>
      `<p>${D.short[k]}: ${r.ex.inside < Explain.T.inside ? "only " : ""}${(r.ex.inside * 100).toFixed(1)}% of where it looked is brain tissue.</p>`).join("");
    const parts = Object.entries(rs).map(([k, r]) => `<div class="rmodel"><div class="flex flex-wrap items-baseline gap-x-3">
        <b class="rverdict">${D.models[k]}: ${pretty(r.label)}</b></div>
        <div class="flex flex-wrap gap-2">${verdictChip(r.ex)}</div>${barsHtml(r.probs, r.label)}
        <div class="explain">${r.ex.lines.map((l, i) => `<p>${i ? "" : "Creator's note: "}${esc(l)}</p>`).join("")}</div></div>`).join("");
    return `<article class="rcard">${head}<div class="shots n${shots.length}">${figs}</div>${brain ? `<div class="explain">${brain}</div>` : ""}${parts}</article>`;
  });
  box.innerHTML = `<h2 class="t-h3 m-0">Per-image results</h2><div class="rcards">${cards.join("")}</div>`;
}

const recentKey = "mri-recent";
const getRecent = () => { try { return JSON.parse(sessionStorage.getItem(recentKey)) || []; } catch { return []; } };

function renderRecent() {
  const items = getRecent(), box = $("recent");
  if (!items.length) { box.innerHTML = ""; return; }
  box.innerHTML = `<h2 class="t-h3 m-0">Recent predictions in this session</h2><div class="recent">${items.map((it, i) =>
    `<button type="button" data-act="reopen" data-i="${i}" aria-label="Show again: ${esc(it.label)}"><img src="${it.thumb}" alt="">` +
    `<span>${esc(it.label)}</span><span class="t-tiny">${it.conf} · ${it.images.length} img</span></button>`).join("")}</div>`;
}

function renderAll() {
  renderInput(); renderSummary(); renderCards();
  document.querySelectorAll("button.case").forEach((b) => {
    b.setAttribute("aria-pressed", String(state.case === b.dataset.case));
    b.disabled = !ready() || state.busy;
  });
  document.querySelectorAll(".seg button").forEach((b) => (b.disabled = !ready()));
}

let toastTimer;
function notify(text) {
  const t = $("toast");
  t.textContent = text; t.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => (t.hidden = true), 4500);
}

// ---------- actions ----------
async function newImage(blob, view = null, trueLabel = null, box = null) {
  const pixels = await decode(blob);
  return { id: nextId++, pixels, view, true_label: trueLabel, box, thumb: toDataUrl(pixels, 320), pre: null, results: {}, on: true };
}

function startBatch(caseId = null) { Object.assign(state, { images: [], case: caseId, batch: Date.now() + Math.random() }); }

async function analyse() {
  if (state.busy || !ready()) { renderAll(); return; }
  state.busy = true; renderAll();
  try {
    let todo;
    while ((todo = state.images.flatMap((img) => keys().filter((k) => !img.results[k]).map((k) => [img, k]))[0])) {
      const [img, k] = todo;
      try {
        await new Promise((r) => setTimeout(r)); // let the "Analysing…" state paint
        img.results[k] = await predict(img, k);
      } catch (e) {
        console.error(e);
        notify("One image could not be analysed and was removed. Try another scan.");
        state.images = state.images.filter((x) => x !== img);
        continue;
      }
      renderSummary(); renderCards();
    }
  } finally { state.busy = false; }
  renderAll();
  recordRecent();
}

function recordRecent() {
  const [rs, comb] = modelResult(keys()[0]);
  if (!rs) return;
  const entry = { batch: state.batch, case: state.case, thumb: state.images[0].thumb, label: pretty(comb.label), conf: pct(comb.confidence),
    images: state.images.map((img) => ({ url: toDataUrl(img.pixels, 512, 0.9), view: img.view, true_label: img.true_label, box: img.box })) };
  const recent = [entry, ...getRecent().filter((r) => r.batch !== state.batch)].slice(0, C.RECENT_MAX);
  try { sessionStorage.setItem(recentKey, JSON.stringify(recent)); } catch { /* storage full: skip the strip */ }
  renderRecent();
}

async function addFiles(files) {
  if (!ready()) { notify("The model is still loading. Try again in a few seconds."); return; }
  if (state.case || !state.images.length) startBatch();
  let skipped = 0;
  for (const f of files) {
    if (state.images.length >= C.MAX_IMAGES) { skipped++; continue; }
    if (f.size > C.MAX_UPLOAD_MB * 1024 * 1024) { notify(`${f.name} is over ${C.MAX_UPLOAD_MB} MB.`); continue; }
    try { state.images.push(await newImage(f)); } catch { notify(`${f.name} is not a JPG, PNG or WebP image.`); }
  }
  if (skipped) notify(`Up to ${C.MAX_IMAGES} images per patient; ${skipped} ignored.`);
  await analyse();
  $("cards").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function pickCase(id) {
  const c = D.cases.find((x) => x.id === id);
  startBatch(id); renderAll();
  for (const s of c.images) {
    try {
      const blob = await fetch("samples/" + s.filename).then((r) => { if (!r.ok) throw new Error(r.status); return r.blob(); });
      state.images.push(await newImage(blob, s.view, s.true_label, s.box));
    } catch { notify("An example image could not be opened."); }
  }
  await analyse();
}

async function reopen(i) {
  const it = getRecent()[i];
  if (!it) return;
  startBatch(it.case);
  state.batch = it.batch;
  for (const x of it.images) state.images.push(await newImage(await (await fetch(x.url)).blob(), x.view, x.true_label, x.box));
  await analyse();
}

function toggle(id) {
  const img = state.images.find((x) => x.id === id);
  if (img.on && state.images.filter((x) => x.on).length === 1) return; // keep at least one image in the result
  img.on = !img.on;
  renderAll();
}

function removeImage(id) {
  state.images = state.images.filter((x) => x.id !== id);
  state.case = null; // a partial example case is no longer that case
  if (!state.images.some((x) => x.on)) state.images.forEach((x) => (x.on = true));
  renderAll();
}

// ---------- wiring ----------
const fileInput = $("file");
fileInput.addEventListener("change", () => { const fs = [...fileInput.files]; fileInput.value = ""; addFiles(fs); });

document.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b || b.disabled) return;
  if (b.matches("button.case")) return void pickCase(b.dataset.case);
  if (b.closest(".seg")) {
    state.mode = b.dataset.mode;
    document.querySelectorAll(".seg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    return void analyse();
  }
  const act = b.dataset.act, id = Number(b.dataset.id);
  if (act === "pick") fileInput.click();
  else if (act === "toggle") toggle(id);
  else if (act === "remove") removeImage(id);
  else if (act === "clear") { startBatch(); renderAll(); }
  else if (act === "reopen") reopen(Number(b.dataset.i));
});
document.addEventListener("files-dropped", (e) => addFiles(e.detail));

renderStatus();
renderAll();
renderRecent();
worker.postMessage({ type: "init", cfg: C, jet: D.jet, opencvUrl: D.opencvUrl });
loadAll();
