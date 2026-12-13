// Web Worker: OpenCV.js preprocessing (same steps as preprocessing.py) and the Grad-CAM overlay.
// OpenCV.js takes seconds (minutes on slow machines) to compile, so it lives here, off the main thread.
// Images never leave the visitor's device.
"use strict";

let C, D, cv = null, cvError = null;
const post = (m) => self.postMessage(m);
const pres = new Map(); // image id -> preprocessed Float32Array (reused for the overlay and by the second model)

/** Resolves with { cv }: never resolve a promise with the module itself, it is "thenable" and would loop forever. */
function waitForCv() {
  return new Promise((resolve, reject) => {
    let hooked = false;
    (function poll() {
      if (cvError) return reject(new Error("could not load OpenCV.js: " + cvError.message));
      const c = self.cv;
      if (c && c.Mat) return resolve({ cv: c });
      if (c && typeof c.then === "function" && !hooked) {
        hooked = true; // modularized build: wait for the runtime, then poll again
        c.then((m) => { if (m && m.Mat) self.cv = m; });
      }
      setTimeout(poll, 100); // no time limit: compiling OpenCV.js takes minutes on slow machines
    })();
  });
}

const morph = (src, dst, op, k) =>
  cv.morphologyEx(src, dst, op, k, new cv.Point(-1, -1), 1, cv.BORDER_CONSTANT, cv.morphologyDefaultBorderValue());

function percentile(hist, n, p) {
  // numpy.percentile (linear) over integer values given as a histogram
  const pos = (n - 1) * p / 100, lo = Math.floor(pos), frac = pos - lo;
  const at = (rank) => { let cum = 0; for (let v = 0; v < 256; v++) { cum += hist[v]; if (cum > rank) return v; } return 255; };
  const a = at(lo);
  return frac ? a + (at(Math.min(lo + 1, n - 1)) - a) * frac : a;
}

/** preprocessing.preprocess_np: crop the brain, normalize contrast, pad square, resize. -> Float32Array S*S (0-255). */
function preprocess(imageData) {
  const S = C.IMG_SIZE, P = C.PRE;
  const mats = [];
  const M = (m) => (mats.push(m), m);
  try {
    const rgba = M(cv.matFromImageData(imageData));
    let gray = M(new cv.Mat());
    cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
    const blur = M(new cv.Mat()), mask = M(new cv.Mat());
    cv.GaussianBlur(gray, blur, new cv.Size(5, 5), 0, 0, cv.BORDER_DEFAULT);
    cv.threshold(blur, mask, P.thresh, 255, cv.THRESH_BINARY);
    morph(mask, mask, cv.MORPH_OPEN, M(cv.Mat.ones(7, 7, cv.CV_8U)));
    morph(mask, mask, cv.MORPH_CLOSE, M(cv.Mat.ones(P.kernel, P.kernel, cv.CV_8U)));
    const contours = M(new cv.MatVector()), hier = M(new cv.Mat());
    cv.findContours(mask, contours, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    if (contours.size() > 0) {
      let best = 0, bestArea = -1;
      for (let i = 0; i < contours.size(); i++) {
        const c = contours.get(i), a = cv.contourArea(c);
        if (a > bestArea) { best = i; bestArea = a; } // first max on ties, like Python's max()
        c.delete();
      }
      const brain = M(cv.Mat.zeros(gray.rows, gray.cols, cv.CV_8U));
      cv.drawContours(brain, contours, best, new cv.Scalar(255), cv.FILLED);
      const masked = M(new cv.Mat());
      cv.bitwise_and(gray, brain, masked);
      const c = contours.get(best);
      const r = cv.boundingRect(c);
      c.delete();
      const roi = M(masked.roi(r));
      gray = M(roi.clone());
    }
    const h = gray.rows, w = gray.cols, px = gray.data;
    const hist = new Uint32Array(256);
    let n = 0;
    for (let i = 0; i < px.length; i++) if (px[i] > 0) { hist[px[i]]++; n++; }
    const g = new Float32Array(px.length);
    let lo = 0, hi = 0;
    if (n > 0) { lo = percentile(hist, n, P.p_low); hi = percentile(hist, n, P.p_high); }
    for (let i = 0; i < px.length; i++) {
      const v = px[i];
      g[i] = n > 0 && hi > lo ? (v > 0 ? Math.min(255, Math.max(0, (v - lo) / (hi - lo) * 255)) : 0) : v;
    }
    const s = Math.max(h, w), oy = (s - h) >> 1, ox = (s - w) >> 1;
    const canvas = new Float32Array(s * s);
    for (let y = 0; y < h; y++) canvas.set(g.subarray(y * w, y * w + w), (y + oy) * s + ox);
    const sq = M(cv.matFromArray(s, s, cv.CV_32F, canvas)), out = M(new cv.Mat());
    cv.resize(sq, out, new cv.Size(S, S), 0, 0, cv.INTER_AREA);
    return Float32Array.from(out.data32F);
  } finally {
    mats.forEach((m) => m.delete());
  }
}

function grayImageData(pre) {
  const S = C.IMG_SIZE, d = new ImageData(S, S);
  for (let i = 0; i < S * S; i++) {
    const v = Math.min(255, Math.max(0, Math.trunc(pre[i])));
    d.data[4 * i] = d.data[4 * i + 1] = d.data[4 * i + 2] = v; d.data[4 * i + 3] = 255;
  }
  return d;
}


/** Head zones on the S x S model input, one byte per pixel:
 *  0 outside the head, 1 skull rim / scalp band, 2 brain surface, 3 deep brain.
 *  The head is filled before eroding: dark areas inside it (ventricles on FLAIR, CSF) are 0 after the
 *  contrast stretch, and eroding those holes used to eat the brain around them (inference.brain_interior_mask). */
function headZones(pre) {
  const S = C.IMG_SIZE, mats = [];
  const M = (m) => (mats.push(m), m);
  const ker = (px) => M(cv.Mat.ones(2 * px + 1, 2 * px + 1, cv.CV_8U));
  const op = (f, src, px) => { const d = M(new cv.Mat()); f(src, d, ker(px), new cv.Point(-1, -1), 1, cv.BORDER_CONSTANT, cv.morphologyDefaultBorderValue()); return d; };
  try {
    const raw = M(new cv.Mat(S, S, cv.CV_8U)), head = M(cv.Mat.zeros(S, S, cv.CV_8U));
    for (let i = 0; i < S * S; i++) raw.data[i] = pre[i] > 0 ? 255 : 0;
    const contours = M(new cv.MatVector()), hier = M(new cv.Mat());
    cv.findContours(raw, contours, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    for (let i = 0; i < contours.size(); i++) cv.drawContours(head, contours, i, new cv.Scalar(255), cv.FILLED);
    const inner = op(cv.erode, head, C.BRAIN_ERODE_PX), core = op(cv.erode, inner, C.SURFACE_PX), ring = op(cv.dilate, head, C.BRAIN_ERODE_PX);
    const z = new Uint8Array(S * S);
    for (let i = 0; i < S * S; i++) z[i] = core.data[i] ? 3 : inner.data[i] ? 2 : ring.data[i] ? 1 : 0;
    return z;
  } finally {
    mats.forEach((m) => m.delete());
  }
}

/** inference.overlay + attention_inside_brain: cubic-resize the CAM, jet colors, blend; share of heat inside the brain.
 *  Also returns the resized heat and the head zones, for the explanation (explain.js). */
function overlayAndAttention(pre, { cam, H, W }) {
  const S = C.IMG_SIZE, mats = [];
  const M = (m) => (mats.push(m), m);
  try {
    const small = M(cv.matFromArray(H, W, cv.CV_32F, cam)), big = M(new cv.Mat());
    cv.resize(small, big, new cv.Size(S, S), 0, 0, cv.INTER_CUBIC);
    const heat = Float32Array.from(big.data32F, (v) => Math.max(0, v));
    const zones = headZones(pre);
    const out = new ImageData(S, S), a = C.HEATMAP_ALPHA;
    let inside = 0, total = 0;
    for (let i = 0; i < S * S; i++) {
      const h = heat[i];
      total += h; if (zones[i] >= 2) inside += h;
      const idx = Math.trunc(255 * Math.min(1, h)), base = Math.min(255, Math.max(0, Math.trunc(pre[i])));
      for (let ch = 0; ch < 3; ch++) out.data[4 * i + ch] = Math.round(D.jet[idx][ch] * a + base * (1 - a));
      out.data[4 * i + 3] = 255;
    }
    return { overlay: out, attention: inside / (total + 1e-8), heat, zones };
  } finally {
    mats.forEach((m) => m.delete());
  }
}


self.onmessage = async ({ data: m }) => {
  try {
    if (m.type === "init") {
      C = m.cfg; D = { jet: m.jet };
      try { importScripts(m.opencvUrl); } catch (e) { cvError = e; } // classic worker: cross-origin script allowed
      ({ cv } = await waitForCv());
      post({ type: "ready" });
    } else if (m.type === "pre") {
      let pre = pres.get(m.id), preImage = null;
      if (!pre) { pre = preprocess(m.pixels); pres.set(m.id, pre); preImage = grayImageData(pre); }
      post({ type: "reply", req: m.req, result: { pre, preImage } });
    } else if (m.type === "overlay") {
      post({ type: "reply", req: m.req, result: overlayAndAttention(pres.get(m.id), m.cam) });
    } else if (m.type === "forget") {
      pres.delete(m.id);
    }
  } catch (e) {
    post(m.req ? { type: "reply", req: m.req, error: String(e && e.message || e) } : { type: "error", message: String(e && e.message || e) });
  }
};
