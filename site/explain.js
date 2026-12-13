// Plain-language explanation of a Grad-CAM heatmap: where the model looked, whether that place makes
// sense for the predicted class, and whether to trust the result. Pure functions, no DOM.
// Inputs come from worker.js: `heat` (S*S, 0-1, the CAM resized to the model input) and `zones`
// (S*S: 0 outside the head, 1 skull rim / scalp band, 2 brain surface, 3 deep brain).
"use strict";

const Explain = (() => {
  // Tuned on the 12 example images (see README "Explanations"). Change here, then rebuild.
  const T = {
    hotRel: 0.5,          // a pixel is "hot" when heat >= hotRel * max heat
    flatMax: 0.25,        // max heat below this = flat map (the gradient was near zero)
    inside: 0.45,         // share of all heat inside the brain below this = "mostly outside"
    outsideHot: 0.5,      // share of hot energy outside the brain at or above this = looked outside
    edge: 0.45,           // share of hot energy on the skull rim band at or above this = traces the skull edge
    overlap: 0.3,         // share of hot energy inside the tumor box at or above this = looked at the tumor ...
    boxMargin: 0.12,      // ... or the single hottest point lies in the box grown by this margin (broad maps, small tumors)
    spotRel: 0.35,        // blobs for the focus type are counted at heat >= spotRel * max
    diffuseArea: 0.18,    // hot area above this share of the image = diffuse
    minSpot: 0.002,       // hot blobs smaller than this share of the image are ignored
    scatterSpots: 3,      // at least this many blobs ...
    scatterLargest: 0.8,  // ... and the biggest holds less than this share of the hot area = scattered
    overconfident: 0.9,
    disagree: 0.3,        // centroid distance (fraction of image) at which two models "look at different places"
  };

  const REGION = {
    face: "the front of the head (forehead, eye sockets and sinuses)", rim: "the edge of the skull and the scalp", neck: "the neck",
    sella: "the skull base, where the pituitary gland sits", pf: "the back of the brain, near the brainstem and cerebellum",
    surface: "the outer surface of the brain, just under the skull", deep: "deep brain tissue",
  };
  const OUTSIDE = new Set(["face", "rim", "neck"]);
  const FOCUS = { focal: "a compact area", diffuse: "a broad area", scattered: "several separate spots" };
  const EXPECT = { glioma: ["deep", "pf"], meningioma: ["surface"], pituitary: ["sella"] };
  const WHERE = { glioma: "deep in the brain", meningioma: "on the brain surface", pituitary: "at the skull base" };

  /** Human label for a point. view = axial | coronal | sagittal | null (uploads: only inside/outside, surface/deep). */
  function regionAt(x, y, zone, view) {
    if (view === "axial" && y < 0.3) return "face"; // low axial slices: the orbits and sinuses sit inside the head outline
    if (zone <= 1) {
      if (view === "sagittal" && x < 0.35 && y > 0.3) return "face";
      if ((view === "coronal" || view === "sagittal") && y > 0.72) return "neck";
      return "rim";
    }
    const mid = Math.abs(x - 0.5);
    if (view === "axial") {
      if (mid < 0.12 && y < 0.55) return "sella";
      if (mid < 0.15 && y >= 0.55) return "pf";
    } else if (view === "coronal") {
      if (mid < 0.12 && y > 0.38 && y < 0.62) return "sella";
      if (mid < 0.2 && y >= 0.62) return "pf";
    } else if (view === "sagittal") {
      if (x > 0.4 && x < 0.62 && y > 0.35 && y < 0.6) return "sella";
      if (x > 0.55 && y > 0.5) return "pf";
    }
    return zone === 2 ? "surface" : "deep";
  }

  /** Cheap features of one heatmap (one pass + one flood fill over S*S pixels). */
  function features(heat, zones, S, attention, view, box) {
    let max = 0;
    for (let i = 0; i < heat.length; i++) if (heat[i] > max) max = heat[i];
    const cut = Math.max(T.hotRel * max, 1e-6), spotCut = Math.max(T.spotRel * max, 1e-6), hot = new Uint8Array(S * S);
    let peak = 0, E = 0, Eout = 0, Erim = 0, Ebox = 0, cx = 0, cy = 0, ox = 0, oy = 0, ix = 0, iy = 0, n = 0;
    for (let i = 0; i < heat.length; i++) {
      const h = heat[i];
      if (h > heat[peak]) peak = i;
      if (h >= spotCut) hot[i] = 1;
      if (h < cut) continue;
      n++;
      const x = (i % S + 0.5) / S, y = (Math.floor(i / S) + 0.5) / S;
      E += h; cx += h * x; cy += h * y;
      if (zones[i] <= 1) { Eout += h; ox += h * x; oy += h * y; } else { ix += h * x; iy += h * y; }
      if (zones[i] === 1) Erim += h;
      if (box && x >= box[0] && x <= box[2] && y >= box[1] && y <= box[3]) Ebox += h;
    }
    // blobs of hot pixels (4-connected)
    const seen = new Uint8Array(S * S), stack = [], sizes = [];
    for (let i = 0; i < hot.length; i++) {
      if (!hot[i] || seen[i]) continue;
      let size = 0;
      stack.push(i); seen[i] = 1;
      while (stack.length) {
        const j = stack.pop(), x = j % S;
        size++;
        for (const k of [j - S, j + S, x > 0 ? j - 1 : -1, x < S - 1 ? j + 1 : -1]) {
          if (k >= 0 && k < hot.length && hot[k] && !seen[k]) { seen[k] = 1; stack.push(k); }
        }
      }
      sizes.push(size);
    }
    const spots = sizes.filter((s) => s >= T.minSpot * S * S).sort((a, b) => b - a);
    const nSpot = sizes.reduce((a, b) => a + b, 0), area = n / (S * S), largest = spots.length ? spots[0] / nSpot : 0;
    const focus = max < T.flatMax ? "flat"
      : spots.length >= T.scatterSpots && largest < T.scatterLargest ? "scattered"
      : area > T.diffuseArea ? "diffuse" : "focal";
    const outsideShare = E ? Eout / E : 0, outside = outsideShare >= T.outsideHot, rimShare = E ? Erim / E : 0;
    const pkx = (peak % S + 0.5) / S, pky = (Math.floor(peak / S) + 0.5) / S, m = T.boxMargin;
    const peakInBox = !!box && pkx >= box[0] - m && pkx <= box[2] + m && pky >= box[1] - m && pky <= box[3] + m;
    // label the side that holds most of the hot energy, at that side's centroid
    const out = outside || rimShare >= T.edge; // a skull-edge map is described by where on the edge it sits
    const [px, py] = out ? [ox / Eout, oy / Eout] : E - Eout > 0 ? [ix / (E - Eout), iy / (E - Eout)] : [0.5, 0.5];
    const zoneAt = (x, y) => zones[Math.min(S - 1, Math.floor(y * S)) * S + Math.min(S - 1, Math.floor(x * S))];
    const region = view === "axial" && E && cy / E < 0.3 ? "face"
      : out ? regionAt(px, py, 0, view) : regionAt(px, py, Math.max(2, zoneAt(px, py)), view);
    let boxZone = 3; // a tumor box that reaches the brain surface counts as "surface"
    if (box) for (let y = Math.floor(box[1] * S); y < box[3] * S; y++) for (let x = Math.floor(box[0] * S); x < box[2] * S; x++) if (zones[y * S + x] === 2) boxZone = 2;
    const boxRegion = box ? regionAt((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, boxZone, view) : null;
    return {
      inside: attention, max, area, spots: spots.length, largest, focus, outsideShare, outside,
      rimShare, onSkullEdge: rimShare >= T.edge, peakInBox,
      tumorOverlap: box ? (E ? Ebox / E : 0) : null, x: E ? cx / E : 0.5, y: E ? cy / E : 0.5, region, boxRegion,
    };
  }

  const at = (r) => (r === "surface" ? "on " : r === "sella" ? "at " : "in ") + REGION[r];
  const pc = (v) => (v * 100).toFixed(1) + "%";

  /** -> { kind: ok | warn | unclear | bad, badge, lines[] }. truth = true label for examples, null for uploads. */
  function explain(f, { label, confidence, truth = null, view = null, box = null, pretty = (c) => c }) {
    const lines = [], R = REGION, tumor = (c) => c !== "notumor";
    const flatLine = () => `The heatmap is almost empty. The model is ${pc(confidence)} confident but shows no visible evidence.` +
      (confidence >= T.overconfident ? " Very high confidence with no focus often means it is relying on overall image style (contrast, brightness) instead of anatomy." : "");
    const outsideLine = (right) => `Model mostly looked at ${R[f.region]}, not at brain tissue.` +
      (right ? " The label is right, but likely for the wrong reason. Don't trust this view alone." : "");
    const edgeLine = "Attention traces the edge of the skull, not the brain. The model may be reacting to image borders or scanner artifacts.";
    const scatterLine = "Attention is split across several small spots with no clear focus. The prediction isn't anchored to one finding.";
    const regionOk = (c) => !EXPECT[c] || !view && c === "pituitary" || EXPECT[c].includes(f.region) || !view && c === "glioma" && f.region === "deep";
    let kind;

    if (truth && label !== truth) {
      kind = "bad";
      if (!tumor(label)) lines.push(`Missed the tumor. Attention stayed on ${R[f.region]}, so the model saw no tumor.` + (f.boxRegion ? ` The tumor sits ${at(f.boxRegion)}.` : ""));
      else if (!tumor(truth)) lines.push(`Saw a ${pretty(label).toLowerCase()} pattern at ${R[f.region]}, but this scan has no tumor.`);
      else {
        lines.push(`Predicted ${pretty(label).toLowerCase()} but looked at ${R[f.region]}` + (box && f.tumorOverlap < T.overlap && !f.peakInBox
          ? `, far from the tumor. The tumor sits ${at(f.boxRegion)}.` : "."));
        if (EXPECT[label]?.includes(f.region)) lines.push(`That spot is where ${pretty(label).toLowerCase()}s usually show up, which likely explains the mix-up.`);
      }
      if (f.focus === "flat") lines.push(flatLine());
    } else if (f.focus === "flat") {
      kind = "unclear"; lines.push(flatLine());
    } else if (truth && tumor(truth) && box && (f.tumorOverlap >= T.overlap || f.peakInBox)) {
      kind = "ok"; lines.push(`Model focused on ${f.focus === "diffuse" ? "a broad area centered on the tumor" : FOCUS[f.focus] + " right on the tumor"}, ${at(f.boxRegion)}. Matches the prediction.`);
    } else if (f.outside || f.inside < T.inside) {
      kind = "warn"; lines.push(outsideLine(!!truth));
    } else if (f.onSkullEdge) {
      kind = "warn"; lines.push(edgeLine);
    } else if (f.focus === "scattered") {
      kind = "unclear"; lines.push(scatterLine);
    } else if (!tumor(label)) {
      if (f.focus === "diffuse") { kind = "ok"; lines.push("Attention spread evenly over brain tissue with no hotspot. Consistent with a normal scan."); }
      else { kind = "unclear"; lines.push(`Model focused on a single spot at ${R[f.region]}, but a normal scan has nothing to focus on. The heatmap doesn't explain the no-tumor answer.`); }
    } else if (truth && box) {
      kind = "warn";
      lines.push(`Model looked at ${R[f.region]}, away from the tumor. The tumor sits ${at(f.boxRegion)}. The label is right, but likely for the wrong reason.`);
    } else if (regionOk(label)) {
      kind = "ok"; lines.push(`Model focused on ${FOCUS[f.focus]} at ${R[f.region]}, where ${pretty(label).toLowerCase()}s usually grow. Matches the prediction.`);
    } else {
      kind = "warn"; lines.push(`Model predicted ${pretty(label).toLowerCase()} but looked at ${R[f.region]}, not ${WHERE[label]}, where ${pretty(label).toLowerCase()}s grow.`);
    }

    // a flat map already says this, and its brain-tissue share is noise
    const flat = f.focus === "flat";
    if (!flat && confidence >= T.overconfident && kind !== "ok") lines.push("High confidence here is not backed by the heatmap.");
    const badge = truth
      ? { ok: "Correct, right reason", warn: "Correct, but wrong reason", unclear: "Correct, reason unclear", bad: `Wrong, the label is ${pretty(truth).toLowerCase()}` }[kind]
      : kind === "ok" ? "Reasoning looks plausible" : "Reasoning questionable";
    return { kind: truth ? kind : kind === "ok" ? "ok" : "warn", badge, lines, inside: flat ? null : f.inside };
  }

  /** Do two models look at different places? -> sentence or "". */
  function disagreement(a, b, nameA, nameB) {
    if (a.focus === "flat" || b.focus === "flat" || a.region === b.region || Math.hypot(a.x - b.x, a.y - b.y) <= T.disagree) return "";
    return `The two models looked at different places: ${nameA} at ${REGION[a.region]}, ${nameB} at ${REGION[b.region]}.`;
  }

  return { T, REGION, OUTSIDE, features, explain, disagreement, regionAt };
})();

if (typeof module !== "undefined") module.exports = Explain;
