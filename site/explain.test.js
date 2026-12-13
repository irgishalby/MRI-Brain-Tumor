// node site/explain.test.js : verdict rules on synthetic heatmaps (thresholds were tuned on the examples, see explain.js)
const assert = require("assert");
const E = require("./explain.js");
const S = 224;

// head = centered disc; zones: 3 core, 2 surface, 1 rim band, 0 outside
const zones = new Uint8Array(S * S);
for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
  const d = Math.hypot(x - S / 2, y - S / 2);
  zones[y * S + x] = d < 70 ? 3 : d < 90 ? 2 : d < 102 ? 1 : 0;
}
const blob = (spots, sigma = 10) => Float32Array.from({ length: S * S }, (_, i) =>
  spots.reduce((m, [cx, cy]) => Math.max(m, Math.exp(-(((i % S) - cx * S) ** 2 + (Math.floor(i / S) - cy * S) ** 2) / (2 * sigma ** 2))), 0));
const run = (heat, ctx) => {
  let tot = 0, ins = 0;
  heat.forEach((h, i) => { tot += h; if (zones[i] >= 2) ins += h; });
  return E.explain(E.features(heat, zones, S, ins / tot, ctx.view, ctx.box), ctx);
};

const box = [0.4, 0.4, 0.6, 0.6];
assert.equal(run(blob([[0.5, 0.5]]), { label: "glioma", confidence: 0.8, truth: "glioma", view: "coronal", box }).kind, "ok");
assert.equal(run(blob([[0.5, 0.5]]), { label: "pituitary", confidence: 0.8, truth: "glioma", view: "coronal", box }).kind, "bad");
assert.equal(run(blob([[0.5, 0.04]]), { label: "glioma", confidence: 0.8, truth: "glioma", view: "coronal", box }).kind, "warn"); // outside the head
assert.equal(run(blob([[0.22, 0.25], [0.78, 0.25], [0.78, 0.75], [0.22, 0.75]], 5), { label: "glioma", confidence: 0.95, truth: "glioma", view: "coronal", box }).kind, "unclear");
const flat = run(blob([[0.5, 0.5]]).map((v) => v * 0.01), { label: "notumor", confidence: 1, truth: "notumor", view: "axial" });
assert.equal(flat.kind, "unclear");
assert.match(flat.lines.join(" "), /image style/);
assert.equal(run(blob([[0.5, 0.5]], 60), { label: "notumor", confidence: 0.9, truth: "notumor", view: "axial" }).kind, "ok"); // diffuse
assert.equal(run(blob([[0.5, 0.5]]), { label: "glioma", confidence: 0.8, view: null }).badge, "Reasoning looks plausible"); // upload
assert.equal(run(blob([[0.5, 0.04]]), { label: "glioma", confidence: 0.8, view: null }).badge, "Reasoning questionable");
console.log("explain.js: all checks passed");
