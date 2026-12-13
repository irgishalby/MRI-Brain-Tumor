// Small behaviours shared by every page of the static site.
"use strict";

// Theme toggle: remembered per browser; the inline script in <body> applies it before paint.
document.querySelector(".theme-btn")?.addEventListener("click", () => {
  const dark = document.body.classList.toggle("body--dark");
  try { localStorage.setItem("theme", dark ? "dark" : "light"); } catch { /* private mode */ }
});

// Compare slider: dragging the (invisible) range input moves the split between original and Grad-CAM.
document.addEventListener("input", (e) => {
  if (e.target.matches(".cmp input[type=range]")) {
    e.target.closest(".cmp").style.setProperty("--pos", e.target.value + "%");
  }
});

// Drop zones (any element with data-drop): hand dropped files to the Predict page.
const zoneOf = (e) => e.target.closest && e.target.closest("[data-drop]");
["dragenter", "dragover"].forEach((t) =>
  document.addEventListener(t, (e) => {
    const zone = zoneOf(e);
    if (!zone) return;
    e.preventDefault();
    zone.classList.add("over");
  })
);
document.addEventListener("dragleave", (e) => {
  const zone = zoneOf(e);
  if (zone && !zone.contains(e.relatedTarget)) zone.classList.remove("over");
});
document.addEventListener("drop", (e) => {
  const zone = zoneOf(e);
  if (!zone) return;
  e.preventDefault();
  zone.classList.remove("over");
  if (e.dataTransfer.files.length) document.dispatchEvent(new CustomEvent("files-dropped", { detail: [...e.dataTransfer.files] }));
});

// Anatomy explainer: tapping a class keeps it highlighted (hover does the same on desktop).
document.addEventListener("click", (e) => {
  const b = e.target.closest(".anatomy button[data-c]");
  if (!b) return;
  const on = b.getAttribute("aria-pressed") !== "true";
  b.closest(".anatomy").querySelectorAll("button[data-c]").forEach((x) => x.setAttribute("aria-pressed", "false"));
  b.setAttribute("aria-pressed", String(on));
});
