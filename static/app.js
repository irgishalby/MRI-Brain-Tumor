// Small client-side behaviours that don't need a server round-trip.

// Compare slider: dragging the (invisible) range input moves the split between original and Grad-CAM.
document.addEventListener("input", (e) => {
  if (e.target.matches(".cmp input[type=range]")) {
    e.target.closest(".cmp").style.setProperty("--pos", e.target.value + "%");
  }
});

// Drop zones (any element with data-upload): forward dropped files to the hidden NiceGUI uploader.
["dragenter", "dragover"].forEach((t) =>
  document.addEventListener(t, (e) => {
    const zone = e.target.closest && e.target.closest("[data-upload]");
    if (!zone) return;
    e.preventDefault();
    zone.classList.add("over");
  })
);
document.addEventListener("dragleave", (e) => {
  const zone = e.target.closest && e.target.closest("[data-upload]");
  if (zone && !zone.contains(e.relatedTarget)) zone.classList.remove("over");
});
document.addEventListener("drop", (e) => {
  const zone = e.target.closest && e.target.closest("[data-upload]");
  if (!zone) return;
  e.preventDefault();
  zone.classList.remove("over");
  const up = getElement(Number(zone.dataset.upload));
  if (up && e.dataTransfer.files.length) up.$refs.qRef.addFiles([...e.dataTransfer.files].slice(0, 3));
});

// Anatomy explainer: tapping a class keeps it highlighted (hover does the same on desktop).
document.addEventListener("click", (e) => {
  const b = e.target.closest(".anatomy button[data-c]");
  if (!b) return;
  const on = b.getAttribute("aria-pressed") !== "true";
  b.closest(".anatomy").querySelectorAll("button[data-c]").forEach((x) => x.setAttribute("aria-pressed", "false"));
  b.setAttribute("aria-pressed", String(on));
});
