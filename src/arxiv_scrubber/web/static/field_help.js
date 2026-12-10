// Keeps aria-expanded of the field-help buttons in step with the native <details>, and closes an open panel on Escape
// or on a press anywhere outside it (a press inside the panel keeps it open, so its text can be selected and copied).
document.addEventListener(
  "toggle",
  (event) => {
    const details = event.target;
    if (!(details instanceof HTMLDetailsElement) || !details.hasAttribute("data-field-help")) return;
    const summary = details.querySelector("summary");
    if (summary) summary.setAttribute("aria-expanded", String(details.open));
  },
  true,
);
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || !(event.target instanceof Element)) return;
  const details = event.target.closest("details[data-field-help][open]");
  if (!details) return;
  details.open = false;
  const summary = details.querySelector("summary");
  if (summary) summary.focus();
});
document.addEventListener("pointerdown", (event) => {
  const inside = event.target instanceof Element ? event.target.closest("details[data-field-help]") : null;
  document.querySelectorAll("details[data-field-help][open]").forEach((details) => {
    if (details !== inside) details.open = false;
  });
});
