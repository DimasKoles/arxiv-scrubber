// Keeps aria-expanded of the field-help buttons in step with the native <details> and lets Escape close an open panel.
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
