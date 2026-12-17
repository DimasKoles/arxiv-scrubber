document.addEventListener("htmx:afterSwap", (event) => {
  const target = event.detail.target;
  if (target.id === "popup" || target.id === "popup-box") {
    const dialog = document.getElementById("connection-dialog");
    const heading = document.getElementById("popup-title");
    if (dialog && heading) focusDialog(dialog, heading);
  }

  const dialog = target.querySelector(".spend-confirmation");
  const heading = dialog?.querySelector("h2");
  if (dialog && heading) focusDialog(dialog, heading);
});

function focusDialog(dialog, heading) {
  dialog.scrollIntoView({
    block: "start",
    behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
  });
  heading.focus({ preventScroll: true });
}
