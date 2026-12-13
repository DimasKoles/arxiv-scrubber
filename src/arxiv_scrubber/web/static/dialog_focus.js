document.addEventListener("htmx:afterSwap", (event) => {
  const target = event.detail.target;
  if (target.id !== "popup" && target.id !== "popup-box") return;

  const dialog = document.getElementById("connection-dialog");
  const heading = document.getElementById("popup-title");
  if (!dialog || !heading) return;

  dialog.scrollIntoView({
    block: "start",
    behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
  });
  heading.focus({ preventScroll: true });
});
