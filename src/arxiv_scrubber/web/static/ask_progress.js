(() => {
  let timer;
  const progress = document.querySelector("#ask-progress");
  if (!progress) return;
  const elapsed = progress.querySelector("[data-elapsed]");
  document.body.addEventListener("htmx:beforeRequest", (event) => {
    if (!event.detail.elt?.matches("#ask-submit, #ask-result form")) return;
    const started = performance.now();
    elapsed.textContent = "0 s";
    timer = window.setInterval(() => {
      elapsed.textContent = `${Math.floor((performance.now() - started) / 1000)} s`;
    }, 250);
  });
  document.body.addEventListener("htmx:afterRequest", () => window.clearInterval(timer));
})();
