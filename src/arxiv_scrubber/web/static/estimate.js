// Estimate slots: a 422 answer is a message to show in the slot, and the identifier box feeds the estimated count.
document.addEventListener("htmx:beforeSwap", (event) => {
  const slot = event.detail.target;
  if (slot instanceof Element && slot.matches("[data-estimate-slot]") && event.detail.xhr.status === 422) {
    event.detail.shouldSwap = true;
    event.detail.isError = false;
  }
});
document.addEventListener("input", (event) => {
  const box = event.target;
  if (!(box instanceof HTMLTextAreaElement) || box.id !== "arxiv_ids") return;
  const count = box.value.split(/[\s,;]+/).filter(Boolean).length;
  const field = document.getElementById("estimate-count");
  if (field instanceof HTMLInputElement) field.value = String(Math.max(count, 1));
});
