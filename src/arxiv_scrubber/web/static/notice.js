// Closes a dismissible element (notice or panel) on its [data-dismiss] button and removes an autohide notice once its fade-out ends.
document.addEventListener("click", (event) => {
  if (!(event.target instanceof Element)) return;
  const button = event.target.closest("[data-dismiss]");
  const target = button && button.closest("[data-dismissible]");
  if (target) target.remove();
});
document.addEventListener("animationend", (event) => {
  if (event.target instanceof Element && event.target.matches("[data-notice-autohide]")) event.target.remove();
});
