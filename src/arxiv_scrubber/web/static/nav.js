// Navigation groups: dropdowns on wide screens (one open at a time, closed by Escape, an outside click or tabbing away), always open under the mobile menu.
const groups = document.querySelectorAll(".nav-group");
const mobile = window.matchMedia("(max-width: 767px)");
const syncGroups = () => groups.forEach((group) => { group.open = mobile.matches; });
const closeGroups = (except) => groups.forEach((group) => { if (group !== except) group.open = false; });
syncGroups();
mobile.addEventListener("change", syncGroups);
groups.forEach((group) => {
  group.addEventListener("toggle", () => { if (group.open && !mobile.matches) closeGroups(group); });
  group.addEventListener("focusout", (event) => {
    if (!mobile.matches && event.relatedTarget && !group.contains(event.relatedTarget)) group.open = false;
  });
});
document.addEventListener("click", (event) => {
  if (!mobile.matches && !(event.target instanceof Element && event.target.closest(".nav-group"))) closeGroups(null);
});
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || mobile.matches) return;
  const open = document.querySelector(".nav-group[open]");
  if (open) {
    open.open = false;
    open.querySelector("summary").focus();
  }
});
