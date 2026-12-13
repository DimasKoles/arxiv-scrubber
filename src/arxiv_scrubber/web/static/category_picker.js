// Category picker: search filter, and live "already subscribed" disabling in the method picker.
(function () {
  "use strict";

  function filter(picker) {
    var input = picker.querySelector("[data-picker-search]");
    var query = input.value.trim().toLowerCase();
    var shown = 0;
    picker.querySelectorAll("[data-picker-group]").forEach(function (group) {
      var matches = 0;
      group.querySelectorAll("[data-picker-row]").forEach(function (row) {
        var visible = query === "" || row.getAttribute("data-search").indexOf(query) !== -1;
        row.hidden = !visible;
        if (visible) matches += 1;
      });
      group.hidden = matches === 0;
      if (query !== "" && matches > 0) group.open = true;
      shown += matches;
    });
    if (query !== "") picker.querySelector("[data-picker-list]").open = true;
    var status = picker.querySelector("[data-picker-status]");
    status.textContent = query === "" ? "" : shown + " " + status.getAttribute("data-suffix");
  }

  // Chips above the collapsed list: one removable chip per ticked category, rebuilt from the checkboxes.
  function renderChips(picker) {
    var list = picker.querySelector("[data-picker-chips]");
    var prefix = picker.getAttribute("data-remove-label");
    list.textContent = "";
    picker.querySelectorAll('[data-picker-row] input[type="checkbox"]:checked').forEach(function (box) {
      var label = box.parentNode.textContent.trim();
      var item = document.createElement("li");
      item.className = "category-chip";
      item.setAttribute("data-chip", box.value);
      var text = document.createElement("span");
      text.textContent = label;
      var remove = document.createElement("button");
      remove.type = "button";
      remove.className = "chip-remove";
      remove.setAttribute("data-chip-remove", "");
      remove.setAttribute("aria-label", prefix + ": " + label);
      remove.textContent = "\u00d7";
      item.appendChild(text);
      item.appendChild(remove);
      list.appendChild(item);
    });
    list.hidden = list.children.length === 0;
  }

  function syncMethodPicker(subscribed, method) {
    var chosen = {};
    subscribed.querySelectorAll('input[type="checkbox"]:checked').forEach(function (box) {
      chosen[box.value] = true;
    });
    method.querySelectorAll("[data-picker-row]").forEach(function (row) {
      var box = row.querySelector('input[type="checkbox"]');
      var blocked = chosen[box.value] === true;
      box.disabled = blocked;
      if (blocked) box.checked = false;
      var reason = row.querySelector("[data-picker-reason]");
      if (reason) reason.hidden = !blocked;
    });
    renderChips(method);
  }

  var pickers = document.querySelectorAll("[data-category-picker]");
  pickers.forEach(function (picker) {
    renderChips(picker);
    picker.addEventListener("change", function () {
      renderChips(picker);
    });
    picker.querySelector("[data-picker-chips]").addEventListener("click", function (event) {
      var remove = event.target.closest("[data-chip-remove]");
      if (!remove) return;
      var code = remove.parentNode.getAttribute("data-chip");
      picker.querySelectorAll('[data-picker-row] input[type="checkbox"]').forEach(function (box) {
        if (box.value === code) {
          box.checked = false;
          box.dispatchEvent(new Event("change", { bubbles: true }));
        }
      });
    });
    picker.querySelector("[data-picker-search]").addEventListener("input", function () {
      filter(picker);
    });
    // Enter in the search box must filter, not submit the profile form.
    picker.querySelector("[data-picker-search]").addEventListener("keydown", function (event) {
      if (event.key === "Enter") event.preventDefault();
    });
  });
  var subscribed = document.getElementById("categories");
  var method = document.getElementById("method_categories");
  if (subscribed && method) {
    subscribed.addEventListener("change", function () {
      syncMethodPicker(subscribed, method);
    });
  }
})();
