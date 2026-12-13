// Profile form: the methods consent shows once methods are typed, and Save waits for it.
(function () {
  "use strict";

  var form = document.querySelector("[data-profile-form]");
  var consent = form && form.querySelector("[data-methods-consent]");
  if (!consent) return;
  var methods = document.getElementById("methods");
  var box = consent.querySelector('input[type="checkbox"]');
  var hint = form.querySelector("[data-save-hint]");
  var saves = form.querySelectorAll("[data-profile-save]");

  function update() {
    var typed = methods.value.trim() !== "";
    consent.hidden = !typed;
    var blocked = typed && !box.checked;
    saves.forEach(function (button) {
      button.disabled = blocked;
    });
    hint.hidden = !blocked;
  }

  methods.addEventListener("input", update);
  box.addEventListener("change", update);
  update();
})();
