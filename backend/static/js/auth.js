document.addEventListener("DOMContentLoaded", function () {
  var form = document.querySelector("[data-auth-form]");
  if (!form) return;
  form.addEventListener("submit", function () {
    var button = form.querySelector('button[type="submit"]');
    if (!button) return;
    button.disabled = true;
    button.textContent = "Please wait…";
  });
});
