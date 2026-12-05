document.addEventListener("DOMContentLoaded", function () {
  var toggle = document.querySelector(".nav-toggle");
  var navigation = document.querySelector(".main-nav");
  if (toggle && navigation) {
    toggle.addEventListener("click", function () {
      var expanded = toggle.getAttribute("aria-expanded") === "true";
      toggle.setAttribute("aria-expanded", String(!expanded));
      navigation.classList.toggle("is-open", !expanded);
    });
  }

  document.addEventListener("click", async function (event) {
    var button = event.target.closest(".delete-analysis");
    if (!button) return;
    button.disabled = true;
    try {
      var response = await fetch("/api/videos/" + encodeURIComponent(button.dataset.jobId), {
        method: "DELETE",
        headers: { "Accept": "application/json" }
      });
      var payload = await response.json();
      if (!response.ok || !payload.success) {
        throw new Error(payload.error && payload.error.message || "Could not delete the analysis.");
      }
      var row = button.closest("tr");
      if (row) row.remove();
      var remaining = document.querySelectorAll(".history-table tbody tr").length;
      if (remaining === 0) {
        window.location.reload();
        return;
      }
      var counter = document.querySelector(".count-chip");
      if (counter) counter.textContent = remaining + " records";
    } catch (error) {
      var message = document.getElementById("history-message");
      if (message) {
        message.textContent = error.message;
        message.hidden = false;
      }
      button.disabled = false;
    }
  });
});
