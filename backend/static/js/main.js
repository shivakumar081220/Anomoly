  var nativeFetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    var options = Object.assign({}, init || {});
    var isRequest = typeof Request !== "undefined" && input instanceof Request;
    var target = isRequest ? input.url : input;
    var method = String(options.method || (isRequest ? input.method : "GET")).toUpperCase();
    var url = new URL(target, window.location.href);
    if (
      url.origin === window.location.origin &&
      ["POST", "PUT", "PATCH", "DELETE"].indexOf(method) !== -1
    ) {
      var headers = new Headers(isRequest ? input.headers : {});
      new Headers(options.headers || {}).forEach(function (value, key) {
        headers.set(key, value);
      });
      var token = document.querySelector('meta[name="csrf-token"]');
      if (token) headers.set("X-CSRF-Token", token.content);
      options.headers = headers;
      options.credentials = options.credentials || "same-origin";
    }
    return nativeFetch(input, options).then(function (response) {
      if (
        response.status === 401 &&
        url.origin === window.location.origin &&
        url.pathname.indexOf("/api/") === 0 &&
        window.location.pathname !== "/login"
      ) {
        window.location.assign("/login?expired=1");
      }
      return response;
    });
  };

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

  var historyFilter = document.getElementById("history-filter");
  if (historyFilter) {
    historyFilter.addEventListener("change", function () {
      var filter = historyFilter.value;
      var rows = document.querySelectorAll(".history-table tbody tr");
      var visibleCount = 0;
      rows.forEach(function (row) {
        var matches = filter === "all" ||
          row.dataset.status === filter ||
          row.dataset.result === filter;
        row.hidden = !matches;
        if (matches) visibleCount += 1;
      });
      var empty = document.getElementById("history-filter-empty");
      if (empty) empty.hidden = visibleCount > 0;
    });
  }
});
