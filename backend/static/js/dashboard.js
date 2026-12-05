document.addEventListener("DOMContentLoaded", async function () {
  var panel = document.getElementById("system-status");
  if (!panel) return;
  try {
    var response = await fetch(panel.dataset.statusUrl, { headers: { "Accept": "application/json" } });
    var payload = await response.json();
    if (!response.ok || !payload.success) return;
    var models = payload.data.models;
    var ready = document.querySelector(".system-ready");
    var device = document.querySelector(".system-device");
    var c3d = document.querySelector(".system-c3d");
    var detector = document.querySelector(".system-detector");
    var loaded = document.querySelector(".system-loaded");
    if (ready) ready.textContent = models.ready ? "Models available" : "Models missing";
    if (device) device.textContent = models.device.toUpperCase() + " · " + models.device_name;
    if (c3d) c3d.textContent = models.weights.c3d ? "Available" : "Missing";
    if (detector) detector.textContent = models.weights.anomaly_detector ? "Available" : "Missing";
    if (loaded) loaded.textContent = models.loaded ? "Loaded" : "Loads on first run";
  } catch (_error) {
    var ready = document.querySelector(".system-ready");
    if (ready) ready.textContent = "Status unavailable";
  }
});
