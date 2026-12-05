document.addEventListener("DOMContentLoaded", function () {
  var page = document.getElementById("camera-management");
  if (!page || !window.cameraApi) return;
  var form = document.getElementById("camera-form");
  var list = document.getElementById("camera-management-list");
  var feedback = document.getElementById("camera-form-feedback");
  var cameras = [];
  var editingId = null;
  var apiUrl = "/api/cameras";

  function showMessage(message, isError) {
    feedback.textContent = message || "";
    feedback.classList.toggle("is-error", Boolean(isError));
  }

  function monitoringActive(camera) {
    var status = camera.monitoring && camera.monitoring.connection_status;
    return status === "running" || status === "reconnecting" || status === "starting";
  }

  function makeAction(label, className, callback) {
    var button = document.createElement("button");
    button.type = "button";
    button.className = "button " + className;
    button.textContent = label;
    button.addEventListener("click", callback);
    return button;
  }

  function renderCameras() {
    list.textContent = "";
    document.getElementById("camera-list-count").textContent = String(cameras.length);
    if (!cameras.length) {
      var empty = document.createElement("div");
      empty.className = "empty-state compact";
      empty.textContent = "No cameras configured yet.";
      list.appendChild(empty);
      return;
    }
    cameras.forEach(function (camera) {
      var card = document.createElement("article");
      card.className = "camera-admin-card";
      var heading = document.createElement("div");
      heading.className = "camera-admin-heading";
      var info = document.createElement("div");
      var title = document.createElement("h3");
      title.textContent = camera.name;
      var location = document.createElement("small");
      location.textContent = camera.location || "Location not set";
      var source = document.createElement("small");
      source.textContent = camera.source_display;
      info.append(title, location, source);
      var state = document.createElement("span");
      state.className = "live-status-badge " +
        (camera.enabled ? "status-enabled" : "status-disabled");
      state.textContent = camera.enabled ? "ENABLED" : "DISABLED";
      heading.append(info, state);

      var status = document.createElement("p");
      status.className = "camera-admin-status";
      var monitoring = camera.monitoring || {};
      status.textContent = "Connection " + (monitoring.connection_status || "stopped") +
        " · " + (monitoring.processing_status || "idle") +
        " · " + (monitoring.anomaly_status || "normal") +
        " · score " + (monitoring.current_score == null
          ? "—"
          : Number(monitoring.current_score).toFixed(5));

      var settings = document.createElement("small");
      settings.className = "camera-admin-settings";
      settings.textContent =
        camera.sampling_fps + " scores/sec · threshold " +
        Number(camera.threshold).toFixed(5) + " · " +
        camera.recording_mode + " recording · " +
        (camera.has_credentials ? "credentials encrypted" : "no credentials");

      var actions = document.createElement("div");
      actions.className = "camera-admin-actions";
      actions.append(
        makeAction("Test connection", "button-secondary", function () {
          window.cameraApi.request(apiUrl + "/" + camera.id + "/test", { method: "POST" })
            .then(function (result) {
              showMessage(result.connected
                ? "Connection succeeded · " + result.width + "×" + result.height
                : result.message, !result.connected);
              refresh();
            })
            .catch(function (error) { showMessage(error.message, true); });
        }),
        makeAction(monitoringActive(camera) ? "Stop" : "Start", "button-secondary", function () {
          var action = monitoringActive(camera) ? "stop" : "start";
          window.cameraApi.request(apiUrl + "/" + camera.id + "/" + action, { method: "POST" })
            .then(refresh)
            .catch(function (error) { showMessage(error.message, true); });
        }),
        makeAction("Edit", "button-secondary", function () {
          beginEdit(camera);
        }),
        makeAction(camera.enabled ? "Disable" : "Enable", "button-secondary", function () {
          window.cameraApi.request(apiUrl + "/" + camera.id, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ enabled: !camera.enabled })
          }).then(refresh).catch(function (error) { showMessage(error.message, true); });
        }),
        makeAction("Remove", "button-danger", function () {
          if (!window.confirm("Remove " + camera.name + " and its live events/recordings?")) return;
          window.cameraApi.request(apiUrl + "/" + camera.id, { method: "DELETE" })
            .then(function () {
              if (editingId === camera.id) resetForm();
              showMessage("Camera and its stored live artifacts were removed.", false);
              return refresh();
            })
            .catch(function (error) { showMessage(error.message, true); });
        })
      );
      card.append(heading, status, settings, actions);
      list.appendChild(card);
    });
  }

  function value(id) {
    return document.getElementById(id).value;
  }

  function buildPayload() {
    var payload = {
      name: value("camera-name").trim(),
      location: value("camera-location").trim(),
      sampling_fps: Number(value("camera-sampling-fps")),
      threshold: Number(value("camera-threshold")),
      persistence_frames: Number(value("camera-persistence")),
      cooldown_seconds: Number(value("camera-cooldown")),
      pre_event_seconds: Number(value("camera-pre-event")),
      post_event_seconds: Number(value("camera-post-event")),
      recording_mode: value("camera-recording-mode"),
      alerts_enabled: document.getElementById("camera-alerts-enabled").checked,
      enabled: editingId
        ? cameras.find(function (camera) { return camera.id === editingId; }).enabled
        : true
    };
    var source = value("camera-source").trim();
    var username = value("camera-username");
    var password = value("camera-password");
    if (source) payload.source = source;
    if (username) payload.username = username;
    if (password) payload.password = password;
    if (editingId) {
      payload.clear_credentials =
        document.getElementById("camera-clear-credentials").checked;
    }
    return payload;
  }

  function beginEdit(camera) {
    editingId = camera.id;
    document.getElementById("camera-form-title").textContent = "Edit " + camera.name;
    document.getElementById("save-camera").textContent = "Save changes";
    document.getElementById("cancel-camera-edit").hidden = false;
    document.getElementById("camera-edit-help").hidden = false;
    document.querySelector(".camera-clear-credentials").hidden = false;
    document.getElementById("camera-source").required = false;
    document.getElementById("camera-id").value = camera.id;
    document.getElementById("camera-name").value = camera.name;
    document.getElementById("camera-source").value = "";
    document.getElementById("camera-username").value = "";
    document.getElementById("camera-password").value = "";
    document.getElementById("camera-location").value = camera.location;
    document.getElementById("camera-sampling-fps").value = camera.sampling_fps;
    document.getElementById("camera-threshold").value = camera.threshold;
    document.getElementById("camera-persistence").value = camera.persistence_frames;
    document.getElementById("camera-cooldown").value = camera.cooldown_seconds;
    document.getElementById("camera-pre-event").value = camera.pre_event_seconds;
    document.getElementById("camera-post-event").value = camera.post_event_seconds;
    document.getElementById("camera-recording-mode").value = camera.recording_mode;
    document.getElementById("camera-alerts-enabled").checked = camera.alerts_enabled;
    document.getElementById("camera-clear-credentials").checked = false;
    document.getElementById("camera-name").focus();
    showMessage("Edit mode · credentials remain hidden unless replaced.", false);
  }

  function resetForm() {
    form.reset();
    editingId = null;
    document.getElementById("camera-id").value = "";
    document.getElementById("camera-form-title").textContent = "Add a camera";
    document.getElementById("save-camera").textContent = "Add camera";
    document.getElementById("cancel-camera-edit").hidden = true;
    document.getElementById("camera-edit-help").hidden = true;
    document.querySelector(".camera-clear-credentials").hidden = true;
    document.getElementById("camera-source").required = true;
    document.getElementById("camera-sampling-fps").value = "2";
    document.getElementById("camera-threshold").value = "0.05";
    document.getElementById("camera-persistence").value = "3";
    document.getElementById("camera-cooldown").value = "30";
    document.getElementById("camera-pre-event").value = "3";
    document.getElementById("camera-post-event").value = "3";
    document.getElementById("camera-alerts-enabled").checked = true;
  }

  async function refresh() {
    try {
      var result = await window.cameraApi.request(apiUrl);
      cameras = result.cameras || [];
      renderCameras();
    } catch (error) {
      showMessage(error.message, true);
    }
  }

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    var method = editingId ? "PUT" : "POST";
    var url = editingId ? apiUrl + "/" + editingId : apiUrl;
    window.cameraApi.request(url, {
      method: method,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildPayload())
    }).then(function () {
      showMessage(editingId ? "Camera settings saved." : "Camera added.", false);
      resetForm();
      return refresh();
    }).catch(function (error) {
      showMessage(error.message, true);
    });
  });
  document.getElementById("cancel-camera-edit").addEventListener("click", resetForm);
  refresh();
  window.setInterval(refresh, 3000);
});
