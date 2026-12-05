document.addEventListener("DOMContentLoaded", function () {
  var page = document.getElementById("live-monitoring");
  if (!page || !window.cameraApi) return;
  var cameras = [];
  var recentEvents = [];
  var knownEventIds = new Set();
  var initializedEvents = false;
  var muted = false;
  var requestInFlight = false;
  var feedback = document.getElementById("live-feedback");
  var fullscreen = document.getElementById("camera-fullscreen");

  function setFeedback(message, isError) {
    feedback.textContent = message || "";
    feedback.classList.toggle("is-error", Boolean(isError));
  }

  function formatTime(value) {
    if (!value) return "—";
    var date = new Date(value);
    return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
  }

  function escapeText(value) {
    return String(value || "");
  }

  function visibleCameras() {
    var query = document.getElementById("camera-search").value.trim().toLowerCase();
    var filter = document.getElementById("camera-filter").value;
    var list = cameras.filter(function (camera) {
      var status = camera.monitoring || {};
      var connection = status.connection_status;
      var anomaly = status.anomaly_status;
      var matchesStatus = filter === "all" ||
        (filter === "disconnected" && connection !== "running" && connection !== "reconnecting") ||
        (filter === "normal" && connection === "running" && anomaly === "normal") ||
        (filter === "suspicious" && connection === "running" && anomaly === "suspicious") ||
        (filter === "anomaly" && connection === "running" && anomaly === "anomaly");
      var haystack = (camera.name + " " + camera.location).toLowerCase();
      return matchesStatus && (!query || haystack.indexOf(query) !== -1);
    });
    var sort = document.getElementById("camera-sort").value;
    list.sort(function (left, right) {
      if (sort === "name") return left.name.localeCompare(right.name);
      if (sort === "status") {
        return statusRank(left.monitoring) - statusRank(right.monitoring);
      }
      return timestamp(right.monitoring && right.monitoring.last_alert_at) -
        timestamp(left.monitoring && left.monitoring.last_alert_at);
    });
    return list;
  }

  function statusRank(status) {
    if (!status || status.connection_status !== "running") return 3;
    if (status.anomaly_status === "anomaly") return 0;
    if (status.anomaly_status === "suspicious") return 1;
    return 2;
  }

  function timestamp(value) {
    var parsed = value ? new Date(value).getTime() : 0;
    return Number.isFinite(parsed) ? parsed : 0;
  }

  function renderCameras() {
    var grid = document.getElementById("live-camera-grid");
    grid.textContent = "";
    var visible = visibleCameras();
    if (!cameras.length) {
      var empty = document.createElement("div");
      empty.className = "panel empty-state live-empty";
      empty.innerHTML = '<span class="empty-icon">◉</span><h3>No cameras configured</h3><p>Add a webcam or network stream to start monitoring.</p><a class="text-link" href="/cameras">Configure a camera →</a>';
      grid.appendChild(empty);
      return;
    }
    if (!visible.length) {
      var filtered = document.createElement("div");
      filtered.className = "panel empty-state live-empty";
      filtered.textContent = "No cameras match the current search and status filters.";
      grid.appendChild(filtered);
      return;
    }
    visible.forEach(function (camera) {
      var status = camera.monitoring || {};
      var connected = status.connection_status === "running";
      var anomalyStatus = status.anomaly_status || "normal";
      var card = document.createElement("article");
      card.className = "panel live-camera-card status-" +
        (connected ? anomalyStatus : "disconnected");
      card.dataset.cameraId = camera.id;

      var header = document.createElement("div");
      header.className = "live-camera-heading";
      var identity = document.createElement("div");
      var name = document.createElement("h2");
      name.textContent = camera.name;
      var location = document.createElement("small");
      location.textContent = camera.location || camera.source_display;
      identity.append(name, location);
      var badge = document.createElement("span");
      badge.className = "live-status-badge";
      badge.textContent = connected
        ? (anomalyStatus === "normal" ? "NORMAL" : anomalyStatus.toUpperCase())
        : status.connection_status === "reconnecting" ? "RECONNECTING" : "DISCONNECTED";
      header.append(identity, badge);
      card.appendChild(header);

      var preview = document.createElement("div");
      preview.className = "live-preview-wrap";
      if (connected || status.connection_status === "reconnecting") {
        var image = document.createElement("img");
        image.className = "live-preview";
        image.src = "/api/live/cameras/" + encodeURIComponent(camera.id) + "/stream.mjpg";
        image.alt = "Live feed from " + camera.name;
        image.onerror = function () {
          image.classList.add("feed-unavailable");
        };
        preview.appendChild(image);
        var liveTag = document.createElement("span");
        liveTag.className = "live-tag";
        liveTag.textContent = status.connection_status === "running" ? "LIVE" : "RECONNECTING";
        preview.appendChild(liveTag);
      } else {
        var unavailable = document.createElement("div");
        unavailable.className = "live-preview-unavailable";
        unavailable.textContent = status.error || "Preview unavailable · start monitoring";
        preview.appendChild(unavailable);
      }
      card.appendChild(preview);

      var measurements = document.createElement("div");
      measurements.className = "live-measurements";
      measurements.append(
        metric("Current raw score", status.current_score == null ? "—" : Number(status.current_score).toFixed(5)),
        metric("Threshold", Number(camera.threshold).toFixed(5)),
        metric("Processing FPS", Number(status.processing_fps || 0).toFixed(2)),
        metric("Inference latency", status.inference_latency_ms == null ? "—" : Number(status.inference_latency_ms).toFixed(0) + " ms"),
        metric("End-to-end delay", status.processing_delay_ms == null ? "—" : Number(status.processing_delay_ms).toFixed(0) + " ms"),
        metric("Dropped samples", String(status.dropped_frames || 0)),
        metric("Last score", formatTime(status.last_detection_at)),
        metric("Alerts today", String(status.events_today || 0)),
        metric("Recording", status.recording ? "On" : "Off"),
        metric("Last alert", formatTime(status.last_alert_at))
      );
      card.appendChild(measurements);
      var caveat = document.createElement("small");
      caveat.className = "live-score-caveat";
      caveat.textContent = "Uncalibrated score · rolling C3D feature window · not a probability";
      card.appendChild(caveat);
      if (status.error) {
        var error = document.createElement("p");
        error.className = "live-camera-error";
        error.textContent = status.error;
        card.appendChild(error);
      }

      var actions = document.createElement("div");
      actions.className = "live-camera-actions";
      var control = document.createElement("button");
      control.type = "button";
      control.className = "button " + (connected ? "button-secondary" : "button-primary");
      control.textContent = connected ? "Stop monitoring" : "Start monitoring";
      control.addEventListener("click", function () {
        control.disabled = true;
        window.cameraApi.request(
          "/api/cameras/" + encodeURIComponent(camera.id) + (connected ? "/stop" : "/start"),
          { method: "POST" }
        ).then(refresh).catch(function (error) {
          setFeedback(error.message, true);
        }).finally(function () {
          control.disabled = false;
        });
      });
      var full = document.createElement("button");
      full.type = "button";
      full.className = "button button-secondary";
      full.textContent = "Full screen";
      full.disabled = !connected;
      full.addEventListener("click", function () {
        if (!connected) return;
        document.getElementById("fullscreen-camera-name").textContent = camera.name;
        document.getElementById("fullscreen-feed").src =
          "/api/live/cameras/" + encodeURIComponent(camera.id) + "/stream.mjpg";
        if (fullscreen.showModal) fullscreen.showModal();
      });
      actions.append(control, full);
      card.appendChild(actions);
      grid.appendChild(card);
    });
  }

  function metric(label, value) {
    var item = document.createElement("div");
    item.className = "live-metric";
    var title = document.createElement("small");
    title.textContent = label;
    var content = document.createElement("strong");
    content.textContent = value;
    item.append(title, content);
    return item;
  }

  function renderEvents() {
    var list = document.getElementById("live-recent-events");
    list.textContent = "";
    var enabledByCamera = new Map(cameras.map(function (camera) {
      return [camera.id, camera.alerts_enabled];
    }));
    recentEvents.slice(0, 6).forEach(function (event) {
      var item = document.createElement("article");
      item.className = "live-recent-event";
      var text = document.createElement("div");
      var title = document.createElement("strong");
      title.textContent = event.camera_name + " · " + formatTime(event.detected_at);
      var description = document.createElement("small");
      description.textContent = (event.location || "Location not set") +
        " · " + event.severity.toUpperCase() +
        " · score " + Number(event.maximum_score).toFixed(5);
      text.append(title, description);
      var action = document.createElement("a");
      action.className = "text-link";
      action.href = "/events";
      action.textContent = "Review →";
      item.append(text, action);
      list.appendChild(item);
      if (
        initializedEvents &&
        !knownEventIds.has(event.id) &&
        enabledByCamera.get(event.camera_id) &&
        !muted
      ) {
        playAlertTone();
      }
      knownEventIds.add(event.id);
    });
    while (knownEventIds.size > 100) {
      knownEventIds.delete(knownEventIds.values().next().value);
    }
    if (!recentEvents.length) {
      var empty = document.createElement("p");
      empty.className = "live-empty-note";
      empty.textContent = "No live events have been recorded.";
      list.appendChild(empty);
    }
    initializedEvents = true;
    document.getElementById("latest-live-event").textContent =
      recentEvents.length ? formatTime(recentEvents[0].detected_at) : "—";
  }

  function playAlertTone() {
    try {
      var AudioContext = window.AudioContext || window.webkitAudioContext;
      if (!AudioContext) return;
      var context = new AudioContext();
      var oscillator = context.createOscillator();
      var gain = context.createGain();
      oscillator.type = "sine";
      oscillator.frequency.value = 740;
      gain.gain.setValueAtTime(0.0001, context.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.08, context.currentTime + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, context.currentTime + 0.3);
      oscillator.connect(gain);
      gain.connect(context.destination);
      oscillator.start();
      oscillator.stop(context.currentTime + 0.31);
      oscillator.onended = function () { context.close(); };
    } catch (_error) {
      setFeedback("A new camera event arrived. Browser sound is unavailable.", false);
    }
  }

  async function refresh() {
    if (requestInFlight) return;
    requestInFlight = true;
    try {
      var status = await window.cameraApi.request(page.dataset.statusUrl);
      cameras = status.cameras || [];
      document.getElementById("active-camera-count").textContent = status.active_cameras;
      document.getElementById("anomaly-camera-count").textContent = status.anomaly_cameras;
      document.getElementById("event-today-count").textContent = status.events_today;
      document.getElementById("camera-capacity").textContent =
        "Maximum " + status.max_concurrent_cameras + " · sampled scoring";
      var events = await window.cameraApi.request(page.dataset.eventsUrl + "?limit=20");
      recentEvents = events || [];
      renderCameras();
      renderEvents();
      setFeedback("", false);
    } catch (error) {
      setFeedback(error.message, true);
    } finally {
      requestInFlight = false;
    }
  }

  ["camera-search", "camera-filter", "camera-sort"].forEach(function (id) {
    document.getElementById(id).addEventListener("input", renderCameras);
    document.getElementById(id).addEventListener("change", renderCameras);
  });
  document.getElementById("mute-alerts").addEventListener("click", function (event) {
    muted = !muted;
    event.currentTarget.setAttribute("aria-pressed", String(muted));
    event.currentTarget.textContent = muted ? "🔕 Unmute alerts" : "🔔 Mute alerts";
  });
  document.getElementById("close-fullscreen").addEventListener("click", function () {
    document.getElementById("fullscreen-feed").removeAttribute("src");
    fullscreen.close();
  });
  refresh();
  window.setInterval(refresh, 2000);
});
