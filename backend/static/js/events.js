document.addEventListener("DOMContentLoaded", function () {
  var page = document.getElementById("live-events-page");
  if (!page || !window.cameraApi) return;
  var list = document.getElementById("live-event-list");
  var feedback = document.getElementById("event-feedback");
  var dialog = document.getElementById("event-review-dialog");

  function showMessage(message, isError) {
    feedback.textContent = message || "";
    feedback.classList.toggle("is-error", Boolean(isError));
  }

  function formatTime(value) {
    if (!value) return "In progress";
    var date = new Date(value);
    return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
  }

  function formatDuration(start, end) {
    if (!start || !end) return "In progress";
    var startTime = new Date(start).getTime();
    var endTime = new Date(end).getTime();
    if (!Number.isFinite(startTime) || !Number.isFinite(endTime)) return "Unknown";
    var seconds = Math.max(0, Math.round((endTime - startTime) / 1000));
    return Math.floor(seconds / 60) + "m " + (seconds % 60) + "s";
  }

  function appendText(parent, tag, className, value) {
    var element = document.createElement(tag);
    if (className) element.className = className;
    element.textContent = value;
    parent.appendChild(element);
    return element;
  }

  function populateCameraFilter(cameras) {
    var select = document.getElementById("event-camera-filter");
    var selected = select.value;
    select.textContent = "";
    var all = document.createElement("option");
    all.value = "";
    all.textContent = "All cameras";
    select.appendChild(all);
    cameras.forEach(function (camera) {
      var option = document.createElement("option");
      option.value = camera.id;
      option.textContent = camera.name + (camera.location ? " · " + camera.location : "");
      select.appendChild(option);
    });
    select.value = selected;
  }

  function queryString() {
    var params = new URLSearchParams();
    var camera = document.getElementById("event-camera-filter").value;
    var status = document.getElementById("event-status-filter").value;
    var severity = document.getElementById("event-severity-filter").value;
    var reviewed = document.getElementById("event-reviewed-filter").value;
    var start = document.getElementById("event-start-filter").value;
    var end = document.getElementById("event-end-filter").value;
    if (camera) params.set("camera_id", camera);
    if (status) params.set("status", status);
    if (severity) params.set("severity", severity);
    if (reviewed) params.set("reviewed", reviewed);
    if (start) params.set("start", new Date(start).toISOString());
    if (end) params.set("end", new Date(end).toISOString());
    params.set("limit", "250");
    return params.toString();
  }

  function renderEvents(events) {
    list.textContent = "";
    if (!events.length) {
      var empty = document.createElement("div");
      empty.className = "panel empty-state live-empty";
      appendText(empty, "span", "empty-icon", "✓");
      appendText(empty, "h3", "", "No matching live events");
      appendText(empty, "p", "", "Events appear after camera scores cross their configured threshold and persistence rule.");
      list.appendChild(empty);
      return;
    }
    events.forEach(function (event) {
      var card = document.createElement("article");
      card.className = "panel live-event-card";
      var evidence = document.createElement("div");
      evidence.className = "live-event-evidence";
      if (event.thumbnail_url) {
        var image = document.createElement("img");
        image.src = event.thumbnail_url;
        image.alt = "Evidence frame from " + event.camera_name;
        image.loading = "lazy";
        evidence.appendChild(image);
      } else {
        appendText(evidence, "div", "live-preview-unavailable", "Evidence frame unavailable");
      }

      var details = document.createElement("div");
      details.className = "live-event-details";
      var heading = document.createElement("div");
      heading.className = "live-event-heading";
      appendText(heading, "h2", "", event.camera_name);
      appendText(
        heading,
        "span",
        "severity-badge severity-" + event.severity,
        event.severity.toUpperCase()
      );
      details.appendChild(heading);
      appendText(details, "p", "live-event-location", event.location || "Location not set");
      appendText(details, "p", "live-event-time",
        "Detected " + formatTime(event.detected_at) +
        " · start " + formatTime(event.start_at) +
        " · end " + formatTime(event.end_at) +
        " · duration " + formatDuration(event.start_at, event.end_at));
      var scoreLine = appendText(
        details,
        "p",
        "live-event-score",
        "Maximum " + Number(event.maximum_score).toFixed(5) +
        " · average " + Number(event.average_score).toFixed(5) +
        " · threshold " + Number(event.threshold).toFixed(5)
      );
      scoreLine.title = "Raw sigmoid outputs are not calibrated probabilities.";
      appendText(details, "small", "live-score-caveat",
        "Model score is uncalibrated; event boundaries follow the configured scoring cadence.");
      appendText(details, "p", "live-event-location",
        "Evidence: the smoothed detector score met the configured threshold and persistence rule; this does not identify a specific action or object.");
      var actions = document.createElement("div");
      actions.className = "live-event-actions";
      var open = document.createElement("button");
      open.type = "button";
      open.className = "button button-secondary";
      open.textContent = "Open event";
      open.addEventListener("click", function () { openEvent(event); });
      actions.appendChild(open);
      if (event.clip_url) {
        var download = document.createElement("a");
        download.className = "button button-secondary";
        download.href = event.download_url;
        download.textContent = "↓ Download clip";
        actions.appendChild(download);
      }
      var review = document.createElement("button");
      review.type = "button";
      review.className = "button button-secondary";
      review.textContent = event.reviewed ? "Mark unreviewed" : "Mark reviewed";
      review.addEventListener("click", function () {
        review.disabled = true;
        window.cameraApi.request(
          "/api/live/events/" + encodeURIComponent(event.id) + "/review",
          {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ reviewed: !event.reviewed })
          }
        ).then(loadEvents).catch(function (error) {
          showMessage(error.message, true);
        }).finally(function () { review.disabled = false; });
      });
      actions.appendChild(review);
      details.appendChild(actions);
      var badges = document.createElement("div");
      badges.className = "live-event-badges";
      appendText(badges, "span", "badge " + (event.reviewed ? "badge-green" : "badge-muted"),
        event.reviewed ? "Reviewed" : "Unreviewed");
      appendText(badges, "span", "badge badge-muted",
        event.has_clip ? "Clip saved" : "No clip recording");
      if (event.has_xai) appendText(badges, "span", "badge badge-blue", "Grad-CAM available");
      details.appendChild(badges);
      card.append(evidence, details);
      list.appendChild(card);
    });
  }

  function openEvent(event) {
    window.cameraApi.request("/api/live/events/" + encodeURIComponent(event.id))
      .then(function (detail) {
        document.getElementById("event-dialog-title").textContent =
          detail.camera_name + " · " + formatTime(detail.detected_at);
        document.getElementById("event-dialog-details").textContent =
          "Location: " + (detail.location || "Not set") +
          " · Severity: " + detail.severity.toUpperCase() +
          " · Max raw score: " + Number(detail.maximum_score).toFixed(5) +
          " · Threshold: " + Number(detail.threshold).toFixed(5);
        var video = document.getElementById("event-dialog-video");
        if (detail.clip_url) {
          video.src = detail.clip_url;
          video.hidden = false;
          video.load();
        } else {
          video.removeAttribute("src");
          video.hidden = true;
        }
        var image = document.getElementById("event-dialog-image");
        if (detail.thumbnail_url) {
          image.src = detail.thumbnail_url;
          image.hidden = false;
        } else {
          image.removeAttribute("src");
          image.hidden = true;
        }
        var xai = document.getElementById("event-dialog-xai");
        if (detail.xai_url) {
          xai.src = detail.xai_url;
          xai.hidden = false;
        } else {
          xai.removeAttribute("src");
          xai.hidden = true;
        }
        if (dialog.showModal) dialog.showModal();
      })
      .catch(function (error) { showMessage(error.message, true); });
  }

  async function loadEvents() {
    try {
      var query = queryString();
      var events = await window.cameraApi.request(
        page.dataset.eventsUrl + (query ? "?" + query : "")
      );
      renderEvents(events || []);
      showMessage("", false);
    } catch (error) {
      showMessage(error.message, true);
    }
  }

  async function loadCameras() {
    try {
      var result = await window.cameraApi.request(page.dataset.camerasUrl);
      populateCameraFilter(result.cameras || []);
    } catch (error) {
      showMessage(error.message, true);
    }
  }

  document.getElementById("apply-event-filters").addEventListener("click", loadEvents);
  ["event-camera-filter", "event-status-filter", "event-severity-filter", "event-reviewed-filter"].forEach(function (id) {
    document.getElementById(id).addEventListener("change", loadEvents);
  });
  document.getElementById("close-event-dialog").addEventListener("click", function () {
    var video = document.getElementById("event-dialog-video");
    video.pause();
    video.removeAttribute("src");
    dialog.close();
  });
  loadCameras().then(loadEvents);
});
