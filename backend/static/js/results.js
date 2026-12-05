document.addEventListener("DOMContentLoaded", function () {
  var view = document.getElementById("results-view");
  if (!view) return;
  var jobId = view.dataset.jobId;
  var chart = null;
  var frameChart = null;
  var clipEvents = [];
  var clipPlaybackIndex = 0;

  function setText(id, value) {
    var element = document.getElementById(id);
    if (element) element.textContent = value;
  }

  function formatDuration(seconds) {
    var whole = Math.max(0, Math.floor(seconds));
    return Math.floor(whole / 60) + ":" + String(whole % 60).padStart(2, "0");
  }

  function setFailure(message) {
    setText("result-status", "Analysis unavailable");
    setText("result-summary", message);
    var banner = document.getElementById("result-banner");
    if (banner) banner.classList.add("is-abnormal");
    var chartMessage = document.getElementById("chart-message");
    if (chartMessage) chartMessage.textContent = message;
    document.getElementById("interval-list").innerHTML = "";
  }

  function renderIntervals(intervals) {
    var list = document.getElementById("interval-list");
    list.textContent = "";
    setText("interval-count", intervals.length + (intervals.length === 1 ? " event" : " events"));
    if (!intervals.length) {
      var empty = document.createElement("div");
      empty.className = "empty-state compact";
      var icon = document.createElement("span");
      icon.className = "empty-icon";
      icon.textContent = "✓";
      var text = document.createElement("p");
      text.textContent = "No suspicious intervals above the model threshold.";
      empty.append(icon, text);
      list.appendChild(empty);
      return;
    }
    intervals.forEach(function (interval) {
      var row = document.createElement("div");
      row.className = "interval-item";
      var label = document.createElement("span");
      var marker = document.createElement("i");
      marker.className = "interval-marker";
      var details = document.createElement("span");
      var time = document.createElement("strong");
      time.textContent = interval.start_label + " – " + interval.end_label;
      var range = document.createElement("small");
      range.textContent = interval.start_seconds.toFixed(2) + "s – " + interval.end_seconds.toFixed(2) + "s";
      details.append(time, range);
      label.append(marker, details);
      var score = document.createElement("b");
      score.className = "interval-score";
      score.textContent = interval.maximum_score.toFixed(4);
      row.append(label, score);
      list.appendChild(row);
    });
  }

  function renderAnomalyClips(clipData) {
    var panel = document.getElementById("detected-anomalies");
    var list = document.getElementById("anomaly-clip-list");
    var message = document.getElementById("clip-message");
    var playAll = document.getElementById("play-all-clips");
    var downloadAll = document.getElementById("download-all-clips");
    panel.hidden = false;
    list.textContent = "";
    clipEvents = clipData && Array.isArray(clipData.events) ? clipData.events : [];
    message.textContent = clipData && clipData.message
      ? clipData.message
      : "Clip extraction information is unavailable.";
    playAll.disabled = !clipEvents.length;
    if (clipData && clipData.archive_url && clipEvents.length) {
      downloadAll.href = clipData.archive_url;
      downloadAll.classList.remove("disabled-link");
      downloadAll.removeAttribute("aria-disabled");
    } else {
      downloadAll.href = "#";
      downloadAll.classList.add("disabled-link");
      downloadAll.setAttribute("aria-disabled", "true");
    }

    if (!clipData || !clipData.available || !clipEvents.length) {
      var empty = document.createElement("p");
      empty.className = "clip-empty";
      empty.textContent = clipData && clipData.available
        ? "No anomaly clips were generated for this video."
        : "Anomaly clip files are unavailable for this analysis.";
      list.appendChild(empty);
      return;
    }

    clipEvents.forEach(function (event, eventIndex) {
      var card = document.createElement("article");
      card.className = "anomaly-clip-card";
      var thumbnail = document.createElement("img");
      thumbnail.className = "anomaly-clip-thumbnail";
      thumbnail.src = event.thumbnail_url;
      thumbnail.alt = "Thumbnail for anomaly " + (eventIndex + 1);
      thumbnail.loading = "lazy";

      var details = document.createElement("div");
      details.className = "anomaly-clip-details";
      var heading = document.createElement("div");
      heading.className = "anomaly-clip-heading";
      var title = document.createElement("h3");
      title.textContent = "Anomaly " + String(eventIndex + 1).padStart(3, "0");
      var score = document.createElement("b");
      score.className = "clip-score";
      score.textContent = Number(event.maximum_score).toFixed(5);
      heading.append(title, score);

      var timing = document.createElement("p");
      timing.className = "clip-timing";
      timing.textContent = event.start_timestamp + " (" +
        Number(event.start_seconds).toFixed(2) + "s) – " +
        event.end_timestamp + " (" + Number(event.end_seconds).toFixed(2) + "s)" +
        " · event " + formatDuration(event.duration_seconds) +
        " · clip " + formatDuration(event.clip_duration_seconds) +
        " · " + event.contributing_segments + " model segments";
      var scoreDetails = document.createElement("small");
      scoreDetails.className = "clip-score-details";
      scoreDetails.textContent = "Average " +
        Number(event.average_score).toFixed(5) + " · threshold " +
        Number(event.threshold).toFixed(5);
      var explanation = document.createElement("p");
      explanation.className = "clip-explanation";
      explanation.textContent = event.explanation;

      var actions = document.createElement("div");
      actions.className = "clip-card-actions";
      var play = document.createElement("button");
      play.type = "button";
      play.className = "button button-secondary";
      play.textContent = "▶ Play clip";
      play.addEventListener("click", function () {
        playClipAt(eventIndex);
      });
      var download = document.createElement("a");
      download.className = "text-link";
      download.href = event.download_url;
      download.textContent = "↓ Download";
      var original = document.createElement("button");
      original.type = "button";
      original.className = "text-link clip-original-link";
      original.textContent = "↗ View original timestamp";
      original.addEventListener("click", function () {
        seekOriginalVideo(event.start_seconds);
      });
      actions.append(play, download, original);
      details.append(heading, timing, scoreDetails, explanation, actions);
      card.append(thumbnail, details);

      (event.heatmaps || []).forEach(function (heatmap) {
        var evidence = document.createElement("button");
        evidence.type = "button";
        evidence.className = "clip-heatmap";
        evidence.addEventListener("click", function () {
          seekOriginalVideo(heatmap.timestamp_seconds);
        });
        var image = document.createElement("img");
        image.src = heatmap.url;
        image.alt = "Grad-CAM evidence for model segment " +
          (Number(heatmap.segment_index) + 1);
        image.loading = "lazy";
        var label = document.createElement("small");
        label.textContent = "Grad-CAM · " + heatmap.timestamp_label;
        evidence.append(image, label);
        card.appendChild(evidence);
      });
      list.appendChild(card);
    });
  }

  function playClipAt(index) {
    if (!clipEvents.length || index < 0 || index >= clipEvents.length) return;
    clipPlaybackIndex = index;
    var player = document.getElementById("clip-playback");
    player.hidden = false;
    player.onended = function () {
      if (clipPlaybackIndex + 1 < clipEvents.length) {
        playClipAt(clipPlaybackIndex + 1);
      }
    };
    player.src = clipEvents[index].url;
    player.load();
    player.play().catch(function (error) {
      setText(
        "clip-message",
        "The clip is ready in the player below. Use its controls if automatic playback is blocked."
      );
      if (window.console && window.console.debug) {
        window.console.debug("Automatic clip playback was blocked", error);
      }
    });
  }

  function seekOriginalVideo(seconds) {
    var video = document.getElementById("original-video");
    if (video && Number.isFinite(Number(seconds))) {
      var target = Math.max(0, Number(seconds));
      if (video.readyState === 0) {
        video.addEventListener("loadedmetadata", function () {
          video.currentTime = target;
        }, { once: true });
      } else {
        video.currentTime = target;
      }
    }
  }

  function renderExplainability(explanation) {
    if (!explanation) return;
    var panel = document.getElementById("explainability-panel");
    panel.hidden = false;
    setText("xai-message", explanation.message || "Explainability was requested.");
    if (!explanation.available) {
      setText("xai-caveat", explanation.message || "Explainability output is unavailable.");
      return;
    }
    setText("xai-method", explanation.method);
    setText("xai-caveat",
      explanation.score_resolution + " " +
      (explanation.confidence && explanation.confidence.message || "")
    );

    var segments = (explanation.segments || []).slice().sort(function (left, right) {
      return right.score - left.score;
    }).slice(0, 8);
    var segmentList = document.getElementById("xai-segment-list");
    segmentList.textContent = "";
    if (!segments.length) {
      var empty = document.createElement("p");
      empty.className = "xai-empty";
      empty.textContent = "No model segments were returned for explanation.";
      segmentList.appendChild(empty);
    } else {
      segments.forEach(function (segment) {
        var row = document.createElement("button");
        row.type = "button";
        row.className = "xai-segment" +
          (segment.classified_suspicious ? " is-suspicious" : "");
        row.addEventListener("click", function () {
          seekOriginalVideo(segment.start_seconds);
        });
        var time = document.createElement("time");
        time.textContent = segment.start_label;
        var description = document.createElement("p");
        description.textContent = segment.explanation;
        var score = document.createElement("b");
        score.textContent = Number(segment.score).toFixed(5);
        row.append(time, description, score);
        segmentList.appendChild(row);
      });
    }

    var gallery = document.getElementById("xai-gallery");
    gallery.textContent = "";
    var heatmapSegments = (explanation.segments || []).filter(function (segment) {
      return segment.heatmap && segment.heatmap.url;
    });
    if (!heatmapSegments.length) {
      var noHeatmaps = document.createElement("p");
      noHeatmaps.className = "xai-empty";
      noHeatmaps.textContent = "No Grad-CAM regions were produced for the selected video segments.";
      gallery.appendChild(noHeatmaps);
    } else {
      heatmapSegments.forEach(function (segment) {
        var heatmap = segment.heatmap;
        var button = document.createElement("button");
        button.type = "button";
        button.className = "xai-card";
        button.addEventListener("click", function () {
          seekOriginalVideo(heatmap.timestamp_seconds);
        });
        var image = document.createElement("img");
        image.src = heatmap.url;
        image.alt = "Grad-CAM overlay for segment " + (segment.segment_index + 1);
        image.loading = "lazy";
        var title = document.createElement("strong");
        title.textContent = "Segment " + (segment.segment_index + 1) +
          " · " + heatmap.timestamp_label;
        var details = document.createElement("small");
        details.textContent = "Score " + Number(heatmap.segment_score).toFixed(5) +
          " · threshold " + Number(heatmap.threshold).toFixed(5);
        button.append(image, title, details);
        gallery.appendChild(button);
      });
    }

    if (!explanation.timeline_url || !window.renderFrameTimeline) return;
    fetch(explanation.timeline_url, { headers: { "Accept": "application/json" } })
      .then(function (response) {
        return response.json().then(function (payload) {
          if (!response.ok || !payload.success) {
            throw new Error(payload.error && payload.error.message || "Timeline unavailable.");
          }
          return payload.data;
        });
      })
      .then(function (timeline) {
        var canvas = document.getElementById("frame-timeline-chart");
        var message = document.getElementById("xai-timeline-message");
        if (message) message.remove();
        frameChart = window.renderFrameTimeline(
          canvas,
          timeline,
          timeline.threshold,
          function (_frameIndex, seconds) { seekOriginalVideo(seconds); }
        );
        if (!frameChart) {
          var unavailable = document.createElement("p");
          unavailable.className = "xai-empty";
          unavailable.textContent = "Chart library unavailable; the frame timeline API remains available.";
          canvas.parentNode.appendChild(unavailable);
        }
      })
      .catch(function (error) {
        var canvas = document.getElementById("frame-timeline-chart");
        var unavailable = document.createElement("p");
        unavailable.className = "xai-empty";
        unavailable.textContent = error.message;
        canvas.parentNode.appendChild(unavailable);
      });
  }

  function renderResult(data) {
    var result = data.result;
    setText("result-filename", data.filename);
    setText("result-status", result.is_anomaly ? "Abnormal activity detected" : "No abnormal activity detected");
    setText("result-summary", result.is_anomaly
      ? "The model classified this video as abnormal. Review the highlighted output and suspicious intervals."
      : "The model classified this video as normal based on its learned threshold.");
    setText("anomaly-score", Number(result.anomaly_score).toFixed(5));
    setText("threshold-value", Number(result.threshold).toFixed(5));
    setText("video-duration-label", "Duration " + formatDuration(data.video.duration));
    setText("alarm-status", result.alarm_triggered ? "TRIGGERED" : "NOT TRIGGERED");
    var banner = document.getElementById("result-banner");
    banner.classList.add(result.is_anomaly ? "is-abnormal" : "is-normal");
    var alarm = document.getElementById("alarm-status");
    alarm.classList.toggle("alarm-on", result.alarm_triggered);
    renderIntervals(result.suspicious_intervals);
    renderAnomalyClips(result.anomaly_clips);

    var original = document.getElementById("original-video");
    var processed = document.getElementById("processed-video");
    original.src = data.media.original;
    processed.src = data.media.processed;
    original.load();
    processed.load();
    var download = document.getElementById("download-video");
    download.href = data.media.download;
    download.classList.remove("disabled-link");
    download.removeAttribute("aria-disabled");
    setText("original-meta", data.video.width + "×" + data.video.height + " · " + Number(data.video.fps).toFixed(2) + " FPS · " + formatDuration(data.video.duration));
    setText("processed-meta", "Annotated MP4 · " + Number(result.processing_seconds).toFixed(2) + " sec processing time");
    var summary = document.getElementById("processing-summary");
    summary.textContent = "Processing summary · " + Number(result.processing_seconds).toFixed(2) +
      " seconds · " + result.scores.length + " model score samples · " + data.video.width + "×" + data.video.height;
    summary.hidden = false;

    var message = document.getElementById("chart-message");
    message.hidden = true;
    if (window.renderAnomalyChart) {
      chart = window.renderAnomalyChart(
        document.getElementById("anomaly-chart"),
        result.scores,
        result.threshold,
        data.video.duration,
        result.is_anomaly,
        function (seconds) { seekOriginalVideo(seconds); }
      );
    }
    if (!chart) message.textContent = "Chart library unavailable; analysis data is still available in the event list.";
    renderExplainability(result.explainability);
  }

  document.getElementById("play-all-clips").addEventListener("click", function () {
    playClipAt(0);
  });

  async function poll() {
    try {
      var statusResponse = await fetch("/api/videos/status/" + encodeURIComponent(jobId), { headers: { "Accept": "application/json" } });
      var statusPayload = await statusResponse.json();
      if (!statusResponse.ok || !statusPayload.success) {
        throw new Error(statusPayload.error && statusPayload.error.message || "Unable to retrieve analysis status.");
      }
      var status = statusPayload.data.status;
      if (status === "failed") {
        setFailure(statusPayload.data.error || "The inference job failed.");
        return;
      }
      if (status !== "completed") {
        var stage = statusPayload.data.progress_stage;
        setText("result-status", status === "queued" ? "Analysis queued" : status === "processing" ? "Analysis in progress" : "Waiting to start");
        setText("result-summary", stage || "The server will display the result when real model inference has finished.");
        window.setTimeout(poll, 1600);
        return;
      }
      var resultResponse = await fetch("/api/videos/result/" + encodeURIComponent(jobId), { headers: { "Accept": "application/json" } });
      var resultPayload = await resultResponse.json();
      if (!resultResponse.ok || !resultPayload.success) {
        throw new Error(resultPayload.error && resultPayload.error.message || "Unable to retrieve the analysis result.");
      }
      renderResult(resultPayload.data);
    } catch (error) {
      setFailure(error.message);
    }
  }

  poll();
});
