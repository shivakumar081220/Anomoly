document.addEventListener("DOMContentLoaded", function () {
  var view = document.getElementById("results-view");
  if (!view) return;
  var jobId = view.dataset.jobId;
  var chart = null;
  var frameChart = null;
  var clipEvents = [];
  var clipPlaybackIndex = 0;
  var renderedIntervals = [];
  var evidenceCards = [];

  function setText(id, value) {
    var element = document.getElementById(id);
    if (element) element.textContent = value;
  }

  function formatDuration(seconds) {
    var whole = Math.max(0, Math.floor(seconds));
    return Math.floor(whole / 60) + ":" + String(whole % 60).padStart(2, "0");
  }

  function formatIntervalLabel(interval, key) {
    var label = interval[key + "_label"];
    return typeof label === "string" && label
      ? label
      : interval[key + "_seconds"].toFixed(2) + "s";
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
    var normalized = window.AnomolyResultHelpers.filterIntervals(intervals);
    renderedIntervals = normalized.intervals;
    setText("interval-count", renderedIntervals.length + (renderedIntervals.length === 1 ? " event" : " events"));
    if (!renderedIntervals.length) {
      var empty = document.createElement("div");
      empty.className = "empty-state compact";
      var icon = document.createElement("span");
      icon.className = "empty-icon";
      icon.textContent = normalized.invalidCount ? "!" : "✓";
      var text = document.createElement("p");
      text.textContent = normalized.invalidCount
        ? "Suspicious interval timestamps are malformed and cannot be displayed."
        : "No suspicious intervals above the model threshold.";
      empty.append(icon, text);
      list.appendChild(empty);
      return;
    }
    if (normalized.invalidCount) {
      var warning = document.createElement("p");
      warning.className = "evidence-empty";
      warning.textContent =
        "Some suspicious intervals had invalid timestamps and were omitted.";
      list.appendChild(warning);
    }
    renderedIntervals.forEach(function (interval, index) {
      var row = document.createElement("button");
      row.type = "button";
      row.className = "interval-item";
      row.dataset.intervalIndex = String(index);
      row.addEventListener("click", function () {
        highlightInterval(index);
        seekOriginalVideo(interval.start_seconds);
      });
      var label = document.createElement("span");
      var marker = document.createElement("i");
      marker.className = "interval-marker";
      var details = document.createElement("span");
      var time = document.createElement("strong");
      time.textContent = formatIntervalLabel(interval, "start") + " – " +
        formatIntervalLabel(interval, "end");
      var range = document.createElement("small");
      range.textContent = interval.start_seconds.toFixed(2) + "s – " + interval.end_seconds.toFixed(2) + "s";
      details.append(time, range);
      label.append(marker, details);
      var score = document.createElement("b");
      score.className = "interval-score";
      score.textContent = typeof interval.maximum_score === "number" &&
        Number.isFinite(interval.maximum_score)
        ? interval.maximum_score.toFixed(4)
        : "Score unavailable";
      row.append(label, score);
      list.appendChild(row);
    });
  }

  function setSelectedEvidenceCard(selectedCard) {
    evidenceCards.forEach(function (item) {
      item.card.classList.toggle("is-selected", item.card === selectedCard);
    });
  }

  function highlightInterval(index, syncEvidence) {
    var list = document.getElementById("interval-list");
    if (list) {
      list.querySelectorAll(".interval-item").forEach(function (row) {
        row.classList.toggle(
          "is-selected",
          Number(row.dataset.intervalIndex) === index
        );
      });
    }
    if (syncEvidence === false) return;
    var interval = renderedIntervals[index];
    var selectedEvidence = interval
      ? evidenceCards.find(function (item) {
        return interval.event_id &&
          item.eventIds.indexOf(interval.event_id) !== -1;
      })
      : null;
    setSelectedEvidenceCard(selectedEvidence ? selectedEvidence.card : null);
  }

  function selectIntervalAt(seconds) {
    var index = renderedIntervals.findIndex(function (interval) {
      return Number.isFinite(Number(interval.start_seconds)) &&
        Number.isFinite(Number(interval.end_seconds)) &&
        seconds >= Number(interval.start_seconds) &&
        seconds <= Number(interval.end_seconds);
    });
    highlightInterval(index);
  }

  function renderIncidentEvidence(result) {
    var panel = document.getElementById("incident-evidence-panel");
    var temporal = result.temporal_localization;
    var evidence = result.evidence;
    var explanations = Array.isArray(result.incident_explanations)
      ? result.incident_explanations
      : [];
    var report = result.incident_report || {};
    evidenceCards = [];
    if (!temporal && !evidence && !report.available) return;
    panel.hidden = false;

    var reportLink = document.getElementById("incident-report-download");
    if (report.available && report.download_url) {
      reportLink.href = report.download_url;
      reportLink.classList.remove("disabled-link");
      reportLink.removeAttribute("aria-disabled");
    }

    if (temporal && temporal.available) {
      setText(
        "evidence-caveat",
        "Intervals use " + temporal.segment_count +
          " smoothed detector segments at approximately " +
          Number(temporal.timestamp_resolution_seconds).toFixed(3) +
          " seconds per segment. Frame samples are supporting context, not independent frame predictions or proof of cause."
      );
    } else {
      setText(
        "evidence-caveat",
        temporal && temporal.message
          ? temporal.message
          : "Temporal localization is unavailable; original anomaly scores remain unchanged."
      );
    }

    var incidentList = document.getElementById("incident-explanation-list");
    incidentList.textContent = "";
    if (!explanations.length) {
      var empty = document.createElement("p");
      empty.className = "evidence-empty";
      empty.textContent = "No suspicious intervals were localized for this analysis.";
      incidentList.appendChild(empty);
    } else {
      explanations.forEach(function (incident) {
        var details = document.createElement("details");
        details.className = "incident-explanation";
        var summary = document.createElement("summary");
        summary.textContent = incident.event_id + " · " +
          Number(incident.start_seconds).toFixed(2) + "s–" +
          Number(incident.end_seconds).toFixed(2) + "s · peak " +
          Number(incident.maximum_score).toFixed(5);
        details.appendChild(summary);

        var explanation = document.createElement("p");
        explanation.textContent = incident.explanation;
        details.appendChild(explanation);

        var classification = incident.event_classification || {};
        var classificationText = classification.status === "classified"
          ? (classification.event_category || "Unknown / Unclassified").replace("::", " / ")
          : "Unknown / Unclassified";
        if (classification.confidence != null &&
            Number.isFinite(Number(classification.confidence))) {
          classificationText += " · confidence " +
            Number(classification.confidence).toFixed(4) + " (uncalibrated)";
        }
        var classificationLine = document.createElement("small");
        classificationLine.textContent = "Event classification: " + classificationText;
        details.appendChild(classificationLine);

        var evidenceCount = Array.isArray(incident.evidence_frames)
          ? incident.evidence_frames.length
          : 0;
        var evidenceLine = document.createElement("small");
        evidenceLine.textContent = evidenceCount
          ? evidenceCount + " representative evidence frame" +
            (evidenceCount === 1 ? "" : "s") + " available."
          : "No representative frame was saved for this interval.";
        details.appendChild(evidenceLine);
        incidentList.appendChild(details);
      });
    }

    var gallery = document.getElementById("incident-evidence-gallery");
    gallery.textContent = "";
    var frames = evidence && Array.isArray(evidence.frames) ? evidence.frames : [];
    if (!frames.length) {
      var noFrames = document.createElement("p");
      noFrames.className = "evidence-empty";
      noFrames.textContent = evidence && evidence.message
        ? evidence.message
        : "No evidence frames are available.";
      gallery.appendChild(noFrames);
      return;
    }
    frames.forEach(function (frame) {
      var card = document.createElement("button");
      card.type = "button";
      card.className = "evidence-frame-card";
      card.addEventListener("click", function () {
        var eventIds = Array.isArray(frame.event_ids) ? frame.event_ids : [];
        var intervalIndex = renderedIntervals.findIndex(function (interval) {
          return interval.event_id && eventIds.indexOf(interval.event_id) !== -1;
        });
        highlightInterval(intervalIndex, false);
        setSelectedEvidenceCard(card);
        seekOriginalVideo(frame.timestamp_seconds);
      });
      var image = document.createElement("img");
      image.alt = "Representative source frame at " +
        Number(frame.timestamp_seconds).toFixed(3) + " seconds";
      image.loading = "lazy";
      var imageStatus = document.createElement("small");
      imageStatus.className = "evidence-image-status";
      imageStatus.setAttribute("aria-live", "polite");
      imageStatus.textContent = "Loading frame…";
      image.addEventListener("load", function () {
        imageStatus.textContent = "Frame image loaded.";
        imageStatus.classList.remove("is-error");
      });
      image.addEventListener("error", function () {
        image.hidden = true;
        imageStatus.textContent = "Frame image is unavailable.";
        imageStatus.classList.add("is-error");
        card.classList.add("is-unavailable");
      });
      var timestamp = document.createElement("strong");
      timestamp.textContent = frame.timestamp_label + " (" +
        Number(frame.timestamp_seconds).toFixed(3) + "s) · score " +
        Number(frame.segment_score).toFixed(5);
      var segment = document.createElement("small");
      segment.textContent = "Segment " + (Number(frame.segment_index) + 1) +
        " · " + (Array.isArray(frame.event_ids)
          ? frame.event_ids.join(", ")
          : "incident evidence");
      var associatedInterval = renderedIntervals.find(function (interval) {
        return interval.event_id &&
          Array.isArray(frame.event_ids) &&
          frame.event_ids.indexOf(interval.event_id) !== -1;
      });
      var intervalTiming = document.createElement("small");
      intervalTiming.textContent = associatedInterval
        ? "Interval " + formatIntervalLabel(associatedInterval, "start") +
          " – " + formatIntervalLabel(associatedInterval, "end")
        : "Associated interval timing unavailable.";
      var selectionNote = document.createElement("small");
      selectionNote.className = "evidence-selection-note";
      selectionNote.textContent =
        "Sampled near the center of this scored segment; higher-scoring segments are prioritized. Supporting context only.";
      card.append(image, imageStatus, timestamp, intervalTiming, segment, selectionNote);
      gallery.appendChild(card);
      evidenceCards.push({
        card: card,
        eventIds: Array.isArray(frame.event_ids) ? frame.event_ids : []
      });
      image.src = frame.url;
    });
  }

  function renderAnalysisSummary(result, intervals) {
    var panel = document.getElementById("analysis-summary-panel");
    panel.hidden = false;
    setText(
      "analysis-detection-summary",
      result.is_anomaly
        ? "The anomaly detector classified this video as abnormal using its existing threshold."
        : "The anomaly detector classified this video as normal using its existing threshold."
    );

    var peakScore = result.anomaly_score;
    setText(
      "analysis-peak-score",
      typeof peakScore === "number" && Number.isFinite(peakScore)
        ? peakScore.toFixed(5)
        : "Unavailable"
    );
    var scores = Array.isArray(result.scores)
      ? result.scores.filter(function (score) {
        return typeof score === "number" && Number.isFinite(score);
      })
      : [];
    var averageScore = scores.length
      ? scores.reduce(function (total, score) { return total + score; }, 0) / scores.length
      : null;
    setText(
      "analysis-mean-score",
      averageScore === null ? "Unavailable" : averageScore.toFixed(5)
    );
    var localizationAvailable = result.temporal_localization &&
      result.temporal_localization.available;
    setText(
      "analysis-interval-count",
      localizationAvailable || Array.isArray(result.suspicious_intervals)
        ? String(intervals.length)
        : "Unavailable"
    );
    var evidenceFrames = result.evidence && Array.isArray(result.evidence.frames)
      ? result.evidence.frames.length
      : null;
    setText(
      "analysis-evidence-count",
      evidenceFrames === null ? "Unavailable" : String(evidenceFrames)
    );

    var classification = result.event_classification || {};
    var eventCategory = classification.status === "classified" &&
      typeof classification.event_category === "string" &&
      classification.event_category
      ? classification.event_category.replace("::", " / ")
      : "Unavailable";
    setText("analysis-event-category", eventCategory);
    setText(
      "analysis-limitations",
      "Scores are model outputs, not probabilities. Intervals are approximate at the 32-segment temporal resolution. Event categories are separate optional model predictions, and representative frames do not establish cause or responsibility."
    );
  }

  function renderActivityClassification(classification, isAnomaly) {
    var label = document.getElementById("activity-label");
    var score = document.getElementById("activity-score");
    var reason = document.getElementById("activity-reason");
    if (!classification) {
      label.textContent = isAnomaly ? "Unclassified anomaly" : "No anomaly activity to classify";
      score.textContent = "No activity score available.";
      reason.textContent = "This analysis predates optional activity classification.";
      return;
    }
    if (classification.status === "classified" && classification.activity) {
      label.textContent = classification.activity;
      score.textContent = "Model score " +
        Number(classification.confidence).toFixed(4) +
        (classification.confidence_is_calibrated === false ? " · uncalibrated" : "");
      reason.textContent = (classification.model || "Optional activity model") +
        (Number.isFinite(Number(classification.timestamp))
          ? " · selected segment at " + Number(classification.timestamp).toFixed(2) + "s"
          : "");
      return;
    }
    label.textContent = isAnomaly ? "Unclassified anomaly" : "No anomaly activity to classify";
    score.textContent = "No sufficiently reliable activity classification.";
    reason.textContent = classification.reason || "No activity label was returned.";
  }

  function renderEventClassification(classification, isAnomaly) {
    var label = document.getElementById("event-classification-label");
    var score = document.getElementById("event-classification-score");
    var model = document.getElementById("event-classification-model");
    var reason = document.getElementById("event-classification-reason");
    if (!classification) {
      label.textContent = isAnomaly ? "Unknown / Unclassified" : "No anomaly event to classify";
      score.textContent = "No event confidence available.";
      model.textContent = "No event-classifier version is available.";
      reason.textContent = "This analysis predates optional event classification.";
      return;
    }

    if (classification.status === "classified" && classification.event_category) {
      label.textContent = classification.event_category.replace("::", " / ");
    } else {
      label.textContent = isAnomaly ? "Unknown / Unclassified" : "No anomaly event to classify";
    }
    var confidence = classification.confidence;
    score.textContent = confidence !== null && Number.isFinite(Number(confidence))
      ? "Classification confidence " + Number(confidence).toFixed(4) +
        (classification.confidence_is_calibrated === false ? " · uncalibrated" : "")
      : "No event confidence available.";

    var versions = classification.dataset_versions || {};
    var datasetVersionText = Object.keys(versions).sort().map(function (datasetId) {
      return datasetId + " v" + versions[datasetId];
    }).join(", ");
    model.textContent = [
      classification.model_version || "Event classifier unavailable",
      datasetVersionText
    ].filter(Boolean).join(" · ");
    var reasonText = classification.reason ||
      "Predicted from the highest-scoring suspicious interval; this is separate from the anomaly score.";
    if (Number.isFinite(Number(classification.timestamp))) {
      reasonText += " · selected interval starts at " +
        Number(classification.timestamp).toFixed(2) + "s";
    }
    reason.textContent = reasonText;
  }

  function renderObjectDetections(objectDetection) {
    var message = document.getElementById("object-detection-message");
    var list = document.getElementById("object-detection-list");
    list.textContent = "";
    if (!objectDetection) {
      message.textContent = "Object detection was not run for this analysis.";
      return;
    }
    message.textContent = objectDetection.message ||
      (objectDetection.status === "completed"
        ? objectDetection.frames_processed + " sampled frames processed."
        : "Object detection was not run for this analysis.");
    if (objectDetection.status !== "completed") return;

    var frames = Array.isArray(objectDetection.detections) ? objectDetection.detections : [];
    var objectCount = frames.reduce(function (total, frame) {
      return total + (Array.isArray(frame.objects) ? frame.objects.length : 0);
    }, 0);
    if (!objectCount) {
      var empty = document.createElement("p");
      empty.className = "object-empty";
      empty.textContent = "No supported objects were detected in the processed frames.";
      list.appendChild(empty);
      return;
    }

    frames.forEach(function (frame) {
      (Array.isArray(frame.objects) ? frame.objects : []).forEach(function (object) {
        var row = document.createElement("article");
        row.className = "object-detection-row";
        var timestamp = document.createElement("button");
        timestamp.type = "button";
        timestamp.className = "object-timestamp";
        timestamp.textContent = Number(frame.timestamp).toFixed(2) + "s";
        timestamp.addEventListener("click", function () {
          seekOriginalVideo(frame.timestamp);
        });
        var details = document.createElement("div");
        details.className = "object-detection-details";
        var title = document.createElement("strong");
        title.textContent = object.class_name || "Unknown COCO object";
        var confidence = document.createElement("small");
        confidence.textContent = "Detector score " + Number(object.confidence).toFixed(3);
        var bbox = object.bbox || {};
        var coordinates = document.createElement("small");
        coordinates.textContent = "Box (original pixels): " +
          [bbox.x1, bbox.y1, bbox.x2, bbox.y2].map(function (value) {
            return Number(value).toFixed(0);
          }).join(", ");
        var association = document.createElement("small");
        association.textContent = frame.anomaly_associated
          ? "Frame overlaps a suspicious model segment"
          : "Full-video sample outside a suspicious segment";
        details.append(title, confidence, coordinates, association);
        row.append(timestamp, details);
        list.appendChild(row);
      });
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

  function isValidFrameTimeline(timeline) {
    if (!timeline ||
        !Array.isArray(timeline.frame_indices) ||
        !Array.isArray(timeline.timestamps_seconds) ||
        !Array.isArray(timeline.scores) ||
        !timeline.frame_indices.length ||
        timeline.frame_indices.length !== timeline.timestamps_seconds.length ||
        timeline.frame_indices.length !== timeline.scores.length ||
        !Number.isFinite(timeline.threshold)) {
      return false;
    }
    return timeline.frame_indices.every(function (frameIndex, index) {
      return Number.isInteger(frameIndex) &&
        frameIndex >= 0 &&
        Number.isFinite(timeline.timestamps_seconds[index]) &&
        Number.isFinite(timeline.scores[index]);
    });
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
        if (!isValidFrameTimeline(timeline)) {
          throw new Error("Frame timeline data is malformed or unavailable.");
        }
        var canvas = document.getElementById("frame-timeline-chart");
        var message = document.getElementById("xai-timeline-message");
        if (message) message.remove();
        frameChart = window.renderFrameTimeline(
          canvas,
          timeline,
          timeline.threshold,
          function (_frameIndex, seconds) {
            seekOriginalVideo(seconds);
            selectIntervalAt(seconds);
          }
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
    var localizedIntervals = result.temporal_localization &&
      result.temporal_localization.available
      ? result.temporal_localization.intervals
      : result.suspicious_intervals;
    renderIntervals(localizedIntervals || []);
    renderAnomalyClips(result.anomaly_clips);
    renderIncidentEvidence(result);
    renderAnalysisSummary(result, renderedIntervals);

    var original = document.getElementById("original-video");
    var processed = document.getElementById("processed-video");
    original.onerror = function () {
      setText(
        "original-meta",
        "The source video could not be played. Analysis results and evidence timestamps remain available."
      );
    };
    processed.onerror = function () {
      setText(
        "processed-meta",
        "The annotated video is unavailable. The original score timeline and analysis report remain available."
      );
    };
    original.src = data.media.original;
    processed.src = data.media.annotated || data.media.processed;
    original.load();
    processed.load();
    var download = document.getElementById("download-video");
    download.href = data.media.download;
    download.classList.remove("disabled-link");
    download.removeAttribute("aria-disabled");
    setText("original-meta", data.video.width + "×" + data.video.height + " · " + Number(data.video.fps).toFixed(2) + " FPS · " + formatDuration(data.video.duration));
    setText("processed-meta",
      "Annotated MP4 · total " + Number(result.processing_seconds).toFixed(2) +
      " sec · base pipeline " +
      Number(result.base_processing_seconds == null
        ? result.processing_seconds
        : result.base_processing_seconds).toFixed(2) +
      " sec · optional enrichment " +
      Number(result.optional_enrichment_seconds || 0).toFixed(2) + " sec"
    );
    var summary = document.getElementById("processing-summary");
    var scoreCount = Array.isArray(result.scores) ? result.scores.length : 0;
    summary.textContent = "Processing summary · " + Number(result.processing_seconds).toFixed(2) +
      " seconds · " + scoreCount + " model score samples · " + data.video.width + "×" + data.video.height;
    summary.hidden = false;

    var message = document.getElementById("chart-message");
    var validScores = Array.isArray(result.scores) &&
      result.scores.length > 0 &&
      result.scores.every(function (score) {
        return typeof score === "number" && Number.isFinite(score);
      });
    if (validScores &&
        Number.isFinite(data.video.duration) &&
        data.video.duration > 0 &&
        Number.isFinite(result.threshold) &&
        window.renderAnomalyChart) {
      chart = window.renderAnomalyChart(
        document.getElementById("anomaly-chart"),
        result.scores,
        result.threshold,
        data.video.duration,
        result.is_anomaly,
        function (seconds) {
          seekOriginalVideo(seconds);
          selectIntervalAt(seconds);
        }
      );
      message.hidden = Boolean(chart);
      if (!chart) message.textContent = "Chart library unavailable; analysis data is still available in the event list.";
    } else {
      message.hidden = false;
      message.textContent = validScores
        ? "Chart library or timeline data is unavailable; analysis details remain available below."
        : "The stored anomaly score timeline is malformed or unavailable.";
    }
    renderExplainability(result.explainability);
    renderActivityClassification(result.activity_classification, result.is_anomaly);
    renderEventClassification(result.event_classification, result.is_anomaly);
    renderObjectDetections(result.object_detection);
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
