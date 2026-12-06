document.addEventListener("DOMContentLoaded", function () {
  var input = document.getElementById("video-input");
  var dropzone = document.getElementById("dropzone");
  var browse = document.getElementById("browse-button");
  var preview = document.getElementById("file-preview");
  var empty = document.getElementById("dropzone-empty");
  var localVideo = document.getElementById("local-preview");
  var analyzeButton = document.getElementById("analyze-button");
  var explainabilityInput = document.getElementById("explainability-input");
  var objectDetectionInput = document.getElementById("object-detection-input");
  var objectDetectionAllFramesInput = document.getElementById("object-detection-all-frames-input");
  var errorBox = document.getElementById("upload-error");
  var processing = document.getElementById("processing-state");
  var objectUrl = null;
  var selectedFile = null;
  var maxBytes = 200 * 1024 * 1024;
  var acceptedExtensions = [".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpeg4", ".mpg"];

  function showError(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
  }

  function clearSelection() {
    selectedFile = null;
    input.value = "";
    analyzeButton.disabled = true;
    preview.hidden = true;
    empty.hidden = false;
    localVideo.removeAttribute("src");
    localVideo.load();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    errorBox.hidden = true;
  }

  function selectFile(file) {
    if (!file) return;
    errorBox.hidden = true;
    var extension = "." + (file.name.split(".").pop() || "").toLowerCase();
    if (file.size > maxBytes) {
      showError("This video exceeds the 200 MiB upload limit.");
      return;
    }
    if (!acceptedExtensions.includes(extension)) {
      showError("Unsupported format. Choose an MP4, AVI, MOV, MKV, MPEG, or MPG video.");
      return;
    }
    selectedFile = file;
    document.getElementById("file-name").textContent = file.name;
    document.getElementById("file-meta").textContent = formatBytes(file.size) + " · Reading video metadata…";
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    localVideo.src = objectUrl;
    preview.hidden = false;
    empty.hidden = true;
    analyzeButton.disabled = false;
    localVideo.onloadedmetadata = function () {
      var duration = Number.isFinite(localVideo.duration) ? formatDuration(localVideo.duration) : "Duration unavailable";
      document.getElementById("file-meta").textContent = formatBytes(file.size) + " · " + duration;
    };
    localVideo.onerror = function () {
      document.getElementById("file-meta").textContent = formatBytes(file.size) + " · Browser preview unavailable; server validation will still run";
    };
  }

  function formatBytes(bytes) {
    return bytes >= 1024 * 1024 ? (bytes / (1024 * 1024)).toFixed(1) + " MiB" : (bytes / 1024).toFixed(0) + " KiB";
  }

  function formatDuration(seconds) {
    var whole = Math.floor(seconds);
    return Math.floor(whole / 60) + ":" + String(whole % 60).padStart(2, "0");
  }

  function setProcessing(status) {
    processing.hidden = false;
    var title = document.getElementById("processing-title");
    var message = document.getElementById("processing-message");
    var states = {
      uploading: ["Uploading video…", "The server is validating the video file and metadata."],
      queued: ["Analysis queued", "Waiting for the inference worker to begin."],
      processing: ["Analyzing video…", "C3D feature extraction and anomaly inference are running."],
      "object-detection": ["Detecting objects…", "The optional detector samples selected frames."],
      failed: ["Analysis failed", "The server could not complete this inference job."]
    };
    var copy = states[status] || ["Preparing analysis…", "Checking the real job status."];
    title.textContent = copy[0];
    message.textContent = copy[1];
  }

  async function pollStatus(jobId) {
    while (true) {
      var response = await fetch("/api/videos/status/" + encodeURIComponent(jobId), { headers: { "Accept": "application/json" } });
      var payload = await response.json();
      if (!response.ok || !payload.success) throw new Error(payload.error && payload.error.message || "Could not read the analysis status.");
      var status = payload.data.status;
      setProcessing(status);
      if (status === "completed") {
        window.location.assign("/results/" + encodeURIComponent(jobId));
        return;
      }
      if (status === "failed") throw new Error(payload.data.error || "Video analysis failed.");
      await new Promise(function (resolve) { window.setTimeout(resolve, 1400); });
    }
  }

  browse.addEventListener("click", function (event) {
    event.stopPropagation();
    input.click();
  });
  dropzone.addEventListener("click", function (event) {
    if (event.target.closest("button") || event.target.closest("video")) return;
    input.click();
  });
  dropzone.addEventListener("keydown", function (event) {
    if ((event.key === "Enter" || event.key === " ") && event.target === dropzone) {
      event.preventDefault();
      input.click();
    }
  });
  input.addEventListener("change", function () { selectFile(input.files[0]); });
  document.getElementById("remove-file").addEventListener("click", function (event) {
    event.stopPropagation();
    clearSelection();
  });
  objectDetectionInput.addEventListener("change", function () {
    objectDetectionAllFramesInput.disabled = !objectDetectionInput.checked;
    if (!objectDetectionInput.checked) objectDetectionAllFramesInput.checked = false;
  });
  ["dragenter", "dragover"].forEach(function (name) {
    dropzone.addEventListener(name, function (event) {
      event.preventDefault();
      dropzone.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach(function (name) {
    dropzone.addEventListener(name, function (event) {
      event.preventDefault();
      dropzone.classList.remove("drag-over");
    });
  });
  dropzone.addEventListener("drop", function (event) {
    selectFile(event.dataTransfer.files[0]);
  });
  analyzeButton.addEventListener("click", async function () {
    if (!selectedFile) return;
    analyzeButton.disabled = true;
    errorBox.hidden = true;
    setProcessing("uploading");
    try {
      var formData = new FormData();
      formData.append("file", selectedFile);
      var uploadResponse = await fetch("/api/videos/upload", { method: "POST", body: formData });
      var uploadPayload = await uploadResponse.json();
      if (!uploadResponse.ok || !uploadPayload.success) {
        throw new Error(uploadPayload.error && uploadPayload.error.message || "Video upload failed.");
      }
      var jobId = uploadPayload.data.job_id;
      var metadata = uploadPayload.data;
      document.getElementById("file-meta").textContent = formatBytes(selectedFile.size) + " · " +
        formatDuration(metadata.duration) + " · " + metadata.width + "×" + metadata.height +
        " · " + Number(metadata.fps).toFixed(2) + " FPS";
      var analysisResponse = await fetch("/api/videos/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json", "Accept": "application/json" },
        body: JSON.stringify({
          job_id: jobId,
          explainability: explainabilityInput.checked,
          object_detection: objectDetectionInput.checked,
          object_detection_all_frames: objectDetectionAllFramesInput.checked
        })
      });
      var analysisPayload = await analysisResponse.json();
      if (!analysisResponse.ok || !analysisPayload.success) {
        throw new Error(analysisPayload.error && analysisPayload.error.message || "Could not start video analysis.");
      }
      await pollStatus(jobId);
    } catch (error) {
      showError(error.message);
      document.getElementById("processing-title").textContent = "Unable to continue";
      document.getElementById("processing-message").textContent = "Check the selected video and try again.";
      analyzeButton.disabled = false;
    }
  });
});
