document.addEventListener("DOMContentLoaded", function () {
  var page = document.getElementById("live-detection-page");
  if (!page) return;
  if (!window.isSecureContext && window.location.hostname !== "localhost") {
    document.getElementById("live-detection-status").textContent =
      "Camera access requires HTTPS or localhost.";
  }
  var token = page.dataset.token;
  var video = document.getElementById("desktop-camera");
  var canvas = document.getElementById("desktop-frame");
  var stream = null;
  var timer = null;

  function sendFrame() {
    if (!stream || video.readyState < 2) return;
    canvas.width = 320;
    canvas.height = 240;
    canvas.getContext("2d").drawImage(video, 0, 0, 320, 240);
    canvas.toBlob(function (blob) {
      if (!blob) return;
      var form = new FormData();
      form.append("frame", blob, "frame.jpg");
      fetch("/api/live-detection/" + encodeURIComponent(token) + "/frame", { method: "POST", body: form })
        .then(function (response) { return response.json(); })
        .then(updateStatus)
        .catch(function () {});
    }, "image/jpeg", 0.72);
  }

  function updateStatus(payload) {
    var data = payload && payload.data;
    if (!data) return;
    document.getElementById("live-detection-status").textContent =
      data.status === "normal" ? "Normal" : data.status === "anomaly" ? "Anomaly detected" : data.status === "warming_up" ? "Warming up" : "Waiting for camera";
    document.getElementById("live-detection-score").textContent =
      data.score === null ? "—" : Number(data.score).toFixed(4);
  }

  document.getElementById("start-desktop-camera").addEventListener("click", async function () {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
      video.srcObject = stream;
      document.getElementById("start-desktop-camera").hidden = true;
      document.getElementById("stop-desktop-camera").hidden = false;
      timer = window.setInterval(sendFrame, 700);
    } catch (error) {
      document.getElementById("live-detection-status").textContent = "Camera access failed: " + error.message;
    }
  });

  document.getElementById("stop-desktop-camera").addEventListener("click", function () {
    window.clearInterval(timer);
    if (stream) stream.getTracks().forEach(function (track) { track.stop(); });
    video.srcObject = null;
    stream = null;
    document.getElementById("start-desktop-camera").hidden = false;
    document.getElementById("stop-desktop-camera").hidden = true;
  });

  window.setInterval(function () {
    fetch("/api/live-detection/" + encodeURIComponent(token) + "/status")
      .then(function (response) { return response.json(); })
      .then(updateStatus)
      .catch(function () {});
  }, 1500);

  var preview = document.getElementById("phone-live-preview");
  var previewMessage = document.getElementById("phone-preview-message");
  window.setInterval(function () {
    var url = "/api/live-detection/" + encodeURIComponent(token) + "/preview?time=" + Date.now();
    fetch(url)
      .then(function (response) {
        if (!response.ok) throw new Error("No phone frame");
        return response.blob();
      })
      .then(function (blob) {
        preview.src = URL.createObjectURL(blob);
        preview.hidden = false;
        previewMessage.hidden = true;
      })
      .catch(function () {});
  }, 500);
});
