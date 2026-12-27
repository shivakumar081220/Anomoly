document.addEventListener("DOMContentLoaded", function () {
  var page = document.getElementById("phone-live-page");
  if (!page) return;
  var token = page.dataset.token;
  var video = document.getElementById("phone-camera");
  var canvas = document.getElementById("phone-frame");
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
        .then(function (payload) {
          var data = payload.data || {};
          document.getElementById("phone-live-status").textContent =
            data.status === "anomaly" ? "Anomaly detected · " + Number(data.score).toFixed(4) :
            data.status === "normal" ? "Normal · " + Number(data.score).toFixed(4) :
            data.status === "warming_up" ? "Warming up…" : "Camera active.";
        })
        .catch(function () {});
    }, "image/jpeg", 0.72);
  }

  document.getElementById("start-phone-camera").addEventListener("click", async function () {
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false
      });
      video.srcObject = stream;
      document.getElementById("start-phone-camera").hidden = true;
      document.getElementById("phone-live-status").textContent = "Camera active.";
      timer = window.setInterval(sendFrame, 700);
    } catch (error) {
      document.getElementById("phone-live-status").textContent = "Camera access failed: " + error.message;
    }
  });

  window.addEventListener("beforeunload", function () {
    window.clearInterval(timer);
    if (stream) stream.getTracks().forEach(function (track) { track.stop(); });
  });
});
