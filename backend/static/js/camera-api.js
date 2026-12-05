(function () {
  var apiKey = "";
  var promptShown = false;

  async function send(url, options) {
    var settings = options || {};
    var headers = new Headers(settings.headers || {});
    headers.set("Accept", "application/json");
    if (apiKey) headers.set("X-Camera-API-Key", apiKey);
    var response = await fetch(url, Object.assign({}, settings, {
      headers: headers,
      credentials: "same-origin"
    }));
    var payload = await response.json();
    if (
      response.status === 403 &&
      !apiKey &&
      !promptShown &&
      payload.error &&
      payload.error.code === "camera_access_denied"
    ) {
      promptShown = true;
      var supplied = window.prompt("Enter the configured camera API key:");
      if (supplied) {
        apiKey = supplied;
        return send(url, options);
      }
    }
    if (!response.ok || !payload.success) {
      throw new Error(
        payload.error && payload.error.message || "Camera service request failed."
      );
    }
    return payload.data;
  }

  window.cameraApi = { request: send };
})();
