(function () {
  async function send(url, options) {
    var settings = options || {};
    var headers = new Headers(settings.headers || {});
    headers.set("Accept", "application/json");
    var response = await fetch(url, Object.assign({}, settings, {
      headers: headers,
      credentials: "same-origin"
    }));
    var payload = await response.json();
    if (!response.ok || !payload.success) {
      throw new Error(
        payload.error && payload.error.message || "Camera service request failed."
      );
    }
    return payload.data;
  }

  window.cameraApi = { request: send };
})();
