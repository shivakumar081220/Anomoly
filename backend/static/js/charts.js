(function () {
  window.renderAnomalyChart = function (canvas, scores, threshold, duration, isAnomaly, onSelect) {
    if (!window.Chart || !canvas) return null;
    var context = canvas.getContext("2d");
    var fill = context.createLinearGradient(0, 0, 0, 230);
    fill.addColorStop(0, "rgba(102, 216, 223, .28)");
    fill.addColorStop(1, "rgba(102, 216, 223, .01)");
    var suspicious = scores.map(function (score) {
      return Boolean(isAnomaly && score >= threshold);
    });
    var labels = scores.map(function (_score, index) {
      var seconds = duration * (index + .5) / scores.length;
      return seconds.toFixed(1) + "s";
    });
    return new window.Chart(context, {
      type: "line",
      data: {
        labels: labels,
        datasets: [
          {
            label: "Anomaly score",
            data: scores,
            borderColor: "#66d8df",
            segment: {
              borderColor: function (segment) {
                return suspicious[segment.p1DataIndex] ? "#ff777e" : "#66d8df";
              }
            },
            backgroundColor: fill,
            borderWidth: 2,
            pointRadius: scores.length > 60 ? 0 : 2,
            pointHoverRadius: 4,
            pointBackgroundColor: suspicious.map(function (value) {
              return value ? "#ff777e" : "#a6f1ee";
            }),
            fill: true,
            tension: .28
          },
          {
            label: "Threshold",
            data: scores.map(function () { return threshold; }),
            borderColor: "#ff777e",
            borderWidth: 1.5,
            borderDash: [6, 5],
            pointRadius: 0,
            fill: false,
            tension: 0
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        onClick: function (event, _elements, activeChart) {
          if (typeof onSelect !== "function") return;
          var points = activeChart.getElementsAtEventForMode(
            event,
            "nearest",
            { intersect: false },
            true
          );
          if (points.length) {
            onSelect((points[0].index + .5) * duration / scores.length);
          }
        },
        interaction: { intersect: false, mode: "index" },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "#101b2b",
            borderColor: "rgba(159,181,211,.2)",
            borderWidth: 1,
            titleColor: "#dce8f7",
            bodyColor: "#9bacc2",
            callbacks: { label: function (item) { return item.dataset.label + ": " + Number(item.raw).toFixed(5); } }
          }
        },
        scales: {
          x: {
            ticks: { color: "#71839c", maxTicksLimit: 7, maxRotation: 0, font: { size: 9 } },
            grid: { color: "rgba(159,181,211,.07)" },
            border: { display: false }
          },
          y: {
            ticks: { color: "#71839c", maxTicksLimit: 5, font: { size: 9 } },
            grid: { color: "rgba(159,181,211,.07)" },
            border: { display: false }
          }
        }
      }
    });
  };

  window.renderFrameTimeline = function (canvas, timeline, threshold, onSelect) {
    if (!window.Chart || !canvas) return null;
    var labels = timeline.timestamps_seconds.map(function (seconds) {
      return Number(seconds).toFixed(2) + "s";
    });
    return new window.Chart(canvas.getContext("2d"), {
      type: "line",
      data: {
        labels: labels,
        datasets: [
          {
            label: "Frame-mapped anomaly score",
            data: timeline.scores,
            borderColor: "#63d7a1",
            segment: {
              borderColor: function (context) {
                return context.p1.parsed.y >= threshold ? "#ff777e" : "#63d7a1";
              }
            },
            pointBackgroundColor: timeline.scores.map(function (score) {
              return score >= threshold ? "#ff777e" : "#63d7a1";
            }),
            pointRadius: timeline.scores.length > 120 ? 0 : 2,
            pointHoverRadius: 4,
            borderWidth: 2,
            tension: 0,
            fill: false
          },
          {
            label: "Detection threshold",
            data: timeline.scores.map(function () { return threshold; }),
            borderColor: "#84b5ff",
            borderDash: [5, 5],
            borderWidth: 1.25,
            pointRadius: 0,
            fill: false
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        interaction: { intersect: false, mode: "index" },
        onClick: function (event, _elements, chart) {
          if (typeof onSelect !== "function") return;
          var points = chart.getElementsAtEventForMode(
            event,
            "nearest",
            { intersect: false },
            true
          );
          if (!points.length) return;
          var index = points[0].index;
          onSelect(
            timeline.frame_indices[index],
            timeline.timestamps_seconds[index]
          );
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              title: function (items) { return items[0].label; },
              label: function (item) {
                return item.dataset.label + ": " + Number(item.raw).toFixed(5);
              }
            }
          }
        },
        scales: {
          x: {
            ticks: { color: "#71839c", maxTicksLimit: 7, maxRotation: 0 },
            grid: { color: "rgba(159,181,211,.07)" }
          },
          y: {
            ticks: { color: "#71839c", maxTicksLimit: 5 },
            grid: { color: "rgba(159,181,211,.07)" }
          }
        }
      }
    });
  };
})();
