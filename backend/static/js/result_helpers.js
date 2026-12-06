(function (root) {
  function filterIntervals(value) {
    var intervals = Array.isArray(value) ? value : [];
    var validIntervals = intervals.filter(function (interval) {
      return interval &&
        typeof interval.start_seconds === "number" &&
        Number.isFinite(interval.start_seconds) &&
        interval.start_seconds >= 0 &&
        typeof interval.end_seconds === "number" &&
        Number.isFinite(interval.end_seconds) &&
        interval.end_seconds >= interval.start_seconds;
    });

    return {
      intervals: validIntervals,
      invalidCount: intervals.length - validIntervals.length
    };
  }

  var helpers = { filterIntervals: filterIntervals };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = helpers;
  } else {
    root.AnomolyResultHelpers = helpers;
  }
})(typeof window !== "undefined" ? window : globalThis);
