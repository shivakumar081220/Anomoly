const assert = require("node:assert/strict");
const test = require("node:test");
const { filterIntervals } = require("../backend/static/js/result_helpers.js");

test("filters intervals with malformed or reversed timestamps", () => {
  const validInterval = {
    start_seconds: 1.25,
    end_seconds: 2.5
  };
  const result = filterIntervals([
    validInterval,
    { start_seconds: "1.25", end_seconds: 2.5 },
    { start_seconds: 3, end_seconds: 2 }
  ]);

  assert.deepEqual(result, {
    intervals: [validInterval],
    invalidCount: 2
  });
});

test("distinguishes an empty interval list from malformed entries", () => {
  assert.deepEqual(filterIntervals([]), {
    intervals: [],
    invalidCount: 0
  });
  assert.deepEqual(filterIntervals([{ start_seconds: NaN, end_seconds: 1 }]), {
    intervals: [],
    invalidCount: 1
  });
});
