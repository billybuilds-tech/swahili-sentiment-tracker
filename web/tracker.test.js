// Run with: node --test "web/*.test.js"
import assert from "node:assert/strict";
import test from "node:test";

import { labelledCsv, parseCsv, plainText, readComments, trend } from "./tracker.js";

const day = (text) => new Date(`${text}T00:00:00Z`);

// The cases from tests/test_classify.py.
test("plainText gives the same text as the Python version", () => {
  const cases = {
    "Huduma mbovu sana!!! 😡": "Huduma mbovu sana",
    "Angalia https://example.com/duka?id=1 sasa": "Angalia sasa",
    "@duka_letu asante": "asante",
    "Ng'ombe na ng’ombe": "Ngombe na ngombe",
    "Bei ni 5,000/=": "Bei ni 5 000",
    "nzuri,sana": "nzuri sana",
    "🙏🙏": "",
  };
  for (const [raw, expected] of Object.entries(cases)) assert.equal(plainText(raw), expected);
});

test("parseCsv handles quotes, commas, line breaks and Excel's first character", () => {
  const content = '\uFEFFdate,text\r\n2026-01-05,"Nzuri, ""sana"""\r\n2026-01-06,"a\nb"\r\n\r\n';
  assert.deepEqual(parseCsv(content), [
    ["date", "text"],
    ["2026-01-05", 'Nzuri, "sana"'],
    ["2026-01-06", "a\nb"],
  ]);
});

test("readComments finds the columns in any order and skips empty text", () => {
  const comments = readComments("Text,branch,Date\nSafi,Mwanza,2026-01-05\n ,Arusha,2026-01-06\n");
  assert.deepEqual(comments, [{ date: day("2026-01-05"), text: "Safi" }]);
});

test("readComments explains what is wrong with a file", () => {
  assert.throws(() => readComments("date,comment\n2026-01-05,Sawa\n"), /It has: date, comment/);
  assert.throws(() => readComments("date,text\n03/04/2026,Sawa\n"), /Row 2 .*"03\/04\/2026"/);
  assert.throws(() => readComments("date,text\n2026-02-30,Sawa\n"), /2026-02-30/);
  assert.throws(() => readComments(""), /It has: nothing/);
  assert.throws(() => readComments("date,text\n"), /no comments/);
});

test("trend groups by week from Monday and keeps empty weeks", () => {
  const weeks = trend([
    { date: day("2026-09-07"), label: "positive" },
    { date: day("2026-09-13"), label: "negative" },
    { date: day("2026-09-21"), label: "positive" },
  ]);
  assert.deepEqual(
    weeks.map(({ start, total, polarity }) => [start.toISOString().slice(0, 10), total, polarity]),
    [
      ["2026-09-07", 2, 0],
      ["2026-09-14", 0, null],
      ["2026-09-21", 1, 1],
    ],
  );
});

test("trend steps over months of different lengths", () => {
  const months = trend(
    ["2026-01-31", "2026-03-01"].map((date) => ({ date: day(date), label: "neutral" })),
    "month",
  );
  assert.deepEqual(months.map(({ start }) => start.getUTCMonth()), [0, 1, 2]);
});

test("the interval matches the Python version", () => {
  // From track.polarity with 2 negative, 3 neutral and 5 positive comments.
  const labels = ["negative", "negative", "neutral", "neutral", "neutral"];
  labels.push(...Array(5).fill("positive"));
  const [week] = trend(labels.map((label) => ({ date: day("2026-09-07"), label })));
  assert.ok(Math.abs(week.polarity - 0.3) < 1e-12);
  assert.ok(Math.abs(week.low - -0.19547825202005797) < 1e-9);
  assert.ok(Math.abs(week.high - 0.795478252020058) < 1e-9);
});

test("labelledCsv can be read back", () => {
  const csv = labelledCsv([{ date: day("2026-01-05"), text: 'Nzuri, "sana"', label: "positive" }]);
  assert.deepEqual(parseCsv(csv)[1], ["2026-01-05", 'Nzuri, "sana"', "positive"]);
});
