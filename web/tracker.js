// The same rules as classify.py and track.py, for the browser. tracker.test.js compares the two.

export const LABELS = ["negative", "neutral", "positive"];
const DAY = 24 * 60 * 60 * 1000;

/** Make a comment look like the training tweets, which have no links, names or symbols. */
export function plainText(text) {
  return text
    .replace(/https?:\/\/\S+|www\.\S+|@[\p{L}\p{N}_]+/gu, " ")
    .replace(/['\u2018\u2019`]/g, "")
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim();
}

/** Split CSV text into rows of cells. Quoted cells may hold commas, quotes and line breaks. */
export function parseCsv(content) {
  const rows = [];
  let row = [];
  let cell = "";
  let quoted = false;
  const text = content.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  for (let i = 0; i < text.length; i++) {
    const letter = text[i];
    if (quoted) {
      if (letter !== '"') cell += letter;
      else if (text[i + 1] === '"') cell += text[++i];
      else quoted = false;
    } else if (letter === '"' && cell === "") {
      quoted = true;
    } else if (letter === "," || letter === "\n") {
      row.push(cell);
      cell = "";
      if (letter === "\n") {
        rows.push(row);
        row = [];
      }
    } else {
      cell += letter;
    }
  }
  if (cell !== "" || row.length > 0) rows.push([...row, cell]);
  return rows.filter((cells) => cells.some((value) => value.trim() !== ""));
}

/** Read the date and text columns. Throws an error that says what to change in the file. */
export function readComments(content) {
  const [header = [], ...rows] = parseCsv(content);
  const names = header.map((name) => name.trim().toLowerCase());
  const [dateAt, textAt] = ["date", "text"].map((name) => names.indexOf(name));
  if (dateAt < 0 || textAt < 0) {
    throw new Error(
      `The file needs a "date" and a "text" column. It has: ${header.join(", ") || "nothing"}.`,
    );
  }
  const comments = [];
  rows.forEach((cells, index) => {
    const text = (cells[textAt] ?? "").trim();
    if (text === "") return;
    const value = (cells[dateAt] ?? "").trim();
    const date = parseDate(value);
    if (date === null) {
      throw new Error(`Row ${index + 2} has the date "${value}". Write dates as 2026-12-31.`);
    }
    comments.push({ date, text });
  });
  if (comments.length === 0) throw new Error("The file has no comments.");
  return comments;
}

// 03/04/2026 is March in some files and April in others, so only year-month-day is accepted.
function parseDate(value) {
  const match = /^(\d{4})-(\d{2})-(\d{2})(?:[T ].*)?$/.exec(value);
  if (!match) return null;
  const [year, month, day] = match.slice(1).map(Number);
  const date = new Date(Date.UTC(year, month - 1, day));
  return date.getUTCMonth() === month - 1 && date.getUTCDate() === day ? date : null;
}

/** First day of the day, week (from Monday) or month that a date belongs to. */
export function periodStart(date, every) {
  if (every === "month") return new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), 1));
  if (every === "week") return new Date(date.getTime() - ((date.getUTCDay() + 6) % 7) * DAY);
  return date;
}

function nextPeriod(start, every) {
  if (every === "month") {
    return new Date(Date.UTC(start.getUTCFullYear(), start.getUTCMonth() + 1, 1));
  }
  return new Date(start.getTime() + (every === "week" ? 7 : 1) * DAY);
}

/** Comments per label and polarity with its 95% interval, for every period from first to last. */
export function trend(comments, every = "week") {
  const counts = new Map();
  for (const { date, label } of comments) {
    const key = periodStart(date, every).getTime();
    if (!counts.has(key)) counts.set(key, { negative: 0, neutral: 0, positive: 0 });
    counts.get(key)[label] += 1;
  }
  const last = Math.max(...counts.keys());
  const periods = [];
  let start = new Date(Math.min(...counts.keys()));
  for (; start.getTime() <= last; start = nextPeriod(start, every)) {
    const count = counts.get(start.getTime()) ?? { negative: 0, neutral: 0, positive: 0 };
    periods.push({ start, ...count, ...polarity(count) });
  }
  return periods;
}

function polarity({ negative, neutral, positive }) {
  const total = negative + neutral + positive;
  if (total === 0) return { total, polarity: null, low: null, high: null };
  const value = (positive - negative) / total;
  // One extra comment per label keeps the interval from shrinking to zero in a tiny period.
  const [bad, good] = [(negative + 1) / (total + 3), (positive + 1) / (total + 3)];
  const margin = 1.96 * Math.sqrt((good + bad - (good - bad) ** 2) / total);
  return {
    total,
    polarity: value,
    low: Math.max(-1, value - margin),
    high: Math.min(1, value + margin),
  };
}

/** CSV text with one row per comment and the label the model gave it. */
export function labelledCsv(comments) {
  const quote = (value) => `"${value.replaceAll('"', '""')}"`;
  const rows = comments.map(
    ({ date, text, label }) => `${date.toISOString().slice(0, 10)},${quote(text)},${label}`,
  );
  return `\uFEFFdate,text,label\n${rows.join("\n")}\n`;
}
