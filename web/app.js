import { drawChart, formatPeriod, formatPolarity } from "./chart.js";
import { LABELS, labelledCsv, plainText, readComments, trend } from "./tracker.js";

const $ = (id) => document.getElementById(id);
const worker = new Worker("worker.js", { type: "module" });
const DOWNLOAD = "about 130 MB, once";
let ready = false;
let job = null;
let comments = [];

/** Label texts one by one. Calls onAnswer(index, scores) as each answer arrives. */
function label(texts, status, onAnswer) {
  return new Promise((resolve, reject) => {
    job = { status, onAnswer, resolve, reject };
    setBusy(true);
    if (!ready) showProgress(status, "Getting the model ready");
    worker.postMessage({ id: 1, texts: texts.map(plainText) });
  }).finally(() => {
    job = null;
    setBusy(false);
  });
}

worker.onmessage = ({ data }) => {
  if (data.type === "progress") {
    const [loaded, total] = [data.loaded, data.total].map((bytes) => Math.round(bytes / 1e6));
    if (ready || !job) return;
    if (data.loaded < data.total) showProgress(job.status, `Downloading the model: ${loaded} of ${total} MB`, loaded / total);
    else showProgress(job.status, "Starting the model");
  } else if (data.type === "answer") {
    if (!ready) {
      ready = true;
      nameButtons();
    }
    job.onAnswer(data.index, data.scores);
  } else if (data.type === "done") {
    job.resolve();
  } else {
    job.reject(new Error("The model could not start. Check your connection and try again."));
  }
};
worker.onerror = () => job?.reject(new Error("This browser could not run the model. Try a recent Chrome, Edge, Firefox or Safari."));

function setBusy(busy) {
  for (const control of document.querySelectorAll("button, input, select")) control.disabled = busy;
}

function nameButtons() {
  for (const button of document.querySelectorAll("[data-needs-model]")) {
    button.dataset.name ??= button.textContent.trim();
    button.textContent = ready ? button.dataset.name : `${button.dataset.name} (downloads ${DOWNLOAD})`;
  }
}

function showProgress(status, text, share) {
  status.classList.remove("problem");
  let bar = status.querySelector("progress");
  if (!bar) {
    bar = document.createElement("progress");
    bar.setAttribute("aria-label", "Progress");
    status.replaceChildren(document.createElement("span"), bar);
  }
  status.firstChild.textContent = text;
  if (share === undefined) bar.removeAttribute("value");
  else bar.value = share;
}

function showProblem(status, error) {
  status.classList.add("problem");
  status.textContent = error.message;
}

function clear(status) {
  status.classList.remove("problem");
  status.replaceChildren();
}

const capital = (word) => word[0].toUpperCase() + word.slice(1);

// Sentence

$("sentence-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const status = $("sentence-status");
  const sentence = $("sentence").value;
  if (plainText(sentence) === "") {
    $("answer").hidden = true;
    showProblem(status, new Error("Write at least one word. The model cannot read emoji or symbols."));
    return;
  }
  try {
    await label([sentence], status, (_, scores) => showAnswer(scores));
    clear(status);
  } catch (error) {
    $("answer").hidden = true;
    showProblem(status, error);
  }
});

for (const button of document.querySelectorAll(".example")) {
  button.addEventListener("click", () => {
    $("sentence").value = button.querySelector("[lang=sw]").textContent;
    // Before the download, only fill in the sentence. The main button says how big the model is.
    if (ready) $("sentence-form").requestSubmit();
    else $("sentence-form").querySelector("[type=submit]").focus();
  });
}

function showAnswer(scores) {
  const share = Object.fromEntries(scores.map(({ label, score }) => [label, score]));
  const chosen = scores.reduce((best, next) => (next.score > best.score ? next : best)).label;
  const rows = LABELS.map((name) => {
    const row = document.createElement("div");
    const [term, bar, value] = ["dt", "dd", "dd"].map((tag) => document.createElement(tag));
    row.classList.toggle("chosen", name === chosen);
    row.style.setProperty("--tone", `var(--${name})`);
    row.style.setProperty("--share", share[name]);
    term.textContent = capital(name);
    bar.append(Object.assign(document.createElement("div"), { className: "bar" }));
    value.textContent = `${Math.round(share[name] * 100)}%`;
    value.className = "share";
    row.append(term, bar, value);
    return row;
  });
  $("answer").replaceChildren(...rows);
  $("answer").hidden = false;
}

// Trend

$("use-example").addEventListener("click", async () => {
  const response = await fetch("comments.csv").catch(() => null);
  if (!response?.ok) {
    showProblem($("trend-status"), new Error("The example comments did not load. Try again."));
    return;
  }
  track(await response.text());
});

$("file").addEventListener("change", async ({ target }) => {
  const [file] = target.files;
  if (file) await track(await file.text());
  target.value = "";
});

async function track(content) {
  const status = $("trend-status");
  clear(status);
  $("trend-result").hidden = true;
  try {
    const read = readComments(content);
    await label(read.map(({ text }) => text), status, (index, scores) => {
      read[index].label = scores.reduce((best, next) => (next.score > best.score ? next : best)).label;
      showProgress(status, `Labelled ${index + 1} of ${read.length} comments`, (index + 1) / read.length);
    });
    comments = read;
    clear(status);
    $("trend-result").hidden = false;
    showTrend();
    showComments();
  } catch (error) {
    showProblem(status, error);
  }
}

function showTrend() {
  const every = $("every").value;
  const periods = trend(comments, every);
  drawChart($("chart"), periods, every);
  fillTable(
    $("periods"),
    [capital(every), "Polarity", "Comments", ...LABELS.map(capital)],
    periods.map((period) => [
      formatPeriod(period.start, every),
      formatPolarity(period.polarity),
      period.total,
      ...LABELS.map((name) => period[name]),
    ]),
    (index) => (index > 0 ? "number" : ""),
  );
}

function showComments() {
  fillTable(
    $("comments"),
    ["Date", "Comment", "Label"],
    comments.map(({ date, text, label }) => [formatPeriod(date, "day"), text, label]),
    (index) => (index === 2 ? "tag" : ""),
  );
}

function fillTable(table, header, rows, classOf) {
  const line = (cells, tag) => {
    const row = document.createElement("tr");
    cells.forEach((value, index) => {
      const cell = document.createElement(tag);
      cell.textContent = value;
      const name = classOf(index);
      if (name === "number" || tag === "td") cell.className = name;
      if (name === "tag" && tag === "td") cell.style.setProperty("--tone", `var(--${value})`);
      row.append(cell);
    });
    return row;
  };
  const [head, body] = ["thead", "tbody"].map((tag) => document.createElement(tag));
  head.append(line(header, "th"));
  body.append(...rows.map((cells) => line(cells, "td")));
  table.replaceChildren(head, body);
}

$("every").addEventListener("change", showTrend);

$("save").addEventListener("click", () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([labelledCsv(comments)], { type: "text/csv" }));
  link.download = "labelled.csv";
  link.click();
  URL.revokeObjectURL(link.href);
});

new ResizeObserver(() => {
  if (!$("trend-result").hidden) showTrend();
}).observe($("chart"));

nameButtons();
