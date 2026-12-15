// Draws polarity per period with its interval, above the number of comments.

const HEIGHT = { line: 210, gap: 34, bars: 52, axis: 26 };
const LEFT = 34;

const make = (name, attributes = {}, text) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
};

export const formatPolarity = (value) =>
  value === null ? "no comments" : `${value > 0 ? "+" : value < 0 ? "\u2212" : ""}${Math.abs(value).toFixed(2)}`;

export function formatPeriod(start, every) {
  const options = every === "month" ? { month: "short", year: "numeric" } : { day: "numeric", month: "short" };
  return start.toLocaleDateString("en-GB", { ...options, timeZone: "UTC" });
}

export function drawChart(box, periods, every) {
  const width = box.clientWidth;
  const height = HEIGHT.line + HEIGHT.gap + HEIGHT.bars + HEIGHT.axis;
  const step = (width - LEFT) / periods.length;
  const x = (index) => LEFT + step * (index + 0.5);
  const y = (value) => 8 + ((1 - value) / 2) * (HEIGHT.line - 16);
  const floor = HEIGHT.line + HEIGHT.gap + HEIGHT.bars;
  const most = Math.max(...periods.map(({ total }) => total));

  const svg = make("svg", {
    viewBox: `0 0 ${width} ${height}`,
    height,
    role: "img",
    "aria-label": `Polarity per ${every}. The numbers are in the table below the chart.`,
  });
  for (const value of [1, 0, -1]) {
    svg.append(make("text", { x: LEFT - 8, y: y(value) + 4, "text-anchor": "end" }, ["\u22121", "0", "+1"][value + 1]));
  }
  svg.append(make("line", { class: "zero", x1: LEFT, x2: width, y1: y(0), y2: y(0) }));

  // A period without comments breaks the line instead of being drawn as zero.
  for (const run of unbroken(periods)) {
    const upper = run.map((i) => `${x(i)},${y(periods[i].high)}`);
    const lower = run.map((i) => `${x(i)},${y(periods[i].low)}`).reverse();
    if (run.length > 1) {
      svg.append(make("polygon", { class: "band", points: [...upper, ...lower].join(" ") }));
      svg.append(make("polyline", { class: "line", points: run.map((i) => `${x(i)},${y(periods[i].polarity)}`).join(" ") }));
    }
  }

  svg.append(make("text", { x: LEFT, y: HEIGHT.line + HEIGHT.gap - 10 }, `Number of comments (most in one ${every}: ${most})`));
  const barWidth = Math.min(24, Math.max(1, step - 2));
  const every_nth = Math.ceil(periods.length / Math.max(1, Math.floor((width - LEFT) / 64)));
  periods.forEach((period, index) => {
    const tall = (period.total / most) * HEIGHT.bars;
    svg.append(make("rect", { class: "volume", x: x(index) - barWidth / 2, y: floor - tall, width: barWidth, height: tall }));
    if (period.polarity !== null) svg.append(make("circle", { class: "dot", cx: x(index), cy: y(period.polarity), r: step < 10 ? 2.5 : 5 }));
    if (index % every_nth === 0) {
      svg.append(make("text", { x: x(index), y: floor + 18, "text-anchor": "middle" }, formatPeriod(period.start, every)));
    }
  });
  svg.append(make("line", { class: "axis", x1: LEFT, x2: width, y1: floor, y2: floor }));

  const guide = make("line", { class: "guide", y1: 0, y2: floor, visibility: "hidden" });
  svg.prepend(guide);
  const tooltip = document.createElement("div");
  tooltip.className = "tooltip";
  tooltip.hidden = true;
  svg.addEventListener("pointermove", (event) => {
    const left = event.clientX - svg.getBoundingClientRect().left;
    const index = Math.min(periods.length - 1, Math.max(0, Math.floor((left - LEFT) / step)));
    const { start, polarity, negative, neutral, positive } = periods[index];
    const title = document.createElement("strong");
    title.textContent = `${formatPeriod(start, every)}: ${formatPolarity(polarity)}`;
    tooltip.replaceChildren(title, document.createElement("br"), `${negative} negative, ${neutral} neutral, ${positive} positive`);
    tooltip.hidden = false;
    const past = x(index) + 12 + tooltip.offsetWidth > width;
    tooltip.style.left = `${past ? Math.max(0, x(index) - 12 - tooltip.offsetWidth) : x(index) + 12}px`;
    guide.setAttribute("x1", x(index));
    guide.setAttribute("x2", x(index));
    guide.setAttribute("visibility", "visible");
  });
  svg.addEventListener("pointerleave", () => {
    tooltip.hidden = true;
    guide.setAttribute("visibility", "hidden");
  });
  box.replaceChildren(svg, tooltip);
}

function unbroken(periods) {
  const runs = [[]];
  periods.forEach(({ polarity }, index) => {
    if (polarity === null) runs.push([]);
    else runs.at(-1).push(index);
  });
  return runs.filter((run) => run.length > 0);
}
