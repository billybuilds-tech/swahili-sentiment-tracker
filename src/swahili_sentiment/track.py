"""Label a CSV of dated comments and show how opinion changes over time.

Run with: python -m swahili_sentiment.track examples/comments.csv
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from swahili_sentiment import LABELS
from swahili_sentiment.classify import MODELS, default_model, load_classifier
from swahili_sentiment.evaluate import CHART_FONT

PERIODS = {"day": "D", "week": "W", "month": "M"}
BLUE, INK, MUTED, RULE = "#257de0", "#191919", "#666666", "#d4d4d4"


def read_comments(
    path: Path, date_column: str = "date", text_column: str = "text", date_format: str = "ISO8601"
) -> pd.DataFrame:
    """Read the CSV, parse its dates and drop rows without any text."""
    comments = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing = {date_column, text_column} - set(comments.columns)
    if missing:
        raise SystemExit(
            f"{path} has no column called {', '.join(sorted(missing))}. "
            f"It has: {', '.join(comments.columns)}."
        )
    comments = comments[comments[text_column].str.strip() != ""].reset_index(drop=True)
    dates = pd.to_datetime(comments[date_column], format=date_format, errors="coerce")
    if dates.isna().any():
        # 03/04/2026 is March in some files and April in others, so the format is never guessed.
        row = dates.isna().idxmax()
        raise SystemExit(
            f"Cannot read the date {comments.loc[row, date_column]!r}. Dates should look like "
            '2026-12-31. For 31/12/2026, add --date-format "%d/%m/%Y".'
        )
    return comments.assign(**{date_column: dates})


def polarity(counts: pd.DataFrame) -> pd.DataFrame:
    """Share of positive minus share of negative comments, with a 95% interval.

    Polarity runs from -1 (all negative) to 1 (all positive). The interval covers the chance of
    who happened to comment in that period. It does not cover mistakes made by the model.
    """
    comments = counts.sum(axis=1)
    value = (counts["positive"] - counts["negative"]) / comments.where(comments > 0)
    # One extra comment per label keeps the interval from shrinking to zero in a tiny period.
    share = (counts + 1).div(comments + len(LABELS), axis=0)
    spread = share["positive"] + share["negative"] - (share["positive"] - share["negative"]) ** 2
    margin = 1.96 * np.sqrt(spread / comments.where(comments > 0))
    return pd.DataFrame(
        {
            "polarity": value,
            "low": (value - margin).clip(lower=-1),
            "high": (value + margin).clip(upper=1),
        }
    )


def trend(dates: pd.Series, labels, every: str = "week") -> pd.DataFrame:
    """Comments per label and polarity for each period, including periods with no comments."""
    periods = dates.dt.to_period(PERIODS[every])
    counts = pd.crosstab(periods.to_numpy(), np.asarray(labels))
    every_period = pd.period_range(periods.min(), periods.max(), freq=PERIODS[every])
    counts = counts.reindex(index=every_period, columns=list(LABELS), fill_value=0)
    table = pd.concat([counts.sum(axis=1).rename("comments"), counts, polarity(counts)], axis=1)
    table.index = table.index.start_time
    return table.rename_axis("start")


def draw_trend(table: pd.DataFrame, every: str, path: Path) -> None:
    """Polarity as a line with its interval, above the number of comments."""
    plt.rcParams["font.family"] = CHART_FONT
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(7.5, 4.4), dpi=200, sharex=True, height_ratios=[3, 1]
    )
    x = np.arange(len(table))
    top.axhline(0, color=RULE, linewidth=1)
    top.fill_between(x, table["low"], table["high"], color=BLUE, alpha=0.12, linewidth=0)
    top.plot(
        x,
        table["polarity"],
        color=BLUE,
        linewidth=2,
        marker="o",
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=1.5,
    )
    limit = np.ceil(table[["low", "high"]].abs().max().max() * 4) / 4
    top.set_ylim(-limit, limit)
    top.set_yticks([-limit, 0, limit], [f"{-limit:+.2f}", "0", f"{limit:+.2f}"])
    top.set_title(
        f"Polarity per {every}: share of positive minus share of negative comments",
        loc="left",
        fontsize=11,
        color=INK,
        pad=10,
    )
    top.text(
        0, 1, "Shaded: 95% interval", transform=top.transAxes, va="top", fontsize=9, color=MUTED
    )
    bottom.bar(x, table["comments"], width=0.5, color="#9c9c9c")
    bottom.set_title("Number of comments", loc="left", fontsize=9, color=MUTED)
    bottom.yaxis.set_major_locator(MaxNLocator(nbins=2, integer=True))

    step = max(1, int(np.ceil(len(table) / 10)))
    pattern = "%b %Y" if every == "month" else "%d %b"
    bottom.set_xticks(x[::step], table.index[::step].strftime(pattern))
    for ax in (top, bottom):
        ax.tick_params(length=0, labelcolor=MUTED, labelsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(RULE)
    top.spines["bottom"].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Track opinion in a CSV of dated comments.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--every", choices=PERIODS, default="week")
    parser.add_argument("--model", choices=MODELS, default=default_model())
    parser.add_argument("--date-column", default="date")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--date-format", default="ISO8601", help='for example "%%d/%%m/%%Y"')
    parser.add_argument("--output", type=Path, default=Path("output"))
    options = parser.parse_args()

    comments = read_comments(
        options.csv, options.date_column, options.text_column, options.date_format
    )
    if comments.empty:
        raise SystemExit(f"{options.csv} has no comments.")
    print(f"Labelling {len(comments)} comments with the {options.model} model")
    labels = load_classifier(options.model)(comments[options.text_column])
    table = trend(comments[options.date_column], labels, options.every)

    options.output.mkdir(parents=True, exist_ok=True)
    comments.assign(label=labels).to_csv(
        options.output / "labelled.csv", index=False, encoding="utf-8-sig"
    )
    table.round(3).to_csv(options.output / "trend.csv")
    draw_trend(table, options.every, options.output / "trend.png")
    print(table[["comments", *LABELS, "polarity"]].round(2).to_string())
    print(f"Wrote labelled.csv, trend.csv and trend.png to {options.output}")


if __name__ == "__main__":
    main()
