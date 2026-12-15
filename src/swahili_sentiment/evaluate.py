"""Scores and charts shared by every model in this project."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from swahili_sentiment import LABELS

# Segoe UI comes with Windows. DejaVu Sans comes with matplotlib, so it is always there.
CHART_FONT = "Segoe UI" if "Segoe UI" in font_manager.get_font_names() else "DejaVu Sans"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])


def scores(truth, guess) -> dict[str, float]:
    """Accuracy, macro F1 (the main score) and weighted F1 (the one AfriSenti papers report)."""
    f1 = {
        average: f1_score(truth, guess, labels=LABELS, average=average, zero_division=0)
        for average in ("macro", "weighted")
    }
    return {
        "accuracy": accuracy_score(truth, guess),
        "macro_f1": f1["macro"],
        "weighted_f1": f1["weighted"],
    }


def per_label(truth, guess) -> pd.DataFrame:
    """Precision, recall, F1 and number of tweets for each label."""
    columns = precision_recall_fscore_support(
        truth, guess, labels=LABELS, average=None, zero_division=0
    )
    names = ("precision", "recall", "f1", "tweets")
    return pd.DataFrame(dict(zip(names, columns, strict=True)), index=LABELS)


def confusion(truth, guess) -> pd.DataFrame:
    """Tweet counts with the true label in rows and the model's answer in columns."""
    return pd.DataFrame(confusion_matrix(truth, guess, labels=LABELS), index=LABELS, columns=LABELS)


def macro_f1_interval(truth, guess, rounds: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval: how far macro F1 could move with a different sample of tweets."""
    truth, guess = np.asarray(truth), np.asarray(guess)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(rounds):
        rows = rng.integers(0, len(truth), len(truth))
        samples.append(scores(truth[rows], guess[rows])["macro_f1"])
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)


def draw_confusion(table: pd.DataFrame, title: str, path) -> None:
    """Grid where each row adds up to 100% of the tweets with that true label."""
    plt.rcParams["font.family"] = CHART_FONT
    share = table.div(table.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(5.6, 4.2), dpi=200)
    ax.pcolormesh(share.to_numpy(), cmap=BLUES, vmin=0, vmax=1, edgecolor="white", linewidth=2)
    for row, name in enumerate(table.index):
        for column, answer in enumerate(table.columns):
            value = share.loc[name, answer]
            ax.text(
                column + 0.5,
                row + 0.5,
                f"{value:.0%}\n{table.loc[name, answer]:,} tweets",
                ha="center",
                va="center",
                color="white" if value > 0.66 else "#191919",
            )
    ax.invert_yaxis()
    ax.set_xticks(np.arange(len(table.columns)) + 0.5, table.columns)
    ax.set_yticks(np.arange(len(table.index)) + 0.5, table.index)
    ax.set_xlabel("Model's answer", color="#666666")
    ax.set_ylabel("True label", color="#666666")
    ax.tick_params(length=0, labelcolor="#191919")
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, color="#191919", pad=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
