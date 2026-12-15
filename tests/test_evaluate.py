import pandas as pd
import pytest

from swahili_sentiment import LABELS
from swahili_sentiment.evaluate import (
    confusion,
    draw_confusion,
    macro_f1_interval,
    per_label,
    scores,
)

TRUTH = ["negative", "neutral", "neutral", "neutral", "positive"]
GUESS = ["neutral", "neutral", "neutral", "positive", "positive"]


def test_scores_match_values_worked_out_by_hand():
    # F1: negative 0, neutral 2/3 (precision 2/3, recall 2/3), positive 2/3 (precision 1/2).
    result = scores(TRUTH, GUESS)
    assert result["accuracy"] == pytest.approx(3 / 5)
    assert result["macro_f1"] == pytest.approx((0 + 2 / 3 + 2 / 3) / 3)
    assert result["weighted_f1"] == pytest.approx((0 * 1 + 2 / 3 * 3 + 2 / 3 * 1) / 5)


def test_macro_f1_counts_a_label_that_never_appears():
    assert scores(["neutral"], ["neutral"])["macro_f1"] == pytest.approx(1 / 3)


def test_confusion_has_true_labels_in_rows():
    table = confusion(TRUTH, GUESS)
    assert tuple(table.index) == tuple(table.columns) == LABELS
    assert table.loc["negative", "neutral"] == 1
    assert table.loc["neutral", "negative"] == 0
    assert table.to_numpy().sum() == len(TRUTH)


def test_per_label_counts_tweets_by_true_label():
    table = per_label(TRUTH, GUESS)
    assert table["tweets"].tolist() == [1, 3, 1]
    assert table.loc["positive", "precision"] == pytest.approx(0.5)
    assert table.loc["positive", "recall"] == pytest.approx(1.0)


def test_interval_surrounds_the_score_and_repeats_with_the_same_seed():
    truth, guess = TRUTH * 20, GUESS * 20
    low, high = macro_f1_interval(truth, guess, rounds=200)
    assert low < scores(truth, guess)["macro_f1"] < high
    assert (low, high) == macro_f1_interval(pd.Series(truth), guess, rounds=200)


def test_draw_confusion_handles_a_label_without_tweets(tmp_path):
    path = tmp_path / "figures" / "confusion.png"
    draw_confusion(confusion(["neutral"], ["positive"]), "Title", path)
    assert path.stat().st_size > 0
