import pytest

from swahili_sentiment.check_tracking import simulate, summarise

TRUTH = ["negative", "neutral", "positive"] * 20


def test_a_perfect_model_tracks_perfectly():
    result = summarise(simulate(TRUTH, TRUTH, size=50, periods=100))
    assert result["direction"] == 1
    assert result["size_shown"] == pytest.approx(1)
    assert result["error"] == pytest.approx(0)


def test_a_model_that_always_answers_neutral_shows_no_change():
    result = summarise(simulate(TRUTH, ["neutral"] * len(TRUTH), size=50, periods=100))
    assert result["direction"] == 0
    assert result["size_shown"] == pytest.approx(0)


def test_a_model_with_swapped_labels_moves_the_wrong_way():
    swap = {"negative": "positive", "neutral": "neutral", "positive": "negative"}
    result = summarise(simulate(TRUTH, [swap[label] for label in TRUTH], size=50, periods=100))
    assert result["direction"] == 0
    assert result["size_shown"] == pytest.approx(-1)
