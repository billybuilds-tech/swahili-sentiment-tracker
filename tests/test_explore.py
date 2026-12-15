import pandas as pd
import pytest

from swahili_sentiment.explore import (
    always_neutral,
    label_clashes,
    near_copies,
    typical_words,
)


def test_always_neutral_has_good_accuracy_and_poor_macro_f1():
    labels = ["neutral"] * 6 + ["positive"] * 3 + ["negative"]
    data = pd.DataFrame({"split": "dev", "text": "x", "label": labels})
    accuracy, macro_f1 = always_neutral(data)
    assert accuracy == pytest.approx(0.6)
    # F1 for neutral is 0.75, the other two labels score zero.
    assert macro_f1 == pytest.approx(0.25)


def test_typical_words_finds_the_word_that_marks_a_label():
    train = pd.DataFrame(
        {
            "text": ["huduma mbovu"] * 10 + ["huduma nzuri"] * 10,
            "label": ["negative"] * 10 + ["positive"] * 10,
        }
    )
    assert typical_words(train, "negative", top=1)["word"].item() == "mbovu"
    assert typical_words(train, "positive", top=1)["word"].item() == "nzuri"


def test_near_copies_counts_only_close_matches():
    data = pd.DataFrame(
        [
            ("train", "habari pole sana kwa changamoto tunaomba namba yako"),
            ("train", "leo ni siku ya mpira uwanja wa taifa"),
            ("dev", "habari pole sana kwa changamoto tunaomba namba yako dm"),
            ("dev", "bei ya mafuta imepanda tena"),
        ],
        columns=["split", "text"],
    )
    assert near_copies(data, "dev") == 1


def test_label_clashes_counts_close_pairs_and_those_that_disagree():
    data = pd.DataFrame(
        [
            ("habari tunaomba namba yako kwa msaada zaidi", "neutral"),
            ("habari tunaomba namba yako kwa msaada zaidi ka", "positive"),
            ("leo ni siku ya mpira uwanja wa taifa", "neutral"),
            ("leo ni siku ya mpira uwanja wa taifa dar", "neutral"),
        ],
        columns=["text", "label"],
    )
    assert label_clashes(data) == (2, 1)
