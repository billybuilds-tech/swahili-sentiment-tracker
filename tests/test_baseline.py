import pandas as pd
import pytest

from swahili_sentiment.baseline import compare, make_model

TWEETS = pd.DataFrame(
    [
        ("huduma mbovu sana", "negative"),
        ("mtandao mbovu leo", "negative"),
        ("huduma nzuri sana", "positive"),
        ("mtandao nzuri leo", "positive"),
        ("mkutano ni kesho", "neutral"),
        ("mkutano ni jumatatu", "neutral"),
    ]
    * 4,
    columns=["text", "label"],
)


@pytest.mark.parametrize("features", [("words",), ("letters",), ("words", "letters")])
def test_model_learns_words_that_mark_a_label(features):
    model = make_model(features, alpha=0.1).fit(TWEETS["text"], TWEETS["label"])
    answers = model.predict(["chakula kibaya na mbovu", "chakula nzuri"])
    assert answers.tolist() == ["negative", "positive"]


def test_letters_match_a_word_form_that_was_never_seen():
    train = pd.DataFrame(
        [("hawajanisaidia", "negative"), ("wamenifurahisha", "positive")] * 3,
        columns=["text", "label"],
    )
    tweet = ["hamjanisaidia"]
    words = make_model(("words",)).fit(train["text"], train["label"])
    letters = make_model(("letters",)).fit(train["text"], train["label"])
    assert words.named_steps["tfidf"].transform(tweet).nnz == 0
    assert letters.predict(tweet).tolist() == ["negative"]


def test_class_weights_help_the_rare_label():
    train = pd.DataFrame(
        [("huduma leo", "neutral")] * 12 + [("huduma mbovu", "negative")] * 2,
        columns=["text", "label"],
    )
    chance = {}
    for balanced in (True, False):
        model = make_model(balanced=balanced).fit(train["text"], train["label"])
        column = model.classes_.tolist().index("negative")
        chance[balanced] = model.predict_proba(["huduma mbovu"])[0, column]
    assert chance[True] > chance[False]


def test_compare_tries_every_setup_and_puts_the_best_first():
    table = compare(TWEETS, alphas=(1,), splits=2, repeats=1)
    assert len(table) == 6
    assert table["macro_f1"].is_monotonic_decreasing
