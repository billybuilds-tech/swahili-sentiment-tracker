import io

import pandas as pd
import pytest

from swahili_sentiment import data
from swahili_sentiment.data import build, clean_text, match_key


def table(*rows):
    return pd.DataFrame(rows, columns=["split", "text", "label"])


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("   Habari  ya   leo ", "Habari ya leo"),
        ("Soma zaidi gtgt", "Soma zaidi"),
        ("Simba amp Yanga", "Simba Yanga"),
        ("Angalia video hii http", "Angalia video hii"),
        ("Nzuri Sana", "Nzuri Sana"),
    ],
)
def test_clean_text_removes_leftovers(raw, expected):
    assert clean_text(raw) == expected


def test_clean_text_keeps_words_that_contain_the_leftovers():
    assert clean_text("Kampuni ya campltd na httpd") == "Kampuni ya campltd na httpd"


def test_match_key_ignores_case_and_spacing():
    assert match_key("Hongereni  SANA") == match_key("hongereni sana")


def test_training_tweet_found_in_test_is_removed_from_train_only():
    clean, removed = build(
        table(
            ("train", "Ishi na watu", "neutral"),
            ("train", "Habari njema", "positive"),
            ("test", "ishi na watu", "positive"),
        )
    )
    assert clean["split"].tolist() == ["train", "test"]
    assert clean["text"].tolist() == ["Habari njema", "ishi na watu"]
    assert removed["also in dev or test"] == 1


def test_training_tweet_with_two_labels_is_dropped_completely():
    clean, removed = build(
        table(
            ("train", "Upo eneo gani", "neutral"),
            ("train", "upo eneo gani", "positive"),
            ("train", "Huduma mbovu", "negative"),
        )
    )
    assert clean["text"].tolist() == ["Huduma mbovu"]
    assert removed["same tweet, different labels"] == 2


def test_repeated_training_tweet_is_kept_once():
    clean, removed = build(
        table(("train", "Pole sana", "neutral"), ("train", "Pole sana", "neutral"))
    )
    assert len(clean) == 1
    assert removed["repeated with the same label"] == 1


def test_dev_and_test_keep_every_tweet():
    rows = table(
        ("dev", "Sawa", "neutral"), ("dev", "Sawa", "positive"), ("test", "Sawa", "neutral")
    )
    clean, removed = build(rows)
    assert len(clean) == 3
    assert sum(removed.values()) == 0


def test_download_rejects_a_changed_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        data.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"tweet\tlabel\n")
    )
    with pytest.raises(ValueError, match="checksum"):
        data.download(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_load_raw_rejects_an_unknown_label(tmp_path):
    for split in data.SPLITS:
        (tmp_path / f"{split}.tsv").write_text("tweet\tlabel\nHabari\tmixed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mixed"):
        data.load_raw(tmp_path)


def test_load_raw_keeps_quotes_and_the_word_null(tmp_path):
    content = 'tweet\tlabel\n"Sawa tu\tneutral\nnull\tneutral\n'
    for split in data.SPLITS:
        (tmp_path / f"{split}.tsv").write_text(content, encoding="utf-8")
    raw = data.load_raw(tmp_path)
    assert raw["text"].tolist()[:2] == ['"Sawa tu', "null"]
