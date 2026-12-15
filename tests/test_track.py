import pandas as pd
import pytest

from swahili_sentiment import track
from swahili_sentiment.track import polarity, read_comments, trend


def counts(negative, neutral, positive):
    return pd.DataFrame({"negative": [negative], "neutral": [neutral], "positive": [positive]})


def write(tmp_path, content):
    path = tmp_path / "comments.csv"
    path.write_text(content, encoding="utf-8")
    return path


def test_polarity_is_positive_share_minus_negative_share():
    result = polarity(counts(2, 3, 5)).iloc[0]
    assert result["polarity"] == pytest.approx(0.3)
    assert -1 <= result["low"] < 0.3 < result["high"] <= 1


def test_interval_is_wide_for_few_comments_and_narrow_for_many():
    few, many = (polarity(counts(0, size, 0)).iloc[0] for size in (2, 200))
    assert few["high"] - few["low"] > 1
    assert 0 < many["high"] - many["low"] < 0.1


def test_trend_groups_by_week_and_keeps_empty_weeks():
    # 7 September 2026 is a Monday. Nothing was posted in the week of the 14th.
    dates = pd.Series(pd.to_datetime(["2026-09-07", "2026-09-13", "2026-09-21"]))
    table = trend(dates, ["positive", "negative", "positive"])
    assert table.index.strftime("%Y-%m-%d").tolist() == ["2026-09-07", "2026-09-14", "2026-09-21"]
    assert table["comments"].tolist() == [2, 0, 1]
    assert table["polarity"].iloc[0] == 0
    assert pd.isna(table["polarity"].iloc[1])
    assert table["polarity"].iloc[2] == 1


def test_read_comments_drops_empty_text_and_accepts_other_columns(tmp_path):
    path = write(tmp_path, "siku,maoni,tawi\n2026-01-05,Safi sana,Mwanza\n2026-01-06,  ,Arusha\n")
    comments = read_comments(path, "siku", "maoni")
    assert comments["maoni"].tolist() == ["Safi sana"]
    assert comments["tawi"].tolist() == ["Mwanza"]


def test_read_comments_never_guesses_day_and_month(tmp_path):
    path = write(tmp_path, "date,text\n03/04/2026,Sawa\n")
    with pytest.raises(SystemExit, match="--date-format"):
        read_comments(path)
    comments = read_comments(path, date_format="%d/%m/%Y")
    assert comments["date"].iloc[0] == pd.Timestamp("2026-04-03")


def test_read_comments_names_the_missing_column(tmp_path):
    with pytest.raises(SystemExit, match="no column called text. It has: date, comment"):
        read_comments(write(tmp_path, "date,comment\n2026-01-05,Sawa\n"))


def test_main_writes_the_labels_the_trend_and_the_chart(tmp_path, monkeypatch):
    path = write(tmp_path, "date,text\n2026-01-05,Nzuri\n2026-01-06,Mbovu\n2026-02-20,Nzuri\n")
    answers = {"Nzuri": "positive", "Mbovu": "negative"}
    monkeypatch.setattr(track, "load_classifier", lambda name: lambda texts: texts.map(answers))
    output = tmp_path / "out"
    arguments = ["track", str(path), "--every", "month", "--output", str(output)]
    monkeypatch.setattr("sys.argv", arguments)
    track.main()
    labelled = pd.read_csv(output / "labelled.csv", encoding="utf-8-sig")
    assert labelled["label"].tolist() == ["positive", "negative", "positive"]
    assert pd.read_csv(output / "trend.csv")["polarity"].tolist() == [0, 1]
    assert (output / "trend.png").stat().st_size > 0
