import pytest

from swahili_sentiment import classify
from swahili_sentiment.classify import default_model, load_classifier, plain_text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Huduma mbovu sana!!! 😡", "Huduma mbovu sana"),
        ("Angalia https://example.com/duka?id=1 sasa", "Angalia sasa"),
        ("@duka_letu asante", "asante"),
        ("Ng'ombe na ng’ombe", "Ngombe na ngombe"),
        ("Bei ni 5,000/=", "Bei ni 5 000"),
        ("nzuri,sana", "nzuri sana"),
        ("🙏🙏", ""),
    ],
)
def test_plain_text_matches_the_form_of_the_training_tweets(raw, expected):
    assert plain_text(raw) == expected


def test_baseline_is_the_default_until_the_weights_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(classify, "MODEL_DIR", tmp_path / "afroxlmr")
    assert default_model() == "baseline"
    with pytest.raises(SystemExit, match="--model baseline"):
        load_classifier("afroxlmr")
    (tmp_path / "afroxlmr").mkdir()
    assert default_model() == "afroxlmr"
