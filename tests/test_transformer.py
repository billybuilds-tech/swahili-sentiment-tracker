import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from swahili_sentiment import transformer  # noqa: E402
from swahili_sentiment.transformer import fit, predict  # noqa: E402

TWEETS = pd.DataFrame(
    [("mbovu kabisa", "negative"), ("kesho mkutano", "neutral"), ("nzuri sana", "positive")] * 8,
    columns=["text", "label"],
)


def letter_tokenizer(texts, **_):
    """Stands in for the real tokenizer, which would need a download. One token per letter."""
    rows = [torch.tensor([ord(letter) % 60 + 2 for letter in text]) for text in texts]
    ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=1)
    return {"input_ids": ids, "attention_mask": (ids != 1).long()}


@pytest.fixture
def tiny_model():
    transformers.set_seed(0)
    return transformers.XLMRobertaForSequenceClassification(
        transformers.XLMRobertaConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            num_labels=3,
            hidden_dropout_prob=0,
            attention_probs_dropout_prob=0,
        )
    )


def test_fit_learns_the_labels_and_predict_names_them(tiny_model):
    history = fit(
        tiny_model, letter_tokenizer, TWEETS, TWEETS, learning_rate=5e-3, epochs=30, batch_size=8
    )
    assert len(history) == 30
    assert predict(tiny_model, letter_tokenizer, TWEETS["text"][:3]) == TWEETS["label"][:3].tolist()


def test_fit_goes_back_to_the_best_epoch(tiny_model, monkeypatch):
    weights, results = [], iter([0.2, 0.9, 0.5])

    def fake_scores(truth, guess):
        weights.append(tiny_model.classifier.out_proj.weight.detach().clone())
        return {"macro_f1": next(results)}

    monkeypatch.setattr("swahili_sentiment.transformer.scores", fake_scores)
    history = fit(tiny_model, letter_tokenizer, TWEETS, TWEETS, learning_rate=1e-3, epochs=3)
    assert history == [0.2, 0.9, 0.5]
    final = tiny_model.classifier.out_proj.weight
    assert torch.equal(final, weights[1])
    assert not torch.equal(final, weights[2])


def test_predict_handles_more_texts_than_one_batch(tiny_model):
    assert len(predict(tiny_model, letter_tokenizer, TWEETS["text"], batch_size=5)) == len(TWEETS)


def test_main_skips_finished_runs_and_passes_on_the_score_to_beat(monkeypatch):
    name = transformer.PRETRAINED["base"].name
    saved = [{"model": name, "seed": 0, "dev_macro_f1_by_epoch": [0.4, 0.6, 0.5]}]
    calls = []

    def fake_training(size, seed, data, epochs, batch_size, to_beat):
        calls.append((size, seed, to_beat))
        return {"model": name, "seed": seed, "dev_macro_f1_by_epoch": [0.7]}

    monkeypatch.setattr("sys.argv", ["transformer", "--size", "base", "--seeds", "3"])
    monkeypatch.setattr(transformer, "download", lambda: None)
    monkeypatch.setattr(transformer, "load_raw", lambda: None)
    monkeypatch.setattr(transformer, "build", lambda raw: (TWEETS, {}))
    monkeypatch.setattr(transformer, "load_runs", lambda: list(saved))
    monkeypatch.setattr(transformer, "save_runs", lambda runs: saved.__setitem__(slice(None), runs))
    monkeypatch.setattr(transformer, "train_once", fake_training)
    transformer.main()
    assert calls == [("base", 1, 0.6), ("base", 2, 0.7)]
    assert [run["seed"] for run in saved] == [0, 1, 2]
