import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from tokenizers import Tokenizer, models, pre_tokenizers, processors  # noqa: E402

from swahili_sentiment import LABELS  # noqa: E402
from swahili_sentiment.web_model import (  # noqa: E402
    compress,
    export_onnx,
    onnx_labels,
    pieces_to_keep,
    trim_model,
    trim_tokenizer,
)

SPECIAL = ["<s>", "<pad>", "</s>", "<unk>"]
WORDS = ["▁bonjour", "▁huduma", "▁mbovu", "▁nzuri"]
LETTERS = sorted(set("▁bonjourhudumambovunzuri"))


@pytest.fixture
def tokenizer():
    """A small tokenizer of the same kind as AfroXLMR's: whole words, then single letters."""
    vocab = [(token, 0.0) for token in SPECIAL]
    vocab += [(word, -1.0) for word in WORDS] + [(letter, -5.0) for letter in LETTERS]
    tokenizer = Tokenizer(models.Unigram(vocab, unk_id=3))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizer.add_special_tokens(SPECIAL)
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    return tokenizer


@pytest.fixture
def keep(tokenizer):
    """Every piece except the French word."""
    return [i for i in range(tokenizer.get_vocab_size()) if tokenizer.id_to_token(i) != WORDS[0]]


def trimmed(tokenizer, keep):
    return Tokenizer.from_str(json.dumps(trim_tokenizer(json.loads(tokenizer.to_str()), keep)))


def test_pieces_to_keep_drops_rare_ones_but_not_those_in_the_training_tweets(tokenizer):
    tokenizer.no_padding()
    keep = pieces_to_keep(tokenizer, ["huduma"] * 3 + ["bonjour"] * 2, always=["nzuri"])
    assert [tokenizer.id_to_token(piece) for piece in keep] == [*SPECIAL, "▁huduma", "▁nzuri"]


def test_trimmed_tokenizer_spells_a_lost_word_with_shorter_pieces(tokenizer, keep):
    small = trimmed(tokenizer, keep)
    assert small.get_vocab_size() == len(keep)
    assert small.encode("huduma mbovu").tokens == ["<s>", "▁huduma", "▁mbovu", "</s>"]
    assert small.encode("bonjour").tokens == ["<s>", "▁", *"bonjour", "</s>"]


def test_trimmed_exported_and_compressed_model_gives_the_same_labels(tokenizer, keep, tmp_path):
    transformers.set_seed(0)
    model = transformers.XLMRobertaForSequenceClassification(
        transformers.XLMRobertaConfig(
            vocab_size=tokenizer.get_vocab_size(),
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            num_labels=3,
            initializer_range=0.5,
        )
    ).eval()
    texts = ["huduma mbovu", "nzuri", "huduma nzuri nzuri", "mbovu mbovu huduma nzuri"]
    with torch.no_grad():
        before = [model(torch.tensor([tokenizer.encode(text).ids])).logits[0] for text in texts]

    trim_model(model, keep)
    small = trimmed(tokenizer, keep)
    with torch.no_grad():
        after = [model(torch.tensor([small.encode(text).ids])).logits[0] for text in texts]
    assert model.config.vocab_size == len(keep)
    assert all(torch.equal(old, new) for old, new in zip(before, after, strict=True))

    export_onnx(model, tmp_path / "model.onnx")
    expected = [LABELS[logits.argmax()] for logits in before]
    assert len(set(expected)) > 1
    assert onnx_labels(tmp_path / "model.onnx", small, texts) == expected
    compress(tmp_path / "model.onnx", tmp_path / "small.onnx")
    assert onnx_labels(tmp_path / "small.onnx", small, texts) == expected
