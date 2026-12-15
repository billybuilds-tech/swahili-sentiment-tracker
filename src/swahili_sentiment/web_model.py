"""Shrink the fine-tuned model so that it can run inside a web browser.

AfroXLMR knows about 250,000 word pieces from many languages. Keeping only the pieces that Swahili
text uses, and storing the weights in 8 bits, makes the file about nine times smaller.

Run with: python -m swahili_sentiment.web_model
"""

import copy
import json
import urllib.request
from collections import Counter
from pathlib import Path

import onnx
import onnxruntime
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from tokenizers import Tokenizer
from transformers import AutoModelForSequenceClassification

from swahili_sentiment import LABELS
from swahili_sentiment.classify import MODEL_DIR, plain_text
from swahili_sentiment.data import RAW_DIR, ROOT, build, download, load_raw
from swahili_sentiment.evaluate import scores
from swahili_sentiment.transformer import MAX_TOKENS

WEB_DIR = ROOT / "models" / "web"
WIKIPEDIA = (
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/"
    "b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.sw/train-00000-of-00001.parquet"
)
# Seen fewer times than this in Swahili Wikipedia, a piece is usually a foreign name.
MIN_COUNT = 3


def pieces_to_keep(tokenizer: Tokenizer, corpus: list[str], always: list[str]) -> list[int]:
    """Ids of the special tokens, the pieces common in the corpus and all pieces in `always`."""
    counts = Counter()
    for start in range(0, len(corpus), 20_000):
        for encoding in tokenizer.encode_batch(corpus[start : start + 20_000]):
            counts.update(encoding.ids)
    keep = {piece for piece, count in counts.items() if count >= MIN_COUNT}
    keep.update(piece for encoding in tokenizer.encode_batch(always) for piece in encoding.ids)
    keep.update(tokenizer.get_added_tokens_decoder())
    return sorted(keep)


def trim_tokenizer(spec: dict, keep: list[int]) -> dict:
    """Tokenizer file with only the pieces in `keep`, renumbered from zero in the same order.

    A word that loses its piece is spelled with shorter ones that are still there.
    """
    spec = copy.deepcopy(spec)
    new_id = {old: new for new, old in enumerate(keep)}
    spec["model"]["vocab"] = [spec["model"]["vocab"][old] for old in keep]
    spec["model"]["unk_id"] = new_id[spec["model"]["unk_id"]]
    for token in spec["added_tokens"]:
        token["id"] = new_id[token["id"]]
    for token in spec["post_processor"]["special_tokens"].values():
        token["ids"] = [new_id[old] for old in token["ids"]]
    spec["padding"]["pad_id"] = new_id[spec["padding"]["pad_id"]]
    return spec


def trim_model(model, keep: list[int]) -> None:
    """Drop the word vectors of every piece that is not in `keep`."""
    old = model.get_input_embeddings()
    new = torch.nn.Embedding(len(keep), old.embedding_dim, padding_idx=old.padding_idx)
    new.weight.data = old.weight.data[keep].clone()
    model.set_input_embeddings(new)
    model.config.vocab_size = len(keep)


def export_onnx(model, path: Path) -> None:
    """Write the model in the format that browsers run."""
    # Two separate tensors: the exporter merges inputs that share one, and then ignores the words.
    ids, mask = (torch.ones((2, 8), dtype=torch.long) for _ in range(2))
    batch, length = torch.export.Dim("batch"), torch.export.Dim("length", max=MAX_TOKENS)
    torch.onnx.export(
        model,
        kwargs={"input_ids": ids, "attention_mask": mask},
        f=path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_shapes={
            "input_ids": {0: batch, 1: length},
            "attention_mask": {0: batch, 1: length},
        },
        dynamo=True,
        external_data=False,
    )


def compress(full: Path, small: Path) -> None:
    """Store every weight in 8 bits, with a separate scale for each block of 32.

    Compared with the 32-bit model on the dev tweets, this keeps 99% of the labels. One scale for a
    whole layer is faster but keeps only 84%.
    """
    quantize_dynamic(full, small, weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])
    layers = MatMulNBitsQuantizer(
        onnx.load(small), bits=8, block_size=32, is_symmetric=True, accuracy_level=4
    )
    layers.process()
    layers.model.save_model_to_file(str(small), False)


def onnx_labels(path: Path, tokenizer: Tokenizer, texts) -> list[str]:
    """The exported model's label for each text, one text at a time as in the browser."""
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    answers = []
    for text in texts:
        encoding = tokenizer.encode(text)
        inputs = {"input_ids": [encoding.ids], "attention_mask": [encoding.attention_mask]}
        answers.append(LABELS[session.run(["logits"], inputs)[0].argmax()])
    return answers


def wikipedia_paragraphs() -> list[str]:
    """Paragraphs of Swahili Wikipedia, cleaned in the same way as comments."""
    path = RAW_DIR / "wikipedia_sw.parquet"
    if not path.exists():
        urllib.request.urlretrieve(WIKIPEDIA, path)
    articles = pd.read_parquet(path, columns=["text"])["text"]
    return [plain_text(line) for text in articles for line in text.split("\n") if len(line) > 40]


def main() -> None:
    download()
    data, _ = build(load_raw())
    train, test = (data[data["split"] == split] for split in ("train", "test"))
    (WEB_DIR / "onnx").mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tokenizer.no_padding()
    keep = pieces_to_keep(tokenizer, wikipedia_paragraphs(), train["text"].tolist())
    print(f"Keeping {len(keep):,} of {tokenizer.get_vocab_size():,} word pieces")
    spec = trim_tokenizer(
        json.loads((MODEL_DIR / "tokenizer.json").read_text(encoding="utf-8")), keep
    )
    (WEB_DIR / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    settings = json.loads((MODEL_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))
    settings["model_max_length"] = MAX_TOKENS
    (WEB_DIR / "tokenizer_config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, dtype=torch.float32)
    model.eval()
    trim_model(model, keep)
    model.config.save_pretrained(WEB_DIR)
    full = WEB_DIR / "full.onnx"
    small = WEB_DIR / "onnx" / "model_quantized.onnx"
    export_onnx(model, full)
    compress(full, small)

    trimmed = Tokenizer.from_file(str(WEB_DIR / "tokenizer.json"))
    trimmed.no_padding()
    trimmed.enable_truncation(MAX_TOKENS)
    for name, path in (("32-bit", full), ("8-bit", small)):
        result = scores(test["label"], onnx_labels(path, trimmed, test["text"]))
        size = path.stat().st_size / 1e6
        print(f"{name}: {size:,.0f} MB, test macro F1 {result['macro_f1']:.3f}")
    full.unlink()


if __name__ == "__main__":
    main()
