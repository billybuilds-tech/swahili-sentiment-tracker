"""Label new comments with a trained model."""

import re
from collections.abc import Callable, Iterable

from swahili_sentiment.baseline import make_model
from swahili_sentiment.data import ROOT, build, download, load_raw

MODEL_DIR = ROOT / "models" / "afroxlmr"
MODELS = ("afroxlmr", "baseline")

LINKS_AND_NAMES = re.compile(r"https?://\S+|www\.\S+|@\w+")
APOSTROPHES = re.compile(r"['\u2018\u2019`]")
SYMBOLS = re.compile(r"[\W_]+")


def plain_text(text: str) -> str:
    """Make a comment look like the training tweets, which have no links, names or symbols.

    Apostrophes join the letters around them ("ng'ombe" becomes "ngombe"). Everything else,
    emoji included, becomes a space.
    """
    text = LINKS_AND_NAMES.sub(" ", text)
    text = APOSTROPHES.sub("", text)
    return SYMBOLS.sub(" ", text).strip()


def default_model() -> str:
    """AfroXLMR when its weights are on this machine, otherwise the baseline."""
    return "afroxlmr" if MODEL_DIR.exists() else "baseline"


def load_classifier(name: str) -> Callable[[Iterable[str]], list[str]]:
    """Return a function that takes raw comments and gives one label for each."""
    if name == "baseline":
        download()
        data, _ = build(load_raw())
        train = data[data["split"] == "train"]
        model = make_model().fit(train["text"], train["label"])
        return lambda texts: model.predict([plain_text(text) for text in texts]).tolist()

    if not MODEL_DIR.exists():
        raise SystemExit(
            f"No AfroXLMR weights in {MODEL_DIR}. Train them with notebooks/train_afroxlmr.ipynb, "
            "or use --model baseline."
        )
    # Imported here because the baseline has to work without PyTorch.
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from swahili_sentiment.transformer import predict

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, dtype=torch.float32)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    return lambda texts: predict(model, tokenizer, [plain_text(text) for text in texts])
