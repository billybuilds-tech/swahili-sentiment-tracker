"""Fine-tune AfroXLMR on the Swahili tweets and save its answers for dev and test.

Needs a GPU. notebooks/train_afroxlmr.ipynb runs it on Google Colab.

Run with: python -m swahili_sentiment.transformer --size base
"""

import argparse
import math
import time
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

from swahili_sentiment import LABELS
from swahili_sentiment.classify import MODEL_DIR
from swahili_sentiment.compare import load_runs, save_runs
from swahili_sentiment.data import build, download, load_raw
from swahili_sentiment.evaluate import scores


class Pretrained(NamedTuple):
    name: str
    revision: str
    learning_rate: float


# Learning rates follow the AfriSenti paper: 2e-5 for smaller models and 1e-5 for large ones.
PRETRAINED = {
    "base": Pretrained("Davlan/afro-xlmr-base", "25f27299c247a6b73a767bd82d12444138b19337", 2e-5),
    "large": Pretrained("Davlan/afro-xlmr-large", "7036fa1ed38d3418a122d3c7e00d5c748ed29f08", 1e-5),
}
MAX_TOKENS = 128


def predict(model, tokenizer, texts, batch_size: int = 64) -> list[str]:
    """The model's label for each text."""
    model.eval()
    texts = list(texts)
    answers = []
    for start in range(0, len(texts), batch_size):
        batch = _encode(tokenizer, texts[start : start + batch_size], model.device)
        with torch.no_grad(), _mixed_precision(model.device):
            answers += model(**batch).logits.argmax(dim=1).tolist()
    return [LABELS[answer] for answer in answers]


def fit(model, tokenizer, train, dev, learning_rate, epochs=10, batch_size=32, seed=0) -> list:
    """Train the model in place and leave it at its best epoch, judged by macro F1 on dev.

    Returns the dev macro F1 after each epoch.
    """
    texts = train["text"].tolist()
    labels = torch.tensor([LABELS.index(label) for label in train["label"]])
    # The same class weights as the baseline, so the two models differ only in how they read text.
    weights = compute_class_weight("balanced", classes=np.array(LABELS), y=train["label"])
    loss_function = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=model.device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    steps = epochs * math.ceil(len(texts) / batch_size)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    scaler = torch.amp.GradScaler(enabled=model.device.type == "cuda")
    order = torch.Generator().manual_seed(seed)

    history, best = [], None
    for epoch in range(epochs):
        model.train()
        for rows in torch.randperm(len(texts), generator=order).split(batch_size):
            batch = _encode(tokenizer, [texts[row] for row in rows], model.device)
            with _mixed_precision(model.device):
                logits = model(**batch).logits
            loss = loss_function(logits.float(), labels[rows].to(model.device))
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
        history.append(scores(dev["label"], predict(model, tokenizer, dev["text"]))["macro_f1"])
        print(f"  epoch {epoch + 1}: dev macro F1 {history[-1]:.3f}", flush=True)
        if history[-1] == max(history):
            best = {key: value.cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best)
    return history


def _encode(tokenizer, texts: list[str], device) -> dict[str, torch.Tensor]:
    batch = tokenizer(
        texts, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
    )
    return {name: values.to(device) for name, values in batch.items()}


def _mixed_precision(device):
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


def train_once(
    size: str, seed: int, data: pd.DataFrame, epochs: int, batch_size: int, to_beat: float
):
    """Fine-tune one model with one seed and return its record for the runs file.

    The weights go to MODEL_DIR only if their dev macro F1 is above to_beat.
    """
    pretrained = PRETRAINED[size]
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(pretrained.name, revision=pretrained.revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        pretrained.name,
        revision=pretrained.revision,
        dtype=torch.float32,
        id2label=dict(enumerate(LABELS)),
        label2id={label: number for number, label in enumerate(LABELS)},
    ).to(device)
    split = {name: rows for name, rows in data.groupby("split")}
    start = time.perf_counter()
    history = fit(
        model,
        tokenizer,
        split["train"],
        split["dev"],
        pretrained.learning_rate,
        epochs,
        batch_size,
        seed,
    )
    record = {
        "model": pretrained.name,
        "seed": seed,
        "device": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "minutes": round((time.perf_counter() - start) / 60, 1),
        "dev_macro_f1_by_epoch": [round(value, 4) for value in history],
        "dev": predict(model, tokenizer, split["dev"]["text"]),
        "test": predict(model, tokenizer, split["test"]["text"]),
    }
    if max(history) > to_beat:
        model.save_pretrained(MODEL_DIR)
        tokenizer.save_pretrained(MODEL_DIR)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune AfroXLMR on the Swahili tweets.")
    parser.add_argument("--size", choices=PRETRAINED, default="base")
    parser.add_argument("--seeds", type=int, default=3, help="how many times to repeat training")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    options = parser.parse_args()

    download()
    data, _ = build(load_raw())
    for seed in range(options.seeds):
        runs = load_runs()
        name = PRETRAINED[options.size].name
        # Colab can disconnect at any time, so each run is saved and never repeated.
        if any(run["model"] == name and run["seed"] == seed for run in runs):
            print(f"{name}, seed {seed}: already done")
            continue
        print(f"{name}, seed {seed}", flush=True)
        best_so_far = max((max(run["dev_macro_f1_by_epoch"]) for run in runs), default=0)
        runs.append(
            train_once(options.size, seed, data, options.epochs, options.batch_size, best_so_far)
        )
        save_runs(runs)


if __name__ == "__main__":
    main()
