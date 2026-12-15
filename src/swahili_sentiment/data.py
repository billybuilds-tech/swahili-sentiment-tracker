"""Download the Swahili part of AfriSenti and turn it into clean train, dev and test files.

Run with: python -m swahili_sentiment.data
"""

import csv
import hashlib
import re
import urllib.request
from pathlib import Path

import pandas as pd

from swahili_sentiment import LABELS

# Pinned to one commit, and checked by hash, so everyone trains on the same tweets.
COMMIT = "5aec3cfcf87b59f885e98641f72e52182776429d"
BASE_URL = (
    f"https://raw.githubusercontent.com/afrisenti-semeval/afrisent-semeval-2023/{COMMIT}/data/swa"
)
SHA256 = {
    "train": "d0cd654eeb84dae25e3fe8521ac88a1004cdd625e0fe90e7ab9a039a6655e431",
    "dev": "ef91098b77b5137e093fb78d7a0cc3bd4c561ba1f87dc86fdccbc16b4807f2af",
    "test": "1720b2a4dedce37e64b5820420a5de78caf66eaf2102f9cf276faba3a8261eb1",
}
SPLITS = tuple(SHA256)

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# The dataset had its punctuation removed, which turned "&gt;&gt;" into "gtgt".
HTML_LEFTOVERS = re.compile(r"\b(?:gt|lt|amp)+\b")
# Links were cut off, leaving a bare "http" at the end of the tweet.
CUT_LINK = re.compile(r"\s*\bhttps?\s*$")


def download(raw_dir: Path = RAW_DIR) -> None:
    """Fetch the three raw files, skipping any that are already there and intact."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for split, expected in SHA256.items():
        path = raw_dir / f"{split}.tsv"
        if path.exists() and _sha256(path.read_bytes()) == expected:
            continue
        with urllib.request.urlopen(f"{BASE_URL}/{split}.tsv", timeout=60) as response:
            content = response.read()
        if _sha256(content) != expected:
            raise ValueError(f"{split}.tsv does not match the expected checksum")
        path.write_bytes(content)


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Read the raw files into one table with the columns split, text and label."""
    frames = []
    for split in SPLITS:
        # Tweets can contain stray quotes, so quotes are read as ordinary characters.
        frame = pd.read_csv(
            raw_dir / f"{split}.tsv", sep="\t", quoting=csv.QUOTE_NONE, keep_default_na=False
        )
        frame = frame.rename(columns={"tweet": "text"})
        frame.insert(0, "split", split)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["label"] = data["label"].str.strip()
    unknown = set(data["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Unexpected labels: {sorted(unknown)}")
    return data


def clean_text(text: str) -> str:
    """Remove leftovers from the original scraping. The words themselves are not changed."""
    text = HTML_LEFTOVERS.sub(" ", text)
    text = CUT_LINK.sub("", text)
    return " ".join(text.split())


def match_key(text: str) -> str:
    """Form used to decide whether two tweets are the same: lowercase, letters and digits only."""
    return " ".join(re.findall(r"\w+", text.lower()))


def build(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean the text and remove repeated tweets from the training split.

    Dev and test keep every tweet so that scores stay comparable with published results.
    Returns the clean table and a count of the training rows removed for each reason.
    """
    data = raw.assign(text=raw["text"].map(clean_text))
    key = data["text"].map(match_key)
    in_train = data["split"] == "train"

    # A tweet that is also in dev or test would let the model memorise the answer.
    leaked = in_train & key.isin(key[~in_train])

    # The same tweet with two different labels teaches nothing, so every copy goes.
    candidates = in_train & ~leaked
    labels_per_key = data[candidates].groupby(key[candidates])["label"].nunique()
    conflicting = candidates & key.isin(labels_per_key[labels_per_key > 1].index)

    candidates &= ~conflicting
    repeated = pd.Series(False, index=data.index)
    repeated[candidates] = key[candidates].duplicated()

    removed = {
        "also in dev or test": int(leaked.sum()),
        "same tweet, different labels": int(conflicting.sum()),
        "repeated with the same label": int(repeated.sum()),
    }
    return data[~(leaked | conflicting | repeated)].reset_index(drop=True), removed


def load(processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Read the clean files written by main()."""
    frames = [
        pd.read_csv(processed_dir / f"{split}.csv", keep_default_na=False).assign(split=split)
        for split in SPLITS
    ]
    return pd.concat(frames, ignore_index=True)[["split", "text", "label"]]


def main() -> None:
    download()
    data, removed = build(load_raw())
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        rows = data.loc[data["split"] == split, ["text", "label"]]
        rows.to_csv(PROCESSED_DIR / f"{split}.csv", index=False, encoding="utf-8")
        print(f"{split:5} {len(rows):5} tweets")
    for reason, count in removed.items():
        print(f"removed from train, {reason}: {count}")


if __name__ == "__main__":
    main()
