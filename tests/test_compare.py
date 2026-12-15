import pandas as pd
import pytest

from swahili_sentiment.compare import (
    BASELINE,
    load_runs,
    pick_run,
    save_runs,
    score_runs,
    write_report,
)

LABELS = ["negative", "neutral", "positive"]
DATA = pd.DataFrame(
    [
        (split, f"tweet {number}", label)
        for split in ("dev", "test")
        for number, label in enumerate(LABELS)
    ],
    columns=["split", "text", "label"],
)
RIGHT = LABELS
HALF = ["negative", "neutral", "neutral"]
WRONG = ["positive", "positive", "neutral"]


def run(model, seed, dev, test):
    details = {"minutes": 1.0, "device": "GPU", "dev_macro_f1_by_epoch": [0.1, 0.4, 0.3]}
    return {"model": model, "seed": seed, **details, "dev": dev, "test": test}


def test_runs_survive_a_round_trip(tmp_path):
    path = tmp_path / "runs.json"
    assert load_runs(path) == []
    runs = [run("a", 0, RIGHT, HALF), run("a", 1, HALF, HALF)]
    save_runs(runs, path)
    assert load_runs(path) == runs


def test_pick_run_uses_dev_and_ignores_test_and_the_baseline():
    runs = [
        run(BASELINE, 0, RIGHT, RIGHT),
        run("a", 0, WRONG, RIGHT),
        run("a", 1, HALF, RIGHT),
        run("b", 0, HALF, WRONG),
        run("b", 1, RIGHT, WRONG),
    ]
    best = pick_run(runs, score_runs(runs, DATA))
    assert (best["model"], best["seed"]) == ("b", 1)


def test_score_runs_rejects_answers_for_another_dataset():
    with pytest.raises(ValueError, match="a, seed 3: 2 answers for 3 test tweets"):
        score_runs([run("a", 3, RIGHT, RIGHT[:2])], DATA)


def test_report_gives_the_mean_over_seeds():
    runs = [
        run(BASELINE, 0, HALF, HALF),
        run("a", 0, RIGHT, RIGHT),
        run("a", 1, RIGHT, WRONG),
    ]
    report = write_report(runs, DATA)
    assert "| a | 2 | 1.000 ± 0.000 | 0.500 ± 0.707 |" in report
    assert "| a | 0 | 2 of 3 | 1.0 | GPU |" in report
