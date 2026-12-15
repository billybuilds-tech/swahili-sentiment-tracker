# Swahili Sentiment Tracker

Work in progress. The goal is a model that reads a Swahili tweet or customer review, says whether it
is positive, negative or neutral, and shows how opinion changes over time.

## Status

- [x] Download, clean and describe the data
- [x] Baseline model (TF-IDF and logistic regression)
- [ ] Transformer that knows Swahili (AfroXLMR)
- [ ] Polarity tracking from a CSV of dated comments
- [ ] Demo that runs in the browser

## Results

Scores on the 748 tweets of the Swahili test set:

| Model | Macro F1 | Weighted F1 |
|---|---:|---:|
| Always neutral | 0.248 | 0.442 |
| Baseline: TF-IDF and logistic regression | 0.462 | 0.538 |
| AfroXLMR-large, published by the AfriSenti organisers | | 0.634 |

Macro F1 is the main score because it counts all three labels equally, and only 11% of the tweets are
negative. The published figure comes from the
[SemEval-2023 paper](https://arxiv.org/abs/2304.06845), which reports weighted F1 only.

The baseline finds 38% of the negative tweets in dev and calls most of the others neutral. That is
too low to track complaints, so the next step is a transformer trained on African languages. The
[baseline report](reports/baseline.md) has the scores per label and how the setup was chosen.

## Data

The tweets come from the Swahili part of
[AfriSenti](https://github.com/afrisenti-semeval/afrisent-semeval-2023): 3,011 tweets from Kenya and
Tanzania, each labelled positive, negative or neutral. The dataset is not stored in this repository.
The code downloads it from a fixed commit and checks the files before using them.

Some labels contradict each other. Among training tweets that are almost word for word the same, 16
of 30 pairs have different labels, and most of those are replies from phone company support accounts.
This limits how well any model can score here.

The [data report](reports/data.md) has the label counts, what cleaning removed and the words that
lean towards each label.

## Setup

Needs Python 3.12 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS and Linux
pip install -e ".[dev]"
```

```bash
python -m swahili_sentiment.data      # download and clean
python -m swahili_sentiment.explore   # write the data report
python -m swahili_sentiment.baseline  # train the baseline and write its report, about 2 minutes
pytest
```

## License and credit

The code is under the [MIT License](LICENSE).

The AfriSenti repository publishes the dataset under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). If you use it, cite its authors:

> Muhammad et al. (2023). [AfriSenti: A Twitter Sentiment Analysis Benchmark for African
> Languages](https://arxiv.org/abs/2302.08956).
