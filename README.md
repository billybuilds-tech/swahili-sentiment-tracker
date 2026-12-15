# Swahili Sentiment Tracker

A model that reads a Swahili tweet or customer review, says whether it is positive, negative or
neutral, and shows how opinion changes over time.

**[Try it in your browser](https://huggingface.co/spaces/billybuilds-tech/swahili-sentiment-tracker)**.
The first use downloads about 130 MB, and the text you write stays on your device.

## What it is for

A shop, bank or phone company can get more Swahili comments in a month than its team has time to read.
This tool labels them all and charts the balance of positive and negative comments by day, week or
month. When the line drops, the team knows which week's comments to read first.

Researchers and journalists can follow opinion on a public topic in the same way. Developers can use
the [fine-tuned model](https://huggingface.co/billybuilds-tech/afroxlmr-swahili-sentiment) in their own
Swahili apps.

Use it for trends across many comments. About four in ten single answers are wrong, so it should not
decide anything about one person or one comment. The model learned from tweets, and its accuracy on
other kinds of text has not been measured.

## Results

Scores on the 748 tweets of the Swahili test set:

| Model | Macro F1 | Weighted F1 |
|---|---:|---:|
| Always neutral | 0.248 | 0.442 |
| Baseline: TF-IDF and logistic regression | 0.462 | 0.538 |
| AfroXLMR-base, fine-tuned here | 0.568 | 0.593 |
| AfroXLMR-large, fine-tuned here | 0.566 | 0.569 |
| AfroXLMR-large, published by the AfriSenti organisers | | 0.634 |

Macro F1 is the main score because it counts all three labels equally, and only 11% of the tweets are
negative. The published figure comes from the
[SemEval-2023 paper](https://arxiv.org/abs/2304.06845), which reports weighted F1 only.

The fine-tuned rows are averages over three random seeds. Base and large are too close to separate
on macro F1, so the rest of the project uses base, which is half the size and trains in about two
minutes on a free Colab GPU. Both stay below the published weighted F1.

For tracking complaints, the negative label matters most. Base finds 62% of the negative tweets in
test, up from 39% for the baseline, and large finds 77%. These shares move a lot because dev and test
have only 48 and 80 negative tweets: the best base run finds 46% in dev.

The [baseline report](reports/baseline.md) and the [transformer report](reports/transformer.md) have
the scores per label and how each model was chosen.

## Tracking opinion over time

Give the tracker a CSV with a `date` and a `text` column:

```bash
python -m swahili_sentiment.track examples/comments.csv --every week
```

It labels every comment and writes three files to `output/`: the labelled comments, a table with the
polarity of each period, and a chart. Polarity is the share of positive comments minus the share of
negative ones, so it runs from -1 to 1. `--help` lists the options for other column names, date
formats, and daily or monthly periods.

The tracker uses AfroXLMR when its weights are in `models/afroxlmr`, and the baseline otherwise.

The chart below comes from AfroXLMR and [examples/comments.csv](examples/comments.csv), 84 made-up
comments for an online shop. They describe late deliveries in the weeks of 5 and 12 October, where
polarity falls below zero.

![Weekly polarity of the example comments](reports/figures/example_trend.png)

In a test on periods of 100 tweets with known labels, AfroXLMR got the direction of real changes
right 97% of the time but showed only about half of their size. The
[tracking report](reports/tracking.md) explains the test and how to read a trend.

## Browser demo

The fine-tuned model is 1.1 GB, too big for a web page.
[web_model.py](src/swahili_sentiment/web_model.py) shrinks it in two steps:

| Version | Size | Macro F1 on test |
|---|---:|---:|
| Fine-tuned AfroXLMR-base (best run on dev) | 1,112 MB | 0.578 |
| Without the word pieces that Swahili text rarely uses | 450 MB | 0.580 |
| The same with weights in 8 bits | 125 MB | 0.574 |

AfroXLMR knows 250,002 word pieces from many languages. The small version keeps the 34,025 that appear
in the training tweets or at least three times in Swahili Wikipedia, and gives the same label as the
original for 98% of the test tweets.

The page is in [web/](web) and needs no build step. Its tests run with `node --test "web/*.test.js"`.
To make the small model yourself, put the
[fine-tuned weights](https://huggingface.co/billybuilds-tech/afroxlmr-swahili-sentiment) in
`models/afroxlmr` and run:

```bash
pip install -e ".[web]"
python -m swahili_sentiment.web_model
```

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

### Fine-tuning AfroXLMR

This part needs a GPU. The notebook runs it on a free Google Colab GPU and saves the answers of every
run:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/billybuilds-tech/swahili-sentiment-tracker/blob/main/notebooks/train_afroxlmr.ipynb)

On your own GPU, install the extra packages and run the same commands. The repository includes the
finished runs, so delete `reports/transformer_runs.json` first if you want to train again:

```bash
pip install -e ".[transformer]"
python -m swahili_sentiment.transformer --size base
python -m swahili_sentiment.transformer --size large
python -m swahili_sentiment.compare   # write the report
```

## License and credit

The code is under the [MIT License](LICENSE).

The AfriSenti repository publishes the dataset under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). If you use it, cite its authors:

> Muhammad et al. (2023). [AfriSenti: A Twitter Sentiment Analysis Benchmark for African
> Languages](https://arxiv.org/abs/2302.08956).
