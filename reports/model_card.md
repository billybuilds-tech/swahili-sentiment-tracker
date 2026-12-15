---
language: sw
license: mit
base_model: Davlan/afro-xlmr-base
pipeline_tag: text-classification
library_name: transformers
metrics:
- f1
- accuracy
---

# AfroXLMR for Swahili sentiment

Labels a Swahili tweet or comment as negative, neutral or positive. It is
[AfroXLMR-base](https://huggingface.co/Davlan/afro-xlmr-base) fine-tuned on 1,793 Swahili tweets from
[AfriSenti](https://github.com/afrisenti-semeval/afrisent-semeval-2023). The code, the reports and a
tool that tracks opinion over time are in
[swahili-sentiment-tracker](https://github.com/billybuilds-tech/swahili-sentiment-tracker). You can
[try it in your browser](https://huggingface.co/spaces/billybuilds-tech/swahili-sentiment-tracker).

## Use

```python
from transformers import pipeline

classify = pipeline("text-classification", model="{repo}")
classify("Huduma nzuri sana asanteni")
```

The training tweets have no links, names, punctuation or emoji, so remove those from your text first.
The `plain_text` function in the repository does this.

## Scores

On the 748 tweets of the AfriSenti Swahili test set, this model reaches 0.578 macro F1, 0.608 weighted
F1 and 0.607 accuracy. A TF-IDF baseline gets 0.462 macro F1.

| Label | Precision | Recall | F1 | Tweets |
|---|---:|---:|---:|---:|
| negative | 0.50 | 0.65 | 0.57 | 80 |
| neutral | 0.69 | 0.66 | 0.67 | 444 |
| positive | 0.50 | 0.49 | 0.50 | 224 |

This is the run with the best dev score out of three. The average over the three runs is 0.568 macro
F1 on test.

## Limits

- About four in ten single answers are wrong. The model is better suited to the trend of many comments
  than to decisions about one person or one comment.
- It finds about two thirds of the negative tweets in test. Complaints that only state a fact, such as
  "Nimesubiri siku nne bila majibu" (I have waited four days without a reply), are often labelled
  neutral, and so are some plain ones, such as "Huduma mbovu kabisa" (completely bad service).
- The training data is tweets from Kenya and Tanzania. Other kinds of text have not been measured.
- Some training labels contradict each other, mostly between neutral and positive.

## Training

Ten epochs with a learning rate of 2e-5, batches of 32 and balanced class weights, keeping the epoch
with the best macro F1 on dev.

## Credit

AfroXLMR is by Alabi et al. (2022), [Adapting Pre-trained Language Models to African Languages via
Multilingual Adaptive Fine-Tuning](https://aclanthology.org/2022.coling-1.382/). AfriSenti is by
Muhammad et al. (2023), [AfriSenti: A Twitter Sentiment Analysis Benchmark for African
Languages](https://arxiv.org/abs/2302.08956), published under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
