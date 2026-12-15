---
title: Swahili Sentiment Tracker
emoji: 💬
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
license: mit
short_description: Label Swahili text and follow opinion over time
models:
- billybuilds-tech/afroxlmr-swahili-sentiment-web
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Swahili Sentiment Tracker

Labels Swahili sentences as negative, neutral or positive, and charts how opinion changes in a CSV of
dated comments. The model runs inside the browser, so the text stays on the visitor's device. The
first use downloads about 130 MB.

The page is plain HTML, CSS and JavaScript, with
[Transformers.js](https://huggingface.co/docs/transformers.js) to run the model. The headers above let
the browser use several processor cores, which makes labelling about twice as fast.

The code and the reports are in
[swahili-sentiment-tracker](https://github.com/billybuilds-tech/swahili-sentiment-tracker) on GitHub.
The font is Atkinson Hyperlegible Next, under the [SIL Open Font License](fonts/OFL.txt).
