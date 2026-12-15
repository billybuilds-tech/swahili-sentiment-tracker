---
language: sw
license: mit
base_model: billybuilds-tech/afroxlmr-swahili-sentiment
base_model_relation: quantized
pipeline_tag: text-classification
library_name: transformers.js
---

# AfroXLMR for Swahili sentiment, browser version

A smaller copy of
[afroxlmr-swahili-sentiment](https://huggingface.co/billybuilds-tech/afroxlmr-swahili-sentiment) that
runs inside a web page. [Try it here](https://huggingface.co/spaces/billybuilds-tech/swahili-sentiment-tracker).

| Version | Size | Macro F1 on test |
|---|---:|---:|
| Original | 1,112 MB | 0.578 |
| Without the word pieces that Swahili text rarely uses | 450 MB | 0.580 |
| The same with weights in 8 bits (this model) | 125 MB | 0.574 |

It gives the same label as the original for 98% of the 748 test tweets. Of the original's 250,002 word
pieces, it keeps the 34,025 that appear in the training tweets or at least three times in Swahili
Wikipedia. It is meant for Swahili only.

## Use

```js
import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

const classify = await pipeline(
  "text-classification",
  "billybuilds-tech/afroxlmr-swahili-sentiment-web",
  { dtype: "q8" },
);
await classify("Huduma nzuri sana asanteni");
```

Remove links, names, punctuation and emoji from the text first, as in the training tweets.

The original's card lists the limits, which are the same here: about four in ten single answers are
wrong, and many complaints are labelled neutral. The
[code that makes this version](https://github.com/billybuilds-tech/swahili-sentiment-tracker/blob/main/src/swahili_sentiment/web_model.py)
is on GitHub.
