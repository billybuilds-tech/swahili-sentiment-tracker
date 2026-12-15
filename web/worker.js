// Runs the model away from the page, so that scrolling and typing stay smooth.
import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

const MODEL = "billybuilds-tech/afroxlmr-swahili-sentiment-web";
let classifier = null;

function load() {
  classifier ??= pipeline("text-classification", MODEL, {
    dtype: "q8",
    device: "wasm",
    progress_callback: ({ status, loaded, total }) => {
      if (status === "progress_total") postMessage({ type: "progress", loaded, total });
    },
  });
  return classifier;
}

onmessage = async ({ data: { id, texts } }) => {
  try {
    const classify = await load();
    for (const [index, text] of texts.entries()) {
      const scores = await classify(text, { top_k: null });
      postMessage({ type: "answer", id, index, scores });
    }
    postMessage({ type: "done", id });
  } catch (error) {
    classifier = null;
    console.error(error);
    postMessage({ type: "error", id });
  }
};
