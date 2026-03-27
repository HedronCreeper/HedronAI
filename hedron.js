// hedron.js

import { pipeline } from "https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2";

const Hedron = (function () {
  let embedder = null;
  let dataset = [];
  let datasetEmbeddings = [];
  let initialized = false;

  // Since dataset.json is in the SAME folder
  const DATASET_URL = "https://raw.githubusercontent.com/HedronCreeper/HedronAI/main/dataset.json";

  // CONFIG (tweak if you want)
  const TOP_K = 3;              // number of best matches to consider
  const MIN_SIMILARITY = 0.55;  // how strict the AI is (0–1)

  async function init() {
    if (initialized) return;

    console.log("🔄 Hedron: Loading model...");
    embedder = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");

    console.log("📥 Hedron: Loading dataset...");
    const response = await fetch(DATASET_URL);
    if (!response.ok) {
      throw new Error("❌ Failed to load dataset.json");
    }

    dataset = await response.json();

    console.log("🧠 Hedron: Creating embeddings...");
    datasetEmbeddings = await Promise.all(
      dataset.map(async (item) => {
        const result = await embedder(item.input, {
          pooling: "mean",
          normalize: true
        });
        return result.data;
      })
    );

    initialized = true;
    console.log("✅ Hedron is ready.");
  }

  function cosineSimilarity(a, b) {
    let dot = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
    }
    return dot;
  }

  async function ask(text) {
    if (!initialized) {
      await init();
    }

    const result = await embedder(text, {
      pooling: "mean",
      normalize: true
    });

    const inputEmbedding = result.data;

    // Score all dataset entries
    const scored = datasetEmbeddings.map((embedding, i) => ({
      score: cosineSimilarity(inputEmbedding, embedding),
      response: dataset[i].response
    }));

    // Sort best → worst
    scored.sort((a, b) => b.score - a.score);

    // Take top matches
    const top = scored.slice(0, TOP_K);

    // Filter weak ones
    const good = top.filter(item => item.score >= MIN_SIMILARITY);

    if (good.length === 0) {
      return "I don't understand that yet 😅";
    }

    // Random pick from best matches
    const choice = good[Math.floor(Math.random() * good.length)];
    return choice.response;
  }

  return { init, ask };
})();

// Make global
window.hedron = Hedron;
