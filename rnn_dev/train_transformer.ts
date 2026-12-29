// rnn_dev/train_transformer.ts

import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { runTransformerTraining } from "./trainer_core.js";
import type { FFNActivation } from "./transformer_lm.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT =
  path.basename(__dirname) === "dist"
    ? path.resolve(__dirname, "..", "..")
    : path.resolve(__dirname, "..");

const DEFAULT_CORPUS = path.join(PROJECT_ROOT, "data", "train.txt");
const CORPUS_ARG = process.argv[2]
  ? path.resolve(process.argv[2])
  : DEFAULT_CORPUS;

const MODEL_DIR = path.join(PROJECT_ROOT, "models", "oshpyt_transformer_v1");

const TRAIN_CONFIG = {
  maxVocabSize: 2048,
  contextLength: 128,
  embeddingWidth: 128,
  attentionHeads: 4,
  layerCount: 8,
  feedForwardWidth: 512,
  activation: "gelu" as FFNActivation,
  dropout: 0.12,
  learningRate: 0.0025,
  cosineLr: true,
  epochs: 12,
  batchSize: 4,
  validationSplit: 0.15,
};

async function main(): Promise<void> {
  console.log(`Corpus: ${path.relative(PROJECT_ROOT, CORPUS_ARG)}`);

  const result = await runTransformerTraining(
    {
      corpusPath: CORPUS_ARG,
      modelDir: MODEL_DIR,
      ...TRAIN_CONFIG,
    },
    {
      onStart: (info) => {
        console.log(
          `BPE vocab=${info.config.vocabSize} (merges=${info.merges}), ` +
            `docs train=${info.trainDocuments}/val=${info.valDocuments}, ` +
            `seq train=${info.trainSequences}/val=${info.valSequences}`
        );
        console.log(
          `Arch: ctx=${info.config.contextLength}, width=${info.config.embeddingWidth}, ` +
            `heads=${info.config.attentionHeads}, layers=${info.config.layerCount}, ` +
            `ff=${info.config.feedForwardWidth}, act=${info.config.activation}`
        );
      },
      onEpoch: (m) => {
        const valPart =
          m.valLoss !== null && m.valPerplexity !== null
            ? ` | val loss: ${m.valLoss.toFixed(4)} (ppl ${m.valPerplexity.toFixed(2)})${m.isBest ? " [best]" : ""}`
            : "";
        console.log(
          `Epoch ${m.epoch}/${m.totalEpochs} — train loss: ${m.trainLoss.toFixed(4)} (ppl ${m.trainPerplexity.toFixed(2)})${valPart}`
        );
      },
    }
  );

  result.model.destroy();
  console.log(
    `Training complete. Best val loss: ${result.bestValLoss ?? "N/A"}, ` +
      `best val ppl: ${result.bestValPerplexity ?? "N/A"}.`
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
