// rnn_dev/train_transformer.ts

import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { runTransformerTraining, runTwoStageTraining } from "./trainer_core.js";
import type { FFNActivation } from "./transformer_lm.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT =
  path.basename(__dirname) === "dist"
    ? path.resolve(__dirname, "..", "..")
    : path.resolve(__dirname, "..");

const DEFAULT_CORPUS = path.join(PROJECT_ROOT, "data", "train.txt");
const DEFAULT_MODEL_DIR = path.join(PROJECT_ROOT, "models", "oshpyt_transformer_v1");

const BASE_CONFIG = {
  maxVocabSize: 2048,
  contextLength: 128,
  embeddingWidth: 128,
  attentionHeads: 4,
  layerCount: 8,
  feedForwardWidth: 512,
  activation: "gelu" as FFNActivation,
  dropout: 0.12,
  cosineLr: true,
  batchSize: 4,
  validationSplit: 0.15,
};

function parseCliArgs(argv: string[]) {
  const args = argv.slice(2);
  let stage: "pretrain" | "sft" | "2stage" = "pretrain";
  let corpusPath = DEFAULT_CORPUS;
  let sftCorpusPath = fs.existsSync(path.join(PROJECT_ROOT, "data", "distilled_sft.txt"))
    ? path.join(PROJECT_ROOT, "data", "distilled_sft.txt")
    : path.join(PROJECT_ROOT, "data", "oshpyt_qa_corpus.txt");
  let modelDir = DEFAULT_MODEL_DIR;
  let initFromDir: string | undefined;
  let sftMask = false;
  let epochs: number | undefined;
  let sftEpochs: number | undefined;
  let lr: number | undefined;
  let sftLr: number | undefined;
  let skipPretrainIfExists = false;
  let maxVocabSize = BASE_CONFIG.maxVocabSize;
  let contextLength = BASE_CONFIG.contextLength;
  let embeddingWidth = BASE_CONFIG.embeddingWidth;
  let attentionHeads = BASE_CONFIG.attentionHeads;
  let layerCount = BASE_CONFIG.layerCount;
  let feedForwardWidth: number | undefined;
  let batchSize = BASE_CONFIG.batchSize;

  for (let i = 0; i < args.length; i++) {
    const tok = args[i];
    if (tok === "--stage" && args[i + 1]) {
      const val = args[++i].toLowerCase();
      if (val === "pretrain" || val === "sft" || val === "2stage") {
        stage = val;
      } else {
        throw new Error(`Invalid --stage "${val}". Expected pretrain, sft, or 2stage.`);
      }
    } else if (tok === "--corpus" && args[i + 1]) {
      corpusPath = path.resolve(args[++i]);
    } else if (tok === "--sft-corpus" && args[i + 1]) {
      sftCorpusPath = path.resolve(args[++i]);
    } else if (tok === "--model-dir" && args[i + 1]) {
      modelDir = path.resolve(args[++i]);
    } else if (tok === "--init-from" && args[i + 1]) {
      initFromDir = path.resolve(args[++i]);
    } else if (tok === "--epochs" && args[i + 1]) {
      epochs = Number(args[++i]);
    } else if (tok === "--sft-epochs" && args[i + 1]) {
      sftEpochs = Number(args[++i]);
    } else if (tok === "--lr" && args[i + 1]) {
      lr = Number(args[++i]);
    } else if (tok === "--sft-lr" && args[i + 1]) {
      sftLr = Number(args[++i]);
    } else if (tok === "--vocab" && args[i + 1]) {
      maxVocabSize = Number(args[++i]);
    } else if ((tok === "--ctx" || tok === "--context") && args[i + 1]) {
      contextLength = Number(args[++i]);
    } else if (tok === "--width" && args[i + 1]) {
      embeddingWidth = Number(args[++i]);
    } else if (tok === "--heads" && args[i + 1]) {
      attentionHeads = Number(args[++i]);
    } else if (tok === "--layers" && args[i + 1]) {
      layerCount = Number(args[++i]);
    } else if (tok === "--ffn" && args[i + 1]) {
      feedForwardWidth = Number(args[++i]);
    } else if (tok === "--batch-size" && args[i + 1]) {
      batchSize = Number(args[++i]);
    } else if (tok === "--sft-mask") {
      sftMask = true;
    } else if (tok === "--skip-pretrain") {
      skipPretrainIfExists = true;
    } else if (!tok.startsWith("--")) {
      corpusPath = path.resolve(tok);
    }
  }

  return {
    stage,
    corpusPath,
    sftCorpusPath,
    modelDir,
    initFromDir,
    sftMask,
    epochs,
    sftEpochs,
    lr,
    sftLr,
    skipPretrainIfExists,
    maxVocabSize,
    contextLength,
    embeddingWidth,
    attentionHeads,
    layerCount,
    feedForwardWidth: feedForwardWidth ?? embeddingWidth * 4,
    batchSize,
  };
}

async function main(): Promise<void> {
  const opts = parseCliArgs(process.argv);

  if (opts.stage === "2stage") {
    console.log(
      `[2-Stage] Pretrain corpus: ${path.relative(PROJECT_ROOT, opts.corpusPath)} | ` +
        `SFT corpus: ${path.relative(PROJECT_ROOT, opts.sftCorpusPath)}`
    );

    const { sft } = await runTwoStageTraining(
      {
        pretrainCorpusPath: opts.corpusPath,
        sftCorpusPath: opts.sftCorpusPath,
        modelDir: opts.modelDir,
        pretrainModelDir: opts.initFromDir,
        skipPretrainIfExists: opts.skipPretrainIfExists,
        ...BASE_CONFIG,
        maxVocabSize: opts.maxVocabSize,
        contextLength: opts.contextLength,
        embeddingWidth: opts.embeddingWidth,
        attentionHeads: opts.attentionHeads,
        layerCount: opts.layerCount,
        feedForwardWidth: opts.feedForwardWidth,
        batchSize: opts.batchSize,
        pretrainEpochs: opts.epochs ?? 12,
        pretrainLearningRate: opts.lr ?? 0.0025,
        sftEpochs: opts.sftEpochs ?? 6,
        sftLearningRate: opts.sftLr ?? 0.0005,
      },
      {
        onStageStart: (stageName, info: any) => {
          console.log(
            `\n--- Stage ${stageName.toUpperCase()} --- vocab=${info.config.vocabSize} ` +
              `(sftMask=${Boolean(info.sftMasking)}), docs train=${info.trainDocuments}/val=${info.valDocuments}, ` +
              `seq train=${info.trainSequences}/val=${info.valSequences}`
          );
        },
        onEpoch: (stageName, m) => {
          const valPart =
            m.valLoss !== null && m.valPerplexity !== null
              ? ` | val loss: ${m.valLoss.toFixed(4)} (ppl ${m.valPerplexity.toFixed(2)})${m.isBest ? " [best]" : ""}`
              : "";
          console.log(
            `[${stageName}] Epoch ${m.epoch}/${m.totalEpochs} — train loss: ${m.trainLoss.toFixed(4)} (ppl ${m.trainPerplexity.toFixed(2)})${valPart}`
          );
        },
      }
    );

    sft.model.destroy();
    console.log(
      `2-Stage training complete. Best SFT val loss: ${sft.bestValLoss ?? "N/A"}, ` +
        `best SFT val ppl: ${sft.bestValPerplexity ?? "N/A"}.`
    );
    return;
  }

  const isSft = opts.stage === "sft";
  const targetCorpus = isSft && opts.corpusPath === DEFAULT_CORPUS ? opts.sftCorpusPath : opts.corpusPath;
  const initFrom = isSft ? (opts.initFromDir ?? opts.modelDir) : opts.initFromDir;
  const sftMasking = isSft ? true : opts.sftMask;

  console.log(
    `[${isSft ? "SFT" : "Pretrain"}] Corpus: ${path.relative(PROJECT_ROOT, targetCorpus)} ` +
      `(sftMasking=${sftMasking}${initFrom ? `, initFrom=${path.relative(PROJECT_ROOT, initFrom)}` : ""})`
  );

  const result = await runTransformerTraining(
    {
      corpusPath: targetCorpus,
      modelDir: opts.modelDir,
      initFromModelDir: initFrom,
      sftMasking,
      ...BASE_CONFIG,
      maxVocabSize: opts.maxVocabSize,
      contextLength: opts.contextLength,
      embeddingWidth: opts.embeddingWidth,
      attentionHeads: opts.attentionHeads,
      layerCount: opts.layerCount,
      feedForwardWidth: opts.feedForwardWidth,
      batchSize: opts.batchSize,
      epochs: opts.epochs ?? (isSft ? 6 : 12),
      learningRate: opts.lr ?? (isSft ? 0.0005 : 0.0025),
    },
    {
      onStart: (info) => {
        console.log(
          `BPE vocab=${info.config.vocabSize} (merges=${info.merges}), ` +
            `docs train=${info.trainDocuments}/val=${info.valDocuments}, ` +
            `seq train=${info.trainSequences}/val=${info.valSequences}, sftMask=${Boolean(info.sftMasking)}`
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
