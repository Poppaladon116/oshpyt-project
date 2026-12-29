// rnn_dev/trainer_core.ts

import * as fs from "node:fs";
import * as path from "node:path";
import { bpeTrain, saveTokenizer, type Tokenizer } from "./New_tokenizer.js";
import { createLMBatches, createTrainValBatches, loadCorpusDocuments } from "./New_dataset.js";
import {
  TransformerLM,
  lossToPerplexity,
  type FFNActivation,
  type TransformerConfig,
} from "./transformer_lm.js";

export interface TrainTransformerOptions {
  corpusPath: string;
  modelDir: string;
  maxVocabSize?: number;
  contextLength?: number;
  embeddingWidth?: number;
  attentionHeads?: number;
  layerCount?: number;
  feedForwardWidth?: number;
  dropout?: number;
  activation?: FFNActivation;
  epochs?: number;
  learningRate?: number;
  cosineLr?: boolean;
  batchSize?: number;
  stride?: number;
  validationSplit?: number;
  saveStrategy?: "auto" | "best_val" | "final";
  yieldBetweenEpochs?: boolean;
}

export interface EpochMetrics {
  epoch: number;
  totalEpochs: number;
  lr: number;
  trainLoss: number;
  trainPerplexity: number;
  valLoss: number | null;
  valPerplexity: number | null;
  isBest: boolean;
}

export interface TrainTransformerResult {
  config: TransformerConfig;
  tokenizer: Tokenizer;
  model: TransformerLM;
  trainSequences: number;
  valSequences: number;
  trainDocuments: number;
  valDocuments: number;
  finalTrainLoss: number;
  finalTrainPerplexity: number;
  bestValLoss: number | null;
  bestValPerplexity: number | null;
  history: EpochMetrics[];
}

export async function runTransformerTraining(
  options: TrainTransformerOptions,
  callbacks?: {
    onStart?: (info: {
      config: TransformerConfig;
      merges: number;
      trainSequences: number;
      valSequences: number;
      trainDocuments: number;
      valDocuments: number;
    }) => void;
    onEpoch?: (metrics: EpochMetrics) => void;
  }
): Promise<TrainTransformerResult> {
  const maxVocabSize = Math.max(64, Math.min(8192, Math.floor(options.maxVocabSize ?? 2048)));
  const contextLength = Math.max(8, Math.min(512, Math.floor(options.contextLength ?? 128)));
  const embeddingWidth = Math.max(16, Math.min(512, Math.floor(options.embeddingWidth ?? 128)));
  const attentionHeads = Math.max(1, Math.min(16, Math.floor(options.attentionHeads ?? 4)));
  const layerCount = Math.max(1, Math.min(24, Math.floor(options.layerCount ?? 8)));
  const feedForwardWidth = Math.max(
    embeddingWidth,
    Math.min(2048, Math.floor(options.feedForwardWidth ?? embeddingWidth * 4))
  );
  const dropout = Math.max(0, Math.min(0.5, options.dropout ?? 0.12));
  const activation: FFNActivation = options.activation ?? "gelu";
  const epochs = Math.max(1, Math.min(200, Math.floor(options.epochs ?? 12)));
  const learningRate = Math.max(1e-5, Math.min(0.1, options.learningRate ?? 0.0025));
  const cosineLr = options.cosineLr ?? true;
  const batchSize = Math.max(1, Math.min(32, Math.floor(options.batchSize ?? 4)));
  const validationSplit = Math.max(0, Math.min(0.4, options.validationSplit ?? 0.15));
  const corpusBytes = fs.existsSync(options.corpusPath) ? fs.statSync(options.corpusPath).size : 0;
  const stride = Math.max(
    1,
    Math.floor(
      options.stride ??
        (corpusBytes >= 60_000 ? contextLength : Math.max(1, Math.floor(contextLength / 2)))
    )
  );

  if (embeddingWidth % attentionHeads !== 0) {
    throw new Error(
      `embeddingWidth (${embeddingWidth}) must be divisible by attentionHeads (${attentionHeads}).`
    );
  }

  const tokenizer = bpeTrain(options.corpusPath, maxVocabSize);
  saveTokenizer(tokenizer, path.join(options.modelDir, "tokenizer"));

  const config: TransformerConfig = {
    vocabSize: tokenizer.vocabSize,
    contextLength,
    embeddingWidth,
    attentionHeads,
    layerCount,
    feedForwardWidth,
    dropout,
    activation,
  };

  let {
    trainBatches,
    valBatches,
    trainDocCount,
    valDocCount,
  } = createTrainValBatches(
    tokenizer,
    options.corpusPath,
    config.contextLength,
    validationSplit,
    stride
  );

  if (trainBatches.length === 0) {
    for (const b of valBatches) {
      b.inputIds.destroy();
      b.targetIds.destroy();
    }
    const allDocs = loadCorpusDocuments(options.corpusPath);
    trainBatches = createLMBatches(tokenizer, allDocs, config.contextLength);
    valBatches = [];
    trainDocCount = allDocs.length;
    valDocCount = 0;
  }

  callbacks?.onStart?.({
    config,
    merges: tokenizer.merges.length,
    trainSequences: trainBatches.length,
    valSequences: valBatches.length,
    trainDocuments: trainDocCount,
    valDocuments: valDocCount,
  });

  const model = new TransformerLM(config, "engine");
  const adamState = TransformerLM.createAdamWState();
  const history: EpochMetrics[] = [];
  const requestedStrategy = options.saveStrategy ?? "auto";
  const useBestValSave =
    requestedStrategy === "best_val" ||
    (requestedStrategy === "auto" && valBatches.length >= 20);
  let bestValLoss = Infinity;
  let savedAny = false;

  const stepsPerEpoch = Math.max(1, Math.ceil(trainBatches.length / batchSize));
  const totalSteps = Math.max(1, epochs * stepsPerEpoch);
  const warmupSteps = Math.max(1, Math.floor(totalSteps * 0.1));
  const minLr = learningRate * 0.1;
  let globalStep = 0;

  try {
    for (let epoch = 0; epoch < epochs; epoch++) {
      let totalTrainLoss = 0;
      let trainCount = 0;
      let currentLr = learningRate;

      const epochBatches = trainBatches.slice();
      for (let idx = epochBatches.length - 1; idx > 0; idx--) {
        const swapIdx = Math.floor(Math.random() * (idx + 1));
        const tmp = epochBatches[idx];
        epochBatches[idx] = epochBatches[swapIdx];
        epochBatches[swapIdx] = tmp;
      }

      for (let i = 0; i < epochBatches.length; i += batchSize) {
        const group = epochBatches.slice(i, i + batchSize);
        const accumGrads = model.zeroGradients();
        const invGroup = 1 / group.length;

        for (const batch of group) {
          const { loss, grads } = model.computeLossAndGradients(
            batch.inputIds,
            batch.targetIds
          );
          model.accumulateGradients(accumGrads, grads, invGroup);
          model.destroyGradients(grads);
          totalTrainLoss += loss;
          trainCount++;
        }

        if (cosineLr) {
          if (globalStep < warmupSteps) {
            currentLr = minLr + (learningRate - minLr) * ((globalStep + 1) / warmupSteps);
          } else {
            const progress =
              (globalStep - warmupSteps) / Math.max(1, totalSteps - warmupSteps);
            currentLr =
              minLr + 0.5 * (learningRate - minLr) * (1 + Math.cos(Math.PI * progress));
          }
        }
        globalStep += 1;

        model.applyAdamW(accumGrads, adamState, currentLr);
        model.destroyGradients(accumGrads);
      }

      const trainLoss = Number((totalTrainLoss / Math.max(1, trainCount)).toFixed(4));
      const trainPerplexity = Number(lossToPerplexity(trainLoss).toFixed(2));

      let valLoss: number | null = null;
      let valPerplexity: number | null = null;
      let isBest = false;

      if (valBatches.length > 0) {
        let totalValLoss = 0;
        for (const vb of valBatches) {
          totalValLoss += model.computeEvalLoss(vb.inputIds, vb.targetIds);
        }
        valLoss = Number((totalValLoss / valBatches.length).toFixed(4));
        valPerplexity = Number(lossToPerplexity(valLoss).toFixed(2));

        if (valLoss <= bestValLoss) {
          bestValLoss = valLoss;
          isBest = true;
          if (useBestValSave) {
            model.saveCheckpoint(options.modelDir);
            savedAny = true;
          }
        }
      }

      const metrics: EpochMetrics = {
        epoch: epoch + 1,
        totalEpochs: epochs,
        lr: Number(currentLr.toFixed(6)),
        trainLoss,
        trainPerplexity,
        valLoss,
        valPerplexity,
        isBest,
      };
      history.push(metrics);
      callbacks?.onEpoch?.(metrics);

      if (options.yieldBetweenEpochs) {
        await new Promise((r) => setImmediate(r));
      }
    }

    if (!savedAny) {
      model.saveCheckpoint(options.modelDir);
    } else if (useBestValSave && valBatches.length > 0 && !history[history.length - 1].isBest) {
      // Reload best saved weights so returned model matches the checkpoint on disk.
      const bestModel = TransformerLM.loadCheckpoint(options.modelDir);
      model.destroy();
      const last = history[history.length - 1];
      return {
        config,
        tokenizer,
        model: bestModel,
        trainSequences: trainBatches.length,
        valSequences: valBatches.length,
        trainDocuments: trainDocCount,
        valDocuments: valDocCount,
        finalTrainLoss: last.trainLoss,
        finalTrainPerplexity: last.trainPerplexity,
        bestValLoss,
        bestValPerplexity: Number(lossToPerplexity(bestValLoss).toFixed(2)),
        history,
      };
    }

    const last = history[history.length - 1];
    return {
      config,
      tokenizer,
      model,
      trainSequences: trainBatches.length,
      valSequences: valBatches.length,
      trainDocuments: trainDocCount,
      valDocuments: valDocCount,
      finalTrainLoss: last.trainLoss,
      finalTrainPerplexity: last.trainPerplexity,
      bestValLoss: Number.isFinite(bestValLoss) ? bestValLoss : null,
      bestValPerplexity: Number.isFinite(bestValLoss)
        ? Number(lossToPerplexity(bestValLoss).toFixed(2))
        : null,
      history,
    };
  } finally {
    TransformerLM.destroyAdamWState(adamState);
    for (const b of trainBatches) {
      b.inputIds.destroy();
      b.targetIds.destroy();
    }
    for (const b of valBatches) {
      b.inputIds.destroy();
      b.targetIds.destroy();
    }
  }
}
