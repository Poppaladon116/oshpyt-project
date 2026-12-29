// rnn_dev/trainer_core.ts

import * as fs from "node:fs";
import * as path from "node:path";
import { bpeTrain, loadTokenizer, saveTokenizer, type Tokenizer } from "./New_tokenizer.js";
import {
  createLMBatches,
  createSftBatches,
  createTrainValBatches,
  loadCorpusDocuments,
} from "./New_dataset.js";
import {
  TransformerLM,
  lossToPerplexity,
  type FFNActivation,
  type TransformerConfig,
} from "./transformer_lm.js";

export interface TrainTransformerOptions {
  corpusPath: string;
  modelDir: string;
  initFromModelDir?: string;
  sftMasking?: boolean;
  maxVocabSize?: number;
  contextLength?: number;
  embeddingWidth?: number;
  attentionHeads?: number;
  layerCount?: number;
  feedForwardWidth?: number;
  dropout?: number;
  activation?: FFNActivation;
  rope?: boolean;
  tieEmbeddings?: boolean;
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
      sftMasking?: boolean;
      initializedFrom?: string;
    }) => void;
    onEpoch?: (metrics: EpochMetrics) => void;
  }
): Promise<TrainTransformerResult> {
  const sftMasking = Boolean(options.sftMasking);
  const initDir = options.initFromModelDir?.trim() ? path.resolve(options.initFromModelDir) : undefined;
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
  const epochs = Math.max(1, Math.min(200, Math.floor(options.epochs ?? (sftMasking ? 6 : 12))));
  const defaultLr = initDir || sftMasking ? 0.0005 : 0.0025;
  const learningRate = Math.max(1e-5, Math.min(0.1, options.learningRate ?? defaultLr));
  const cosineLr = options.cosineLr ?? true;
  const batchSize = Math.max(1, Math.min(32, Math.floor(options.batchSize ?? 4)));
  const validationSplit = Math.max(0, Math.min(0.4, options.validationSplit ?? 0.15));
  const corpusBytes = fs.existsSync(options.corpusPath) ? fs.statSync(options.corpusPath).size : 0;

  let tokenizer: Tokenizer;
  let model: TransformerLM;
  let config: TransformerConfig;

  if (initDir) {
    const tokDir = path.join(initDir, "tokenizer");
    if (!fs.existsSync(path.join(initDir, "config.json")) || !fs.existsSync(path.join(tokDir, "vocab.json"))) {
      throw new Error(`Cannot initialize training: missing checkpoint or tokenizer at ${initDir}`);
    }
    tokenizer = loadTokenizer(tokDir);
    saveTokenizer(tokenizer, path.join(options.modelDir, "tokenizer"));
    model = TransformerLM.loadCheckpoint(initDir);
    if (options.dropout !== undefined) {
      model.config.dropout = dropout;
    }
    config = { ...model.config };
  } else {
    if (embeddingWidth % attentionHeads !== 0) {
      throw new Error(
        `embeddingWidth (${embeddingWidth}) must be divisible by attentionHeads (${attentionHeads}).`
      );
    }

    tokenizer = bpeTrain(options.corpusPath, maxVocabSize);
    saveTokenizer(tokenizer, path.join(options.modelDir, "tokenizer"));

    config = {
      vocabSize: tokenizer.vocabSize,
      contextLength,
      embeddingWidth,
      attentionHeads,
      layerCount,
      feedForwardWidth,
      dropout,
      activation,
      rope: options.rope ?? true,
      tieEmbeddings: options.tieEmbeddings ?? true,
    };
    model = new TransformerLM(config, "engine");
  }

  const stride = Math.max(
    1,
    Math.floor(
      options.stride ??
        (sftMasking || corpusBytes >= 60_000
          ? config.contextLength
          : Math.max(1, Math.floor(config.contextLength / 2)))
    )
  );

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
    stride,
    sftMasking
  );

  if (trainBatches.length === 0) {
    for (const b of valBatches) {
      b.inputIds.destroy();
      b.targetIds.destroy();
      b.lossMask?.destroy();
    }
    const allDocs = loadCorpusDocuments(options.corpusPath);
    if (sftMasking) {
      const sftRes = createSftBatches(tokenizer, allDocs, config.contextLength, stride);
      trainBatches = sftRes.batches;
      trainDocCount = sftRes.trainableDocs;
      valBatches = [];
      valDocCount = 0;
      if (trainBatches.length === 0) {
        model.destroy();
        throw new Error(
          "SFT prompt masking requires documents with 'Assistant:' turns (no trainable assistant tokens found)."
        );
      }
    } else {
      trainBatches = createLMBatches(tokenizer, allDocs, config.contextLength);
      valBatches = [];
      trainDocCount = allDocs.length;
      valDocCount = 0;
    }
  }

  callbacks?.onStart?.({
    config,
    merges: tokenizer.merges.length,
    trainSequences: trainBatches.length,
    valSequences: valBatches.length,
    trainDocuments: trainDocCount,
    valDocuments: valDocCount,
    sftMasking,
    initializedFrom: initDir,
  });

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
            batch.targetIds,
            batch.lossMask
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
          totalValLoss += model.computeEvalLoss(vb.inputIds, vb.targetIds, vb.lossMask);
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
      b.lossMask?.destroy();
    }
    for (const b of valBatches) {
      b.inputIds.destroy();
      b.targetIds.destroy();
      b.lossMask?.destroy();
    }
  }
}

export interface TwoStageTrainOptions {
  pretrainCorpusPath: string;
  sftCorpusPath: string;
  modelDir: string;
  pretrainModelDir?: string;
  skipPretrainIfExists?: boolean;
  maxVocabSize?: number;
  contextLength?: number;
  embeddingWidth?: number;
  attentionHeads?: number;
  layerCount?: number;
  feedForwardWidth?: number;
  dropout?: number;
  activation?: FFNActivation;
  pretrainEpochs?: number;
  pretrainLearningRate?: number;
  sftEpochs?: number;
  sftLearningRate?: number;
  cosineLr?: boolean;
  batchSize?: number;
  validationSplit?: number;
  saveStrategy?: "auto" | "best_val" | "final";
  yieldBetweenEpochs?: boolean;
}

export async function runTwoStageTraining(
  options: TwoStageTrainOptions,
  callbacks?: {
    onStageStart?: (stage: "pretrain" | "sft", info: Record<string, unknown>) => void;
    onEpoch?: (stage: "pretrain" | "sft", metrics: EpochMetrics) => void;
  }
): Promise<{
  pretrain: TrainTransformerResult | null;
  sft: TrainTransformerResult;
}> {
  const pretrainDir =
    options.pretrainModelDir ??
    path.join(path.dirname(options.modelDir), `${path.basename(options.modelDir)}_pretrain`);

  const hasExistingPretrain =
    fs.existsSync(path.join(pretrainDir, "config.json")) &&
    fs.existsSync(path.join(pretrainDir, "tokenizer", "vocab.json"));

  let pretrainResult: TrainTransformerResult | null = null;

  if (!(options.skipPretrainIfExists && hasExistingPretrain)) {
    pretrainResult = await runTransformerTraining(
      {
        corpusPath: options.pretrainCorpusPath,
        modelDir: pretrainDir,
        sftMasking: false,
        maxVocabSize: options.maxVocabSize,
        contextLength: options.contextLength,
        embeddingWidth: options.embeddingWidth,
        attentionHeads: options.attentionHeads,
        layerCount: options.layerCount,
        feedForwardWidth: options.feedForwardWidth,
        dropout: options.dropout,
        activation: options.activation,
        epochs: options.pretrainEpochs ?? 12,
        learningRate: options.pretrainLearningRate ?? 0.0025,
        cosineLr: options.cosineLr,
        batchSize: options.batchSize,
        validationSplit: options.validationSplit,
        saveStrategy: options.saveStrategy,
        yieldBetweenEpochs: options.yieldBetweenEpochs,
      },
      {
        onStart: (info) => callbacks?.onStageStart?.("pretrain", info),
        onEpoch: (m) => callbacks?.onEpoch?.("pretrain", m),
      }
    );
    // Free Stage 1 handle before loading weights into Stage 2 so peak RAM stays minimal.
    pretrainResult.model.destroy();
  }

  const sftResult = await runTransformerTraining(
    {
      corpusPath: options.sftCorpusPath,
      modelDir: options.modelDir,
      initFromModelDir: pretrainDir,
      sftMasking: true,
      dropout: options.dropout,
      epochs: options.sftEpochs ?? 6,
      learningRate: options.sftLearningRate ?? 0.0005,
      cosineLr: options.cosineLr,
      batchSize: options.batchSize,
      validationSplit: options.validationSplit,
      saveStrategy: options.saveStrategy,
      yieldBetweenEpochs: options.yieldBetweenEpochs,
    },
    {
      onStart: (info) => callbacks?.onStageStart?.("sft", info),
      onEpoch: (m) => callbacks?.onEpoch?.("sft", m),
    }
  );

  return { pretrain: pretrainResult, sft: sftResult };
}
