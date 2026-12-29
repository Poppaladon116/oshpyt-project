// rnn_dev/transformer_lm.ts

import * as fs from "node:fs";
import * as path from "node:path";
import { Tensor } from "./OshpytTensor.js";
import { decodeTokens, encodePrompt, type Tokenizer } from "./New_tokenizer.js";

export type FFNActivation = "leaky_relu" | "gelu";

export interface TransformerConfig {
  vocabSize: number;
  contextLength: number;
  embeddingWidth: number;
  attentionHeads: number;
  layerCount: number;
  feedForwardWidth: number;
  dropout: number;
  activation?: FFNActivation;
  rope?: boolean;
  ropeTheta?: number;
  tieEmbeddings?: boolean;
}

export interface TransformerKVCache {
  maxSeqLen: number;
  seqLen: number;
  layers: Array<{ k: Tensor; v: Tensor }>;
}

export interface LayerGradients {
  ln1Gamma: Tensor;
  qWeight: Tensor;
  kWeight: Tensor;
  vWeight: Tensor;
  oWeight: Tensor;
  ln2Gamma: Tensor;
  fc1Weight: Tensor;
  fc2Weight: Tensor;
}

export interface TransformerGradients {
  tokenEmbedding: Tensor;
  positionEmbedding: Tensor;
  layers: LayerGradients[];
  finalNormGamma: Tensor;
  outputWeight: Tensor;
}

export interface AdamWState {
  step: number;
  moments: Map<string, { m: Tensor; v: Tensor }>;
}

interface LayerCache {
  input: Tensor;
  norm1: Tensor;
  rms1: Tensor;
  q: Tensor;
  k: Tensor;
  v: Tensor;
  attnProbs: Tensor[];
  attnConcat: Tensor;
  attnDropMask?: Tensor;
  residual1: Tensor;
  norm2: Tensor;
  rms2: Tensor;
  fc1Pre: Tensor;
  fc1Act: Tensor;
  ffnDropMask?: Tensor;
}

interface ForwardCache {
  layerCaches: LayerCache[];
  preFinalNorm: Tensor;
  finalRms: Tensor;
  finalHidden: Tensor;
}

const RMS_EPS = 1e-5;

function rmsNormForward(
  input: Tensor,
  gamma: Tensor
): { output: Tensor; rms: Tensor } {
  const output = Tensor.allocate(input.rows, input.cols);
  const rms = Tensor.allocate(input.rows, 1);
  input.rmsNormTo(gamma, output, rms, RMS_EPS);
  return { output, rms };
}

function rmsNormBackward(
  input: Tensor,
  gamma: Tensor,
  rms: Tensor,
  gradOutput: Tensor,
  gradGamma: Tensor
): Tensor {
  const gradInput = Tensor.allocate(input.rows, input.cols);
  input.rmsNormBackwardTo(gamma, rms, gradOutput, gradInput, gradGamma);
  return gradInput;
}

function applyInvertedDropout(tensor: Tensor, dropout: number): Tensor | undefined {
  if (!(dropout > 0 && dropout < 1)) {
    return undefined;
  }
  const keepProb = 1 - dropout;
  const scale = 1 / keepProb;
  const maskData = new Float32Array(tensor.size);
  for (let i = 0; i < maskData.length; i++) {
    maskData[i] = Math.random() < keepProb ? scale : 0;
  }
  const mask = Tensor.fromArray(maskData, tensor.rows, tensor.cols);
  tensor.mulInPlace(mask);
  return mask;
}

function fillOnes(tensor: Tensor): void {
  const data = new Float32Array(tensor.size);
  data.fill(1.0);
  tensor.upload(data);
}

function randomizeTensor(tensor: Tensor, scale: number): void {
  const data = new Float32Array(tensor.size);
  for (let i = 0; i < data.length; i++) {
    data[i] = (Math.random() * 2 - 1) * scale;
  }
  tensor.upload(data);
}

function sliceHead(
  sourceData: Float32Array,
  seqLen: number,
  width: number,
  headStart: number,
  headWidth: number
): Tensor {
  const headData = new Float32Array(seqLen * headWidth);
  for (let t = 0; t < seqLen; t++) {
    const srcOffset = t * width + headStart;
    const dstOffset = t * headWidth;
    for (let d = 0; d < headWidth; d++) {
      headData[dstOffset + d] = sourceData[srcOffset + d];
    }
  }
  return Tensor.fromArray(headData, seqLen, headWidth);
}

function writeHeadSlice(
  destData: Float32Array,
  headData: Float32Array,
  seqLen: number,
  width: number,
  headStart: number,
  headWidth: number
): void {
  for (let t = 0; t < seqLen; t++) {
    const dstOffset = t * width + headStart;
    const srcOffset = t * headWidth;
    for (let d = 0; d < headWidth; d++) {
      destData[dstOffset + d] = headData[srcOffset + d];
    }
  }
}

function saveTensorFile(filePath: string, tensor: Tensor): void {
  const data = tensor.download();
  const buffer = Buffer.from(data.buffer, data.byteOffset, data.byteLength);
  fs.writeFileSync(filePath, buffer);
}

function loadTensorFile(filePath: string, tensor: Tensor): void {
  const buffer = fs.readFileSync(filePath);
  const data = new Float32Array(
    buffer.buffer,
    buffer.byteOffset,
    buffer.byteLength / 4
  );
  tensor.upload(data);
}

function crossEntropyFromLogits(
  logitsData: Float32Array,
  targetData: Float32Array,
  seqLen: number,
  vocab: number,
  computeGrad: boolean,
  lossMaskData?: Float32Array
): { loss: number; gradLogits?: Float32Array } {
  let loss = 0;
  let activeWeight = 0;
  for (let t = 0; t < seqLen; t++) {
    const w = lossMaskData ? (lossMaskData[t] > 0 ? lossMaskData[t] : 0) : 1;
    activeWeight += w;
  }

  const gradLogits = computeGrad ? new Float32Array(seqLen * vocab) : undefined;
  if (activeWeight <= 0) {
    return { loss: 0, gradLogits };
  }

  for (let t = 0; t < seqLen; t++) {
    const tokenWeight = lossMaskData ? (lossMaskData[t] > 0 ? lossMaskData[t] : 0) : 1;
    if (tokenWeight <= 0) {
      continue;
    }

    const normWeight = tokenWeight / activeWeight;
    const rowStart = t * vocab;
    const targetId = Math.floor(targetData[t]);
    const safeTarget = Math.max(0, Math.min(targetId, vocab - 1));

    let maxLogit = logitsData[rowStart];
    for (let v = 1; v < vocab; v++) {
      if (logitsData[rowStart + v] > maxLogit) {
        maxLogit = logitsData[rowStart + v];
      }
    }

    let sumExp = 0;
    const exps = new Float32Array(vocab);
    for (let v = 0; v < vocab; v++) {
      const e = Math.exp(logitsData[rowStart + v] - maxLogit);
      exps[v] = e;
      sumExp += e;
    }

    const probTarget = exps[safeTarget] / sumExp;
    loss -= Math.log(Math.max(probTarget, 1e-9)) * normWeight;

    if (gradLogits) {
      for (let v = 0; v < vocab; v++) {
        const prob = exps[v] / sumExp;
        gradLogits[rowStart + v] = (prob - (v === safeTarget ? 1 : 0)) * normWeight;
      }
    }
  }

  return { loss, gradLogits };
}

export function lossToPerplexity(loss: number): number {
  return Math.exp(Math.min(20, Math.max(0, loss)));
}

export class TransformerLM {
  readonly config: TransformerConfig;
  readonly device: "cpu" | "engine";

  tokenEmbedding: Tensor;
  positionEmbedding: Tensor;
  layers: TransformerLayer[];
  finalNormGamma: Tensor;
  outputWeight: Tensor;

  constructor(
    config: TransformerConfig,
    device: "cpu" | "engine" = "engine"
  ) {
    if (config.embeddingWidth % config.attentionHeads !== 0) {
      throw new Error(
        `embeddingWidth (${config.embeddingWidth}) must be divisible by attentionHeads (${config.attentionHeads}).`
      );
    }

    this.config = {
      ...config,
      activation: config.activation ?? "gelu",
      rope: config.rope ?? true,
      ropeTheta: config.ropeTheta ?? 10000,
      tieEmbeddings: config.tieEmbeddings ?? true,
    };
    this.device = device;

    this.tokenEmbedding = Tensor.allocate(
      this.config.vocabSize,
      this.config.embeddingWidth
    );

    this.positionEmbedding = Tensor.allocate(
      this.config.rope ? 1 : this.config.contextLength,
      this.config.rope ? 1 : this.config.embeddingWidth
    );

    this.layers = [];
    for (let i = 0; i < this.config.layerCount; i++) {
      this.layers.push(new TransformerLayer(this.config, device));
    }

    this.finalNormGamma = Tensor.allocate(1, this.config.embeddingWidth);
    this.outputWeight = Tensor.allocate(
      this.config.tieEmbeddings ? 1 : this.config.embeddingWidth,
      this.config.tieEmbeddings ? 1 : this.config.vocabSize
    );

    this.initializeWeights();
  }

  private initializeWeights(): void {
    const embScale = 0.02;
    const projScale = 0.02 / Math.sqrt(2 * Math.max(1, this.config.layerCount));

    randomizeTensor(this.tokenEmbedding, embScale);
    if (!this.config.rope) {
      randomizeTensor(this.positionEmbedding, embScale);
    }

    for (const layer of this.layers) {
      layer.initializeWeights(embScale, projScale);
    }

    fillOnes(this.finalNormGamma);
    if (!this.config.tieEmbeddings) {
      randomizeTensor(this.outputWeight, embScale);
    }
  }

  private projectHiddenToLogits(hidden: Tensor): Tensor {
    const rows = hidden.rows;
    const vocab = this.config.vocabSize;
    const width = this.config.embeddingWidth;
    const logits = Tensor.allocate(rows, vocab);
    if (this.config.tieEmbeddings) {
      const tokT = Tensor.allocate(width, vocab);
      this.tokenEmbedding.transposeTo(tokT);
      hidden.matmulTo(tokT, logits);
      tokT.destroy();
    } else {
      hidden.matmulTo(this.outputWeight, logits);
    }
    return logits;
  }

  forward(
    inputIds: Tensor,
    returnLogits: boolean = true
  ): { hidden: Tensor; logits?: Tensor } {
    const result = this.forwardInternal(inputIds, returnLogits, false);
    return { hidden: result.hidden, logits: result.logits };
  }

  private forwardInternal(
    inputIds: Tensor,
    returnLogits: boolean,
    cacheActivations: boolean
  ): { hidden: Tensor; logits?: Tensor; cache?: ForwardCache } {
    const seqLen = inputIds.rows;
    const vocab = this.config.vocabSize;
    const width = this.config.embeddingWidth;

    if (!this.config.rope && seqLen > this.config.contextLength) {
      throw new Error(
        `Input sequence length ${seqLen} exceeds contextLength ${this.config.contextLength}.`
      );
    }

    const inputData = inputIds.download();
    const tokenEmbData = this.tokenEmbedding.download();
    const posEmbData = this.config.rope ? null : this.positionEmbedding.download();
    const combinedData = new Float32Array(seqLen * width);

    for (let t = 0; t < seqLen; t++) {
      const tokenId = Math.floor(inputData[t]);
      const safeTokenId = Math.max(0, Math.min(tokenId, vocab - 1));
      const tokenRowStart = safeTokenId * width;
      const posRowStart = t * width;

      if (posEmbData) {
        for (let d = 0; d < width; d++) {
          combinedData[posRowStart + d] =
            tokenEmbData[tokenRowStart + d] + posEmbData[posRowStart + d];
        }
      } else {
        for (let d = 0; d < width; d++) {
          combinedData[posRowStart + d] = tokenEmbData[tokenRowStart + d];
        }
      }
    }

    let hidden = Tensor.fromArray(combinedData, seqLen, width);
    const layerCaches: LayerCache[] = [];

    for (const layer of this.layers) {
      const { output, cache } = layer.forwardWithCache(hidden, cacheActivations);
      if (cacheActivations && cache) {
        layerCaches.push(cache);
      } else {
        hidden.destroy();
      }
      hidden = output;
    }

    const { output: finalHidden, rms: finalRms } = rmsNormForward(
      hidden,
      this.finalNormGamma
    );

    let logits: Tensor | undefined;
    if (returnLogits) {
      logits = this.projectHiddenToLogits(finalHidden);
    }

    if (cacheActivations) {
      return {
        hidden: finalHidden,
        logits,
        cache: {
          layerCaches,
          preFinalNorm: hidden,
          finalRms,
          finalHidden,
        },
      };
    }

    hidden.destroy();
    finalRms.destroy();
    return { hidden: finalHidden, logits };
  }

  computeLossAndGradients(
    inputIds: Tensor,
    targetIds: Tensor,
    lossMask?: Tensor
  ): {
    loss: number;
    grads: TransformerGradients;
  } {
    const seqLen = inputIds.rows;
    const vocab = this.config.vocabSize;

    const { logits, cache } = this.forwardInternal(inputIds, true, true);

    if (!logits || !cache) {
      throw new Error("Forward pass failed to produce logits or activation cache.");
    }

    const logitsData = logits.download();
    const targetData = targetIds.download();
    const lossMaskData = lossMask ? lossMask.download() : undefined;

    const { loss, gradLogits } = crossEntropyFromLogits(
      logitsData,
      targetData,
      seqLen,
      vocab,
      true,
      lossMaskData
    );

    const gradLogitsTensor = Tensor.fromArray(gradLogits!, seqLen, vocab);
    const grads = this.backwardWithCache(inputIds, gradLogitsTensor, cache);

    logits.destroy();
    gradLogitsTensor.destroy();
    this.destroyForwardCache(cache);

    return { loss, grads };
  }

  computeEvalLoss(inputIds: Tensor, targetIds: Tensor, lossMask?: Tensor): number {
    const seqLen = inputIds.rows;
    const vocab = this.config.vocabSize;

    const { hidden, logits } = this.forwardInternal(inputIds, true, false);
    if (!logits) {
      hidden.destroy();
      throw new Error("Forward pass failed to produce logits.");
    }

    const { loss } = crossEntropyFromLogits(
      logits.download(),
      targetIds.download(),
      seqLen,
      vocab,
      false,
      lossMask ? lossMask.download() : undefined
    );

    hidden.destroy();
    logits.destroy();
    return loss;
  }

  private destroyForwardCache(cache: ForwardCache): void {
    for (const lc of cache.layerCaches) {
      lc.input.destroy();
      lc.norm1.destroy();
      lc.rms1.destroy();
      lc.q.destroy();
      lc.k.destroy();
      lc.v.destroy();
      for (const prob of lc.attnProbs) {
        prob.destroy();
      }
      lc.attnConcat.destroy();
      lc.attnDropMask?.destroy();
      lc.residual1.destroy();
      lc.norm2.destroy();
      lc.rms2.destroy();
      lc.fc1Pre.destroy();
      lc.fc1Act.destroy();
      lc.ffnDropMask?.destroy();
    }
    cache.preFinalNorm.destroy();
    cache.finalRms.destroy();
    cache.finalHidden.destroy();
  }

  createKVCache(maxSeqLen = this.config.contextLength): TransformerKVCache {
    const safeMax = Math.max(1, maxSeqLen);
    return {
      maxSeqLen: safeMax,
      seqLen: 0,
      layers: this.layers.map(() => ({
        k: Tensor.allocate(safeMax, this.config.embeddingWidth),
        v: Tensor.allocate(safeMax, this.config.embeddingWidth),
      })),
    };
  }

  destroyKVCache(cache: TransformerKVCache): void {
    for (const lc of cache.layers) {
      lc.k.destroy();
      lc.v.destroy();
    }
    cache.layers = [];
    cache.seqLen = 0;
  }

  /**
   * Prefills KV cache for an initial token sequence. Returns logits for all rows
   * or only the last token (`[1, vocab]`) when `lastTokenOnly` is true.
   */
  prefillWithCache(
    inputIds: Tensor,
    cache: TransformerKVCache,
    lastTokenOnly = false
  ): Tensor {
    const seqLen = inputIds.rows;
    const vocab = this.config.vocabSize;
    const width = this.config.embeddingWidth;

    if (seqLen > cache.maxSeqLen) {
      throw new Error(`Prefill length ${seqLen} exceeds KV cache capacity ${cache.maxSeqLen}.`);
    }
    if (!this.config.rope && seqLen > this.config.contextLength) {
      throw new Error(`Prefill length ${seqLen} exceeds contextLength ${this.config.contextLength}.`);
    }

    const inputData = inputIds.download();
    const tokenEmbData = this.tokenEmbedding.download();
    const posEmbData = this.config.rope ? null : this.positionEmbedding.download();
    const combinedData = new Float32Array(seqLen * width);

    for (let t = 0; t < seqLen; t++) {
      const safeTokenId = Math.max(0, Math.min(Math.floor(inputData[t]), vocab - 1));
      const tokenRowStart = safeTokenId * width;
      const posRowStart = t * width;
      if (posEmbData) {
        for (let d = 0; d < width; d++) {
          combinedData[posRowStart + d] = tokenEmbData[tokenRowStart + d] + posEmbData[posRowStart + d];
        }
      } else {
        for (let d = 0; d < width; d++) {
          combinedData[posRowStart + d] = tokenEmbData[tokenRowStart + d];
        }
      }
    }

    let hidden = Tensor.fromArray(combinedData, seqLen, width);
    for (let i = 0; i < this.layers.length; i++) {
      const next = this.layers[i].forwardPrefillIntoKVCache(hidden, cache.layers[i]);
      hidden.destroy();
      hidden = next;
    }
    cache.seqLen = seqLen;

    const { output: finalHidden, rms: finalRms } = rmsNormForward(hidden, this.finalNormGamma);
    hidden.destroy();
    finalRms.destroy();

    if (lastTokenOnly) {
      const lastHidden = Tensor.allocate(1, width);
      finalHidden.sliceRowsTo(lastHidden, seqLen - 1);
      finalHidden.destroy();
      const logits = this.projectHiddenToLogits(lastHidden);
      lastHidden.destroy();
      return logits;
    }

    const logits = this.projectHiddenToLogits(finalHidden);
    finalHidden.destroy();
    return logits;
  }

  /**
   * Decodes a single next token using the populated KV cache (`O(T)` per step).
   */
  stepWithCache(tokenId: number, cache: TransformerKVCache): Tensor {
    const pos = cache.seqLen;
    if (pos >= cache.maxSeqLen) {
      throw new Error(`KV cache full (${pos}/${cache.maxSeqLen}).`);
    }
    if (!this.config.rope && pos >= this.config.contextLength) {
      throw new Error(`Position ${pos} exceeds contextLength ${this.config.contextLength}.`);
    }

    const vocab = this.config.vocabSize;
    const width = this.config.embeddingWidth;
    const safeTokenId = Math.max(0, Math.min(Math.floor(tokenId), vocab - 1));
    const singleData = new Float32Array(width);
    const tokenEmbRow = this.tokenEmbedding.download().subarray(
      safeTokenId * width,
      (safeTokenId + 1) * width
    );
    if (this.config.rope) {
      singleData.set(tokenEmbRow);
    } else {
      const posEmbRow = this.positionEmbedding.download().subarray(
        pos * width,
        (pos + 1) * width
      );
      for (let d = 0; d < width; d++) {
        singleData[d] = tokenEmbRow[d] + posEmbRow[d];
      }
    }

    let hidden = Tensor.fromArray(singleData, 1, width);
    for (let i = 0; i < this.layers.length; i++) {
      const next = this.layers[i].forwardStepWithKVCache(hidden, pos, cache.layers[i]);
      hidden.destroy();
      hidden = next;
    }
    cache.seqLen = pos + 1;

    const { output: finalHidden, rms: finalRms } = rmsNormForward(hidden, this.finalNormGamma);
    hidden.destroy();
    finalRms.destroy();

    const logits = this.projectHiddenToLogits(finalHidden);
    finalHidden.destroy();
    return logits;
  }

  zeroGradients(): TransformerGradients {
    const width = this.config.embeddingWidth;
    return {
      tokenEmbedding: Tensor.allocate(this.config.vocabSize, width),
      positionEmbedding: Tensor.allocate(
        this.config.rope ? 1 : this.config.contextLength,
        this.config.rope ? 1 : width
      ),
      layers: this.layers.map((layer) => layer.zeroGradients()),
      finalNormGamma: Tensor.allocate(1, width),
      outputWeight: Tensor.allocate(
        this.config.tieEmbeddings ? 1 : width,
        this.config.tieEmbeddings ? 1 : this.config.vocabSize
      ),
    };
  }

  private backwardWithCache(
    inputIds: Tensor,
    gradLogits: Tensor,
    cache: ForwardCache
  ): TransformerGradients {
    const seqLen = inputIds.rows;
    const width = this.config.embeddingWidth;
    const vocab = this.config.vocabSize;

    const grads = this.zeroGradients();

    // Output projection backward
    const gradFinalHidden = Tensor.allocate(seqLen, width);
    if (this.config.tieEmbeddings) {
      // logits = finalHidden * tokenEmbedding^T
      // => d(tokenEmbedding) += gradLogits^T * finalHidden
      // => d(finalHidden) = gradLogits * tokenEmbedding
      grads.tokenEmbedding.backwardTo(gradLogits, cache.finalHidden);
      gradLogits.matmulTo(this.tokenEmbedding, gradFinalHidden);
    } else {
      grads.outputWeight.backwardTo(cache.finalHidden, gradLogits);
      gradFinalHidden.gradInputTo(this.outputWeight, gradLogits);
    }

    // Final RMSNorm backward
    let gradHidden = rmsNormBackward(
      cache.preFinalNorm,
      this.finalNormGamma,
      cache.finalRms,
      gradFinalHidden,
      grads.finalNormGamma
    );
    gradFinalHidden.destroy();

    // Transformer blocks backward in reverse order
    for (let i = this.layers.length - 1; i >= 0; i--) {
      const nextGrad = this.layers[i].backwardWithCache(
        gradHidden,
        grads.layers[i],
        cache.layerCaches[i]
      );
      gradHidden.destroy();
      gradHidden = nextGrad;
    }

    // Embedding gradients
    const gradHiddenData = gradHidden.download();
    const inputData = inputIds.download();
    const tokenGradData = grads.tokenEmbedding.download();
    const posGradData = this.config.rope ? null : grads.positionEmbedding.download();

    for (let t = 0; t < seqLen; t++) {
      const tokenId = Math.floor(inputData[t]);
      const safeTokenId = Math.max(0, Math.min(tokenId, vocab - 1));
      const rowStart = t * width;
      const tokenRowStart = safeTokenId * width;

      if (posGradData) {
        for (let d = 0; d < width; d++) {
          const g = gradHiddenData[rowStart + d];
          tokenGradData[tokenRowStart + d] += g;
          posGradData[rowStart + d] += g;
        }
      } else {
        for (let d = 0; d < width; d++) {
          tokenGradData[tokenRowStart + d] += gradHiddenData[rowStart + d];
        }
      }
    }

    grads.tokenEmbedding.upload(tokenGradData);
    if (posGradData) {
      grads.positionEmbedding.upload(posGradData);
    }
    gradHidden.destroy();

    return grads;
  }

  accumulateGradients(
    target: TransformerGradients,
    addition: TransformerGradients,
    scale = 1.0
  ): void {
    const addScaled = (dst: Tensor, src: Tensor) => {
      if (scale === 1.0) {
        dst.addInPlace(src);
      } else {
        const tmp = Tensor.allocate(src.rows, src.cols);
        tmp.copyFrom(src);
        tmp.scaleInPlace(scale);
        dst.addInPlace(tmp);
        tmp.destroy();
      }
    };

    addScaled(target.tokenEmbedding, addition.tokenEmbedding);
    if (!this.config.rope) {
      addScaled(target.positionEmbedding, addition.positionEmbedding);
    }
    addScaled(target.finalNormGamma, addition.finalNormGamma);
    if (!this.config.tieEmbeddings) {
      addScaled(target.outputWeight, addition.outputWeight);
    }

    for (let i = 0; i < this.layers.length; i++) {
      const dLayer = target.layers[i];
      const sLayer = addition.layers[i];
      addScaled(dLayer.ln1Gamma, sLayer.ln1Gamma);
      addScaled(dLayer.qWeight, sLayer.qWeight);
      addScaled(dLayer.kWeight, sLayer.kWeight);
      addScaled(dLayer.vWeight, sLayer.vWeight);
      addScaled(dLayer.oWeight, sLayer.oWeight);
      addScaled(dLayer.ln2Gamma, sLayer.ln2Gamma);
      addScaled(dLayer.fc1Weight, sLayer.fc1Weight);
      addScaled(dLayer.fc2Weight, sLayer.fc2Weight);
    }
  }

  applyGradients(
    grads: TransformerGradients,
    learningRate: number
  ): void {
    this.tokenEmbedding.optimizerStep(grads.tokenEmbedding, learningRate);
    if (!this.config.rope) {
      this.positionEmbedding.optimizerStep(grads.positionEmbedding, learningRate);
    }
    this.finalNormGamma.optimizerStep(grads.finalNormGamma, learningRate);
    if (!this.config.tieEmbeddings) {
      this.outputWeight.optimizerStep(grads.outputWeight, learningRate);
    }

    for (let i = 0; i < this.layers.length; i++) {
      this.layers[i].applyGradients(grads.layers[i], learningRate);
    }
  }

  static createAdamWState(): AdamWState {
    return {
      step: 0,
      moments: new Map(),
    };
  }

  static destroyAdamWState(state: AdamWState): void {
    for (const moment of state.moments.values()) {
      moment.m.destroy();
      moment.v.destroy();
    }
    state.moments.clear();
  }

  applyAdamW(
    grads: TransformerGradients,
    state: AdamWState,
    learningRate: number,
    options: {
      beta1?: number;
      beta2?: number;
      eps?: number;
      weightDecay?: number;
      maxGradNorm?: number;
    } = {}
  ): void {
    const beta1 = options.beta1 ?? 0.9;
    const beta2 = options.beta2 ?? 0.999;
    const eps = options.eps ?? 1e-8;
    const weightDecay = options.weightDecay ?? 0.01;
    const maxGradNorm = options.maxGradNorm ?? 1.0;

    const namedParams: Array<{
      key: string;
      param: Tensor;
      grad: Tensor;
      decay: boolean;
    }> = [
      { key: "tokenEmbedding", param: this.tokenEmbedding, grad: grads.tokenEmbedding, decay: false },
      ...(this.config.rope
        ? []
        : [{ key: "positionEmbedding", param: this.positionEmbedding, grad: grads.positionEmbedding, decay: false }]),
      { key: "finalNormGamma", param: this.finalNormGamma, grad: grads.finalNormGamma, decay: false },
      ...(this.config.tieEmbeddings
        ? []
        : [{ key: "outputWeight", param: this.outputWeight, grad: grads.outputWeight, decay: true }]),
    ];

    for (let i = 0; i < this.layers.length; i++) {
      const layer = this.layers[i];
      const lGrad = grads.layers[i];
      namedParams.push(
        { key: `l${i}.ln1Gamma`, param: layer.ln1Gamma, grad: lGrad.ln1Gamma, decay: false },
        { key: `l${i}.qWeight`, param: layer.qWeight, grad: lGrad.qWeight, decay: true },
        { key: `l${i}.kWeight`, param: layer.kWeight, grad: lGrad.kWeight, decay: true },
        { key: `l${i}.vWeight`, param: layer.vWeight, grad: lGrad.vWeight, decay: true },
        { key: `l${i}.oWeight`, param: layer.oWeight, grad: lGrad.oWeight, decay: true },
        { key: `l${i}.ln2Gamma`, param: layer.ln2Gamma, grad: lGrad.ln2Gamma, decay: false },
        { key: `l${i}.fc1Weight`, param: layer.fc1Weight, grad: lGrad.fc1Weight, decay: true },
        { key: `l${i}.fc2Weight`, param: layer.fc2Weight, grad: lGrad.fc2Weight, decay: true }
      );
    }

    let normSq = 0;
    for (const item of namedParams) {
      normSq += item.grad.sumSq();
    }
    const globalNorm = Math.sqrt(normSq);
    const clipScale =
      maxGradNorm > 0 && globalNorm > maxGradNorm ? maxGradNorm / globalNorm : 1.0;

    state.step += 1;
    const invBc1 = 1 / (1 - Math.pow(beta1, state.step));
    const invBc2 = 1 / (1 - Math.pow(beta2, state.step));

    for (const item of namedParams) {
      let moment = state.moments.get(item.key);
      if (!moment) {
        moment = {
          m: Tensor.allocate(item.param.rows, item.param.cols),
          v: Tensor.allocate(item.param.rows, item.param.cols),
        };
        state.moments.set(item.key, moment);
      }

      item.param.adamWStep(
        item.grad,
        moment.m,
        moment.v,
        learningRate,
        beta1,
        beta2,
        eps,
        item.decay ? weightDecay : 0,
        clipScale,
        invBc1,
        invBc2
      );
    }
  }

  destroyGradients(grads: TransformerGradients): void {
    grads.tokenEmbedding.destroy();
    grads.positionEmbedding.destroy();
    grads.finalNormGamma.destroy();
    grads.outputWeight.destroy();

    for (const layerGrad of grads.layers) {
      layerGrad.ln1Gamma.destroy();
      layerGrad.qWeight.destroy();
      layerGrad.kWeight.destroy();
      layerGrad.vWeight.destroy();
      layerGrad.oWeight.destroy();
      layerGrad.ln2Gamma.destroy();
      layerGrad.fc1Weight.destroy();
      layerGrad.fc2Weight.destroy();
    }
  }

  saveCheckpoint(directory: string): void {
    fs.mkdirSync(directory, { recursive: true });

    const configPath = path.join(directory, "config.json");
    fs.writeFileSync(
      configPath,
      JSON.stringify(this.config, null, 2),
      "utf8"
    );

    const weightsDir = path.join(directory, "weights");
    fs.mkdirSync(weightsDir, { recursive: true });

    saveTensorFile(path.join(weightsDir, "token_embedding.bin"), this.tokenEmbedding);
    if (!this.config.rope) {
      saveTensorFile(path.join(weightsDir, "position_embedding.bin"), this.positionEmbedding);
    }
    saveTensorFile(path.join(weightsDir, "final_norm_gamma.bin"), this.finalNormGamma);

    for (let i = 0; i < this.layers.length; i++) {
      this.layers[i].saveWeights(path.join(weightsDir, `layer_${i}`));
    }

    if (!this.config.tieEmbeddings) {
      saveTensorFile(path.join(weightsDir, "output_weight.bin"), this.outputWeight);
    }
  }

  static loadCheckpoint(directory: string): TransformerLM {
    const configPath = path.join(directory, "config.json");
    const config = JSON.parse(
      fs.readFileSync(configPath, "utf8")
    ) as TransformerConfig;
    if (!config.activation) {
      config.activation = "leaky_relu";
    }
    if (config.rope === undefined) {
      config.rope = false;
    }
    if (config.tieEmbeddings === undefined) {
      config.tieEmbeddings = false;
    }

    const model = new TransformerLM(config);
    const weightsDir = path.join(directory, "weights");

    loadTensorFile(path.join(weightsDir, "token_embedding.bin"), model.tokenEmbedding);
    if (!config.rope) {
      loadTensorFile(path.join(weightsDir, "position_embedding.bin"), model.positionEmbedding);
    }

    const finalNormPath = path.join(weightsDir, "final_norm_gamma.bin");
    if (fs.existsSync(finalNormPath)) {
      loadTensorFile(finalNormPath, model.finalNormGamma);
    }

    for (let i = 0; i < model.layers.length; i++) {
      model.layers[i].loadWeights(path.join(weightsDir, `layer_${i}`));
    }

    if (!config.tieEmbeddings) {
      loadTensorFile(path.join(weightsDir, "output_weight.bin"), model.outputWeight);
    }

    return model;
  }

  destroy(): void {
    this.tokenEmbedding.destroy();
    this.positionEmbedding.destroy();
    this.finalNormGamma.destroy();

    for (const layer of this.layers) {
      layer.destroy();
    }

    this.outputWeight.destroy();
  }
}

class TransformerLayer {
  readonly config: TransformerConfig;
  readonly device: "cpu" | "engine";

  ln1Gamma: Tensor;
  qWeight: Tensor;
  kWeight: Tensor;
  vWeight: Tensor;
  oWeight: Tensor;

  ln2Gamma: Tensor;
  fc1Weight: Tensor;
  fc2Weight: Tensor;

  constructor(config: TransformerConfig, device: "cpu" | "engine") {
    this.config = config;
    this.device = device;

    const width = config.embeddingWidth;

    this.ln1Gamma = Tensor.allocate(1, width);
    this.qWeight = Tensor.allocate(width, width);
    this.kWeight = Tensor.allocate(width, width);
    this.vWeight = Tensor.allocate(width, width);
    this.oWeight = Tensor.allocate(width, width);

    this.ln2Gamma = Tensor.allocate(1, width);
    this.fc1Weight = Tensor.allocate(width, config.feedForwardWidth);
    this.fc2Weight = Tensor.allocate(config.feedForwardWidth, width);
  }

  initializeWeights(scale: number, projScale: number): void {
    fillOnes(this.ln1Gamma);
    randomizeTensor(this.qWeight, scale);
    randomizeTensor(this.kWeight, scale);
    randomizeTensor(this.vWeight, scale);
    randomizeTensor(this.oWeight, projScale);

    fillOnes(this.ln2Gamma);
    randomizeTensor(this.fc1Weight, scale);
    randomizeTensor(this.fc2Weight, projScale);
  }

  forward(input: Tensor): Tensor {
    return this.forwardWithCache(input, false).output;
  }

  forwardWithCache(
    input: Tensor,
    cacheActivations: boolean
  ): { output: Tensor; cache?: LayerCache } {
    const seqLen = input.rows;
    const width = this.config.embeddingWidth;
    const heads = this.config.attentionHeads;
    const headWidth = Math.floor(width / heads);
    const invSqrtD = 1 / Math.sqrt(headWidth);

    const { output: norm1, rms: rms1 } = rmsNormForward(input, this.ln1Gamma);

    const q = Tensor.allocate(seqLen, width);
    const k = Tensor.allocate(seqLen, width);
    const v = Tensor.allocate(seqLen, width);

    norm1.matmulTo(this.qWeight, q);
    norm1.matmulTo(this.kWeight, k);
    norm1.matmulTo(this.vWeight, v);

    const attnConcat = Tensor.allocate(seqLen, width);
    const attnProbs: Tensor[] = [];

    for (let h = 0; h < heads; h++) {
      const headStart = h * headWidth;

      const qHead = Tensor.allocate(seqLen, headWidth);
      const kHead = Tensor.allocate(seqLen, headWidth);
      const vHead = Tensor.allocate(seqLen, headWidth);
      q.sliceColsTo(qHead, headStart);
      k.sliceColsTo(kHead, headStart);
      v.sliceColsTo(vHead, headStart);

      if (this.config.rope) {
        const theta = this.config.ropeTheta ?? 10000;
        qHead.ropeForwardInPlace(0, theta);
        kHead.ropeForwardInPlace(0, theta);
        if (cacheActivations) {
          q.pasteColsFrom(qHead, headStart);
          k.pasteColsFrom(kHead, headStart);
        }
      }

      const kHeadT = Tensor.allocate(headWidth, seqLen);
      kHead.transposeTo(kHeadT);

      const scoresHead = Tensor.allocate(seqLen, seqLen);
      qHead.matmulTo(kHeadT, scoresHead);
      scoresHead.scaleInPlace(invSqrtD);
      scoresHead.applyCausalMask();
      scoresHead.rowSoftmax();

      const attnOutHead = Tensor.allocate(seqLen, headWidth);
      scoresHead.matmulTo(vHead, attnOutHead);

      attnConcat.pasteColsFrom(attnOutHead, headStart);

      qHead.destroy();
      kHead.destroy();
      vHead.destroy();
      kHeadT.destroy();
      attnOutHead.destroy();

      if (cacheActivations) {
        attnProbs.push(scoresHead);
      } else {
        scoresHead.destroy();
      }
    }

    const attnProj = Tensor.allocate(seqLen, width);
    attnConcat.matmulTo(this.oWeight, attnProj);
    const attnDropMask = cacheActivations
      ? applyInvertedDropout(attnProj, this.config.dropout)
      : undefined;

    const residual1 = Tensor.allocate(seqLen, width);
    residual1.copyFrom(input);
    residual1.addInPlace(attnProj);
    attnProj.destroy();

    const { output: norm2, rms: rms2 } = rmsNormForward(residual1, this.ln2Gamma);

    const fc1Pre = Tensor.allocate(seqLen, this.config.feedForwardWidth);
    norm2.matmulTo(this.fc1Weight, fc1Pre);

    const fc1Act = Tensor.allocate(seqLen, this.config.feedForwardWidth);
    fc1Act.copyFrom(fc1Pre);
    if ((this.config.activation ?? "gelu") === "gelu") {
      fc1Act.gelu();
    } else {
      fc1Act.relu();
    }

    const fc2 = Tensor.allocate(seqLen, width);
    fc1Act.matmulTo(this.fc2Weight, fc2);
    const ffnDropMask = cacheActivations
      ? applyInvertedDropout(fc2, this.config.dropout)
      : undefined;

    const output = Tensor.allocate(seqLen, width);
    output.copyFrom(residual1);
    output.addInPlace(fc2);
    fc2.destroy();

    if (cacheActivations) {
      return {
        output,
        cache: {
          input,
          norm1,
          rms1,
          q,
          k,
          v,
          attnProbs,
          attnConcat,
          attnDropMask,
          residual1,
          norm2,
          rms2,
          fc1Pre,
          fc1Act,
          ffnDropMask,
        },
      };
    }

    norm1.destroy();
    rms1.destroy();
    q.destroy();
    k.destroy();
    v.destroy();
    attnConcat.destroy();
    residual1.destroy();
    norm2.destroy();
    rms2.destroy();
    fc1Pre.destroy();
    fc1Act.destroy();

    return { output };
  }

  forwardPrefillIntoKVCache(
    input: Tensor,
    kvCache: { k: Tensor; v: Tensor }
  ): Tensor {
    const seqLen = input.rows;
    const width = this.config.embeddingWidth;
    const heads = this.config.attentionHeads;
    const headWidth = Math.floor(width / heads);
    const invSqrtD = 1 / Math.sqrt(headWidth);
    const theta = this.config.ropeTheta ?? 10000;

    const { output: norm1, rms: rms1 } = rmsNormForward(input, this.ln1Gamma);

    const q = Tensor.allocate(seqLen, width);
    const k = Tensor.allocate(seqLen, width);
    const v = Tensor.allocate(seqLen, width);

    norm1.matmulTo(this.qWeight, q);
    norm1.matmulTo(this.kWeight, k);
    norm1.matmulTo(this.vWeight, v);

    const attnConcat = Tensor.allocate(seqLen, width);

    for (let h = 0; h < heads; h++) {
      const headStart = h * headWidth;
      const qHead = Tensor.allocate(seqLen, headWidth);
      const kHead = Tensor.allocate(seqLen, headWidth);
      const vHead = Tensor.allocate(seqLen, headWidth);
      q.sliceColsTo(qHead, headStart);
      k.sliceColsTo(kHead, headStart);
      v.sliceColsTo(vHead, headStart);

      if (this.config.rope) {
        qHead.ropeForwardInPlace(0, theta);
        kHead.ropeForwardInPlace(0, theta);
        k.pasteColsFrom(kHead, headStart);
      }

      const kHeadT = Tensor.allocate(headWidth, seqLen);
      kHead.transposeTo(kHeadT);

      const scoresHead = Tensor.allocate(seqLen, seqLen);
      qHead.matmulTo(kHeadT, scoresHead);
      scoresHead.scaleInPlace(invSqrtD);
      scoresHead.applyCausalMask();
      scoresHead.rowSoftmax();

      const attnOutHead = Tensor.allocate(seqLen, headWidth);
      scoresHead.matmulTo(vHead, attnOutHead);
      attnConcat.pasteColsFrom(attnOutHead, headStart);

      qHead.destroy();
      kHead.destroy();
      vHead.destroy();
      kHeadT.destroy();
      scoresHead.destroy();
      attnOutHead.destroy();
    }

    kvCache.k.pasteRowsFrom(k, 0);
    kvCache.v.pasteRowsFrom(v, 0);

    const attnProj = Tensor.allocate(seqLen, width);
    attnConcat.matmulTo(this.oWeight, attnProj);

    const residual1 = Tensor.allocate(seqLen, width);
    residual1.copyFrom(input);
    residual1.addInPlace(attnProj);

    const { output: norm2, rms: rms2 } = rmsNormForward(residual1, this.ln2Gamma);
    const fc1 = Tensor.allocate(seqLen, this.config.feedForwardWidth);
    norm2.matmulTo(this.fc1Weight, fc1);
    if ((this.config.activation ?? "gelu") === "gelu") {
      fc1.gelu();
    } else {
      fc1.relu();
    }

    const fc2 = Tensor.allocate(seqLen, width);
    fc1.matmulTo(this.fc2Weight, fc2);

    const output = Tensor.allocate(seqLen, width);
    output.copyFrom(residual1);
    output.addInPlace(fc2);

    norm1.destroy();
    rms1.destroy();
    q.destroy();
    k.destroy();
    v.destroy();
    attnConcat.destroy();
    attnProj.destroy();
    residual1.destroy();
    norm2.destroy();
    rms2.destroy();
    fc1.destroy();
    fc2.destroy();
    return output;
  }

  forwardStepWithKVCache(
    input1: Tensor,
    pos: number,
    kvCache: { k: Tensor; v: Tensor }
  ): Tensor {
    const width = this.config.embeddingWidth;
    const heads = this.config.attentionHeads;
    const headWidth = Math.floor(width / heads);
    const invSqrtD = 1 / Math.sqrt(headWidth);
    const totalLen = pos + 1;
    const theta = this.config.ropeTheta ?? 10000;

    const { output: norm1, rms: rms1 } = rmsNormForward(input1, this.ln1Gamma);

    const q1 = Tensor.allocate(1, width);
    const k1 = Tensor.allocate(1, width);
    const v1 = Tensor.allocate(1, width);

    norm1.matmulTo(this.qWeight, q1);
    norm1.matmulTo(this.kWeight, k1);
    norm1.matmulTo(this.vWeight, v1);

    if (this.config.rope) {
      for (let h = 0; h < heads; h++) {
        const headStart = h * headWidth;
        const qHead1 = Tensor.allocate(1, headWidth);
        const kHead1 = Tensor.allocate(1, headWidth);
        q1.sliceColsTo(qHead1, headStart);
        k1.sliceColsTo(kHead1, headStart);
        qHead1.ropeForwardInPlace(pos, theta);
        kHead1.ropeForwardInPlace(pos, theta);
        q1.pasteColsFrom(qHead1, headStart);
        k1.pasteColsFrom(kHead1, headStart);
        qHead1.destroy();
        kHead1.destroy();
      }
    }

    kvCache.k.pasteRowsFrom(k1, pos);
    kvCache.v.pasteRowsFrom(v1, pos);

    const kPrefix = Tensor.allocate(totalLen, width);
    const vPrefix = Tensor.allocate(totalLen, width);
    kvCache.k.sliceRowsTo(kPrefix, 0);
    kvCache.v.sliceRowsTo(vPrefix, 0);

    const attnConcat = Tensor.allocate(1, width);

    for (let h = 0; h < heads; h++) {
      const headStart = h * headWidth;
      const qHead1 = Tensor.allocate(1, headWidth);
      const kHeadAll = Tensor.allocate(totalLen, headWidth);
      const vHeadAll = Tensor.allocate(totalLen, headWidth);

      q1.sliceColsTo(qHead1, headStart);
      kPrefix.sliceColsTo(kHeadAll, headStart);
      vPrefix.sliceColsTo(vHeadAll, headStart);

      const kHeadAllT = Tensor.allocate(headWidth, totalLen);
      kHeadAll.transposeTo(kHeadAllT);

      const scoresHead = Tensor.allocate(1, totalLen);
      qHead1.matmulTo(kHeadAllT, scoresHead);
      scoresHead.scaleInPlace(invSqrtD);
      scoresHead.rowSoftmax();

      const attnOutHead = Tensor.allocate(1, headWidth);
      scoresHead.matmulTo(vHeadAll, attnOutHead);
      attnConcat.pasteColsFrom(attnOutHead, headStart);

      qHead1.destroy();
      kHeadAll.destroy();
      vHeadAll.destroy();
      kHeadAllT.destroy();
      scoresHead.destroy();
      attnOutHead.destroy();
    }

    const attnProj = Tensor.allocate(1, width);
    attnConcat.matmulTo(this.oWeight, attnProj);

    const residual1 = Tensor.allocate(1, width);
    residual1.copyFrom(input1);
    residual1.addInPlace(attnProj);

    const { output: norm2, rms: rms2 } = rmsNormForward(residual1, this.ln2Gamma);
    const fc1 = Tensor.allocate(1, this.config.feedForwardWidth);
    norm2.matmulTo(this.fc1Weight, fc1);
    if ((this.config.activation ?? "gelu") === "gelu") {
      fc1.gelu();
    } else {
      fc1.relu();
    }

    const fc2 = Tensor.allocate(1, width);
    fc1.matmulTo(this.fc2Weight, fc2);

    const output = Tensor.allocate(1, width);
    output.copyFrom(residual1);
    output.addInPlace(fc2);

    norm1.destroy();
    rms1.destroy();
    q1.destroy();
    k1.destroy();
    v1.destroy();
    kPrefix.destroy();
    vPrefix.destroy();
    attnConcat.destroy();
    attnProj.destroy();
    residual1.destroy();
    norm2.destroy();
    rms2.destroy();
    fc1.destroy();
    fc2.destroy();
    return output;
  }

  backwardWithCache(
    gradOutput: Tensor,
    grads: LayerGradients,
    cache: LayerCache
  ): Tensor {
    const seqLen = gradOutput.rows;
    const width = this.config.embeddingWidth;
    const heads = this.config.attentionHeads;
    const headWidth = Math.floor(width / heads);
    const invSqrtD = 1 / Math.sqrt(headWidth);

    // 1. FFN residual branch: output = residual1 + fc2
    const gradResidual1 = Tensor.allocate(seqLen, width);
    gradResidual1.copyFrom(gradOutput);

    const gradFc2 = Tensor.allocate(seqLen, width);
    gradFc2.copyFrom(gradOutput);
    if (cache.ffnDropMask) {
      gradFc2.mulInPlace(cache.ffnDropMask);
    }

    grads.fc2Weight.backwardTo(cache.fc1Act, gradFc2);

    const gradFc1 = Tensor.allocate(seqLen, this.config.feedForwardWidth);
    gradFc1.gradInputTo(this.fc2Weight, gradFc2);
    gradFc2.destroy();

    if ((this.config.activation ?? "gelu") === "gelu") {
      gradFc1.geluBackwardFrom(cache.fc1Pre);
    } else {
      gradFc1.reluBackwardFrom(cache.fc1Act);
    }

    grads.fc1Weight.backwardTo(cache.norm2, gradFc1);

    const gradNorm2 = Tensor.allocate(seqLen, width);
    gradNorm2.gradInputTo(this.fc1Weight, gradFc1);
    gradFc1.destroy();

    const gradFromNorm2 = rmsNormBackward(
      cache.residual1,
      this.ln2Gamma,
      cache.rms2,
      gradNorm2,
      grads.ln2Gamma
    );
    gradNorm2.destroy();

    gradResidual1.addInPlace(gradFromNorm2);
    gradFromNorm2.destroy();

    // 2. Attention residual branch: residual1 = input + attnProj
    const gradInput = Tensor.allocate(seqLen, width);
    gradInput.copyFrom(gradResidual1);

    if (cache.attnDropMask) {
      gradResidual1.mulInPlace(cache.attnDropMask);
    }

    grads.oWeight.backwardTo(cache.attnConcat, gradResidual1);

    const gradAttnConcat = Tensor.allocate(seqLen, width);
    gradAttnConcat.gradInputTo(this.oWeight, gradResidual1);
    gradResidual1.destroy();

    // 3. Multi-head self-attention backward (pure native slices, zero JS copies)
    const gradQ = Tensor.allocate(seqLen, width);
    const gradK = Tensor.allocate(seqLen, width);
    const gradV = Tensor.allocate(seqLen, width);

    for (let h = 0; h < heads; h++) {
      const headStart = h * headWidth;
      const probsHead = cache.attnProbs[h];

      const qHead = Tensor.allocate(seqLen, headWidth);
      const kHead = Tensor.allocate(seqLen, headWidth);
      const vHead = Tensor.allocate(seqLen, headWidth);
      const gradAttnOutHead = Tensor.allocate(seqLen, headWidth);

      cache.q.sliceColsTo(qHead, headStart);
      cache.k.sliceColsTo(kHead, headStart);
      cache.v.sliceColsTo(vHead, headStart);
      gradAttnConcat.sliceColsTo(gradAttnOutHead, headStart);

      // attnOutHead = probsHead * vHead
      const gradProbsHead = Tensor.allocate(seqLen, seqLen);
      gradProbsHead.gradInputTo(vHead, gradAttnOutHead);

      const gradVHead = Tensor.allocate(seqLen, headWidth);
      gradVHead.backwardTo(probsHead, gradAttnOutHead);

      // Softmax & causal mask & scale backward
      gradProbsHead.rowSoftmaxBackwardFrom(probsHead);
      gradProbsHead.scaleInPlace(invSqrtD);

      // scoresHead = qHead * kHead^T
      const gradQHead = Tensor.allocate(seqLen, headWidth);
      gradProbsHead.matmulTo(kHead, gradQHead);

      const gradKHead = Tensor.allocate(seqLen, headWidth);
      gradKHead.backwardTo(gradProbsHead, qHead);

      if (this.config.rope) {
        const theta = this.config.ropeTheta ?? 10000;
        gradQHead.ropeBackwardInPlace(0, theta);
        gradKHead.ropeBackwardInPlace(0, theta);
      }

      gradQ.pasteColsFrom(gradQHead, headStart);
      gradK.pasteColsFrom(gradKHead, headStart);
      gradV.pasteColsFrom(gradVHead, headStart);

      qHead.destroy();
      kHead.destroy();
      vHead.destroy();
      gradAttnOutHead.destroy();
      gradProbsHead.destroy();
      gradQHead.destroy();
      gradKHead.destroy();
      gradVHead.destroy();
    }

    gradAttnConcat.destroy();

    grads.qWeight.backwardTo(cache.norm1, gradQ);
    grads.kWeight.backwardTo(cache.norm1, gradK);
    grads.vWeight.backwardTo(cache.norm1, gradV);

    const gradNorm1 = Tensor.allocate(seqLen, width);
    const gradNorm1Part = Tensor.allocate(seqLen, width);

    gradNorm1.gradInputTo(this.qWeight, gradQ);
    gradNorm1Part.gradInputTo(this.kWeight, gradK);
    gradNorm1.addInPlace(gradNorm1Part);
    gradNorm1Part.gradInputTo(this.vWeight, gradV);
    gradNorm1.addInPlace(gradNorm1Part);

    gradNorm1Part.destroy();
    gradQ.destroy();
    gradK.destroy();
    gradV.destroy();

    const gradFromNorm1 = rmsNormBackward(
      cache.input,
      this.ln1Gamma,
      cache.rms1,
      gradNorm1,
      grads.ln1Gamma
    );
    gradNorm1.destroy();

    gradInput.addInPlace(gradFromNorm1);
    gradFromNorm1.destroy();

    return gradInput;
  }

  zeroGradients(): LayerGradients {
    const width = this.config.embeddingWidth;

    return {
      ln1Gamma: Tensor.allocate(1, width),
      qWeight: Tensor.allocate(width, width),
      kWeight: Tensor.allocate(width, width),
      vWeight: Tensor.allocate(width, width),
      oWeight: Tensor.allocate(width, width),
      ln2Gamma: Tensor.allocate(1, width),
      fc1Weight: Tensor.allocate(width, this.config.feedForwardWidth),
      fc2Weight: Tensor.allocate(this.config.feedForwardWidth, width),
    };
  }

  applyGradients(grads: LayerGradients, learningRate: number): void {
    this.ln1Gamma.optimizerStep(grads.ln1Gamma, learningRate);
    this.qWeight.optimizerStep(grads.qWeight, learningRate);
    this.kWeight.optimizerStep(grads.kWeight, learningRate);
    this.vWeight.optimizerStep(grads.vWeight, learningRate);
    this.oWeight.optimizerStep(grads.oWeight, learningRate);
    this.ln2Gamma.optimizerStep(grads.ln2Gamma, learningRate);
    this.fc1Weight.optimizerStep(grads.fc1Weight, learningRate);
    this.fc2Weight.optimizerStep(grads.fc2Weight, learningRate);
  }

  saveWeights(prefix: string): void {
    fs.mkdirSync(prefix, { recursive: true });
    saveTensorFile(path.join(prefix, "ln1_gamma.bin"), this.ln1Gamma);
    saveTensorFile(path.join(prefix, "q_weight.bin"), this.qWeight);
    saveTensorFile(path.join(prefix, "k_weight.bin"), this.kWeight);
    saveTensorFile(path.join(prefix, "v_weight.bin"), this.vWeight);
    saveTensorFile(path.join(prefix, "o_weight.bin"), this.oWeight);
    saveTensorFile(path.join(prefix, "ln2_gamma.bin"), this.ln2Gamma);
    saveTensorFile(path.join(prefix, "fc1_weight.bin"), this.fc1Weight);
    saveTensorFile(path.join(prefix, "fc2_weight.bin"), this.fc2Weight);
  }

  loadWeights(prefix: string): void {
    const ln1Path = path.join(prefix, "ln1_gamma.bin");
    if (fs.existsSync(ln1Path)) {
      loadTensorFile(ln1Path, this.ln1Gamma);
    }
    loadTensorFile(path.join(prefix, "q_weight.bin"), this.qWeight);
    loadTensorFile(path.join(prefix, "k_weight.bin"), this.kWeight);
    loadTensorFile(path.join(prefix, "v_weight.bin"), this.vWeight);
    loadTensorFile(path.join(prefix, "o_weight.bin"), this.oWeight);

    const ln2Path = path.join(prefix, "ln2_gamma.bin");
    if (fs.existsSync(ln2Path)) {
      loadTensorFile(ln2Path, this.ln2Gamma);
    }
    loadTensorFile(path.join(prefix, "fc1_weight.bin"), this.fc1Weight);
    loadTensorFile(path.join(prefix, "fc2_weight.bin"), this.fc2Weight);
  }

  destroy(): void {
    this.ln1Gamma.destroy();
    this.qWeight.destroy();
    this.kWeight.destroy();
    this.vWeight.destroy();
    this.oWeight.destroy();
    this.ln2Gamma.destroy();
    this.fc1Weight.destroy();
    this.fc2Weight.destroy();
  }
}

export function topKSample(
  logits: Float32Array,
  temperature = 0.5,
  topK = 10,
  tokenizer?: Pick<Tokenizer, "padId" | "unkId" | "bosId" | "eosId">,
  topP = 0.9,
  repetitionPenalty = 1.15,
  recentTokenIds?: number[],
  suppressEos = false
): number {
  const safeTemp = Math.max(0.05, temperature);
  const recentSet =
    recentTokenIds && repetitionPenalty > 1.0
      ? new Set(recentTokenIds.slice(-32))
      : undefined;

  const candidates: Array<{ id: number; logit: number }> = [];

  for (let i = 0; i < logits.length; i++) {
    if (
      tokenizer &&
      (i === tokenizer.padId ||
        i === tokenizer.unkId ||
        i === tokenizer.bosId ||
        (suppressEos && i === tokenizer.eosId))
    ) {
      continue;
    }

    let val = logits[i];
    if (recentSet && recentSet.has(i)) {
      val = val > 0 ? val / repetitionPenalty : val * repetitionPenalty;
    }
    candidates.push({ id: i, logit: val / safeTemp });
  }

  if (candidates.length === 0) {
    return 0;
  }

  candidates.sort((a, b) => b.logit - a.logit);
  const effectiveK = Math.max(1, Math.min(topK, candidates.length));
  const topCandidates = candidates.slice(0, effectiveK);

  const maxLogit = topCandidates[0].logit;
  let sum = 0;
  const probs = new Float32Array(effectiveK);

  for (let i = 0; i < effectiveK; i++) {
    const e = Math.exp(topCandidates[i].logit - maxLogit);
    probs[i] = e;
    sum += e;
  }

  // Apply Top-P (nucleus) filtering inside the Top-K candidates
  const safeTopP = Math.max(0.05, Math.min(1.0, topP));
  let nucleusCount = effectiveK;
  if (safeTopP < 1.0 && sum > 0) {
    let cumProb = 0;
    for (let i = 0; i < effectiveK; i++) {
      cumProb += probs[i] / sum;
      if (cumProb >= safeTopP) {
        nucleusCount = i + 1;
        break;
      }
    }
  }

  let nucleusSum = 0;
  for (let i = 0; i < nucleusCount; i++) {
    nucleusSum += probs[i];
  }

  const r = Math.random() * nucleusSum;
  let cum = 0;
  for (let i = 0; i < nucleusCount; i++) {
    cum += probs[i];
    if (r < cum) {
      return topCandidates[i].id;
    }
  }

  return topCandidates[nucleusCount - 1].id;
}

export function generateTextWithModel(
  model: TransformerLM,
  tokenizer: Tokenizer,
  prompt: string,
  maxNewTokens = 48,
  temperature = 0.5,
  topK = 10,
  topP = 0.9,
  repetitionPenalty = 1.15
): string {
  let windowIds = encodePrompt(tokenizer, prompt);
  if (windowIds.length > model.config.contextLength) {
    windowIds = windowIds.slice(-model.config.contextLength);
  }
  if (windowIds.length === 0 || maxNewTokens <= 0) {
    return "";
  }

  const generatedIds: number[] = [];
  const ropeEnabled = Boolean(model.config.rope);
  const cacheCapacity = ropeEnabled
    ? Math.max(model.config.contextLength, windowIds.length + maxNewTokens)
    : model.config.contextLength;

  let kvCache = model.createKVCache(cacheCapacity);
  let logitsTensor: Tensor | null = null;

  try {
    const prefillTensor = Tensor.fromArray(
      new Float32Array(windowIds),
      windowIds.length,
      1
    );
    logitsTensor = model.prefillWithCache(prefillTensor, kvCache, true);
    prefillTensor.destroy();

    for (let i = 0; i < maxNewTokens; i++) {
      const lastRowStart = (logitsTensor.rows - 1) * logitsTensor.cols;
      const lastLogits = logitsTensor.download().slice(lastRowStart);
      logitsTensor.destroy();
      logitsTensor = null;

      const hasContentToken = generatedIds.some((id) => id !== tokenizer.nlId);
      const nextToken = topKSample(
        lastLogits,
        temperature,
        topK,
        tokenizer,
        topP,
        repetitionPenalty,
        windowIds,
        !hasContentToken
      );

      if (nextToken === tokenizer.eosId) {
        break;
      }

      generatedIds.push(nextToken);
      const partial = decodeTokens(tokenizer, generatedIds);
      const docSepIdx = partial.indexOf("===");
      if (docSepIdx !== -1) {
        return partial.slice(0, docSepIdx).trimEnd();
      }

      if (i + 1 >= maxNewTokens) {
        break;
      }

      windowIds = [...windowIds, nextToken];
      if (!ropeEnabled && kvCache.seqLen >= kvCache.maxSeqLen) {
        model.destroyKVCache(kvCache);
        windowIds = windowIds.slice(-(model.config.contextLength - 1));
        kvCache = model.createKVCache(cacheCapacity);
        const reTensor = Tensor.fromArray(
          new Float32Array(windowIds),
          windowIds.length,
          1
        );
        logitsTensor = model.prefillWithCache(reTensor, kvCache, true);
        reTensor.destroy();
      } else {
        logitsTensor = model.stepWithCache(nextToken, kvCache);
      }
    }
  } finally {
    if (logitsTensor) {
      logitsTensor.destroy();
    }
    model.destroyKVCache(kvCache);
  }

  return decodeTokens(tokenizer, generatedIds);
}
