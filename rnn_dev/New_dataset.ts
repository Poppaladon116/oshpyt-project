// rnn_dev/New_dataset.ts

import * as fs from "node:fs";
import { Tensor } from "./OshpytTensor.js";
import { encodeText, type Tokenizer } from "./New_tokenizer.js";

export function loadCorpusLines(corpusPath: string): string[] {
  const text = fs.readFileSync(corpusPath, "utf8");
  return text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
}

export function loadCorpusDocuments(corpusPath: string): string[] {
  const text = fs.readFileSync(corpusPath, "utf8");
  if (/^\s*===\s*$/m.test(text)) {
    return text
      .split(/^\s*===\s*$/m)
      .map((doc) => doc.trim())
      .filter((doc) => doc.length > 0);
  }
  return loadCorpusLines(corpusPath);
}

export function splitTrainValDocuments(
  docs: string[],
  validationRatio = 0.15
): { trainDocs: string[]; valDocs: string[] } {
  if (docs.length < 4 || validationRatio <= 0) {
    return { trainDocs: docs, valDocs: [] };
  }

  const step = Math.max(2, Math.round(1 / Math.min(0.5, validationRatio)));
  const trainDocs: string[] = [];
  const valDocs: string[] = [];

  for (let i = 0; i < docs.length; i++) {
    if ((i + 1) % step === 0) {
      valDocs.push(docs[i]);
    } else {
      trainDocs.push(docs[i]);
    }
  }

  if (valDocs.length === 0 && trainDocs.length > 1) {
    valDocs.push(trainDocs.pop()!);
  }

  return { trainDocs, valDocs };
}

export interface LMBatch {
  inputIds: Tensor;
  targetIds: Tensor;
}

export function createLMBatches(
  tokenizer: Tokenizer,
  documents: string[],
  contextLength: number,
  stride = Math.max(1, Math.floor(contextLength / 2))
): LMBatch[] {
  const allIds: number[] = [];

  for (const doc of documents) {
    const ids = encodeText(tokenizer, doc, true);
    if (ids.length === 0) continue;
    allIds.push(...ids);
  }

  if (allIds.length < 2) {
    return [];
  }

  const batches: LMBatch[] = [];

  if (allIds.length < contextLength + 1) {
    const seqLen = allIds.length - 1;
    const input = allIds.slice(0, seqLen);
    const target = allIds.slice(1, seqLen + 1);
    batches.push({
      inputIds: Tensor.fromArray(new Float32Array(input), seqLen, 1),
      targetIds: Tensor.fromArray(new Float32Array(target), seqLen, 1),
    });
    return batches;
  }

  const step = Math.max(1, stride);
  for (
    let start = 0;
    start + contextLength + 1 <= allIds.length;
    start += step
  ) {
    const input = allIds.slice(start, start + contextLength);
    const target = allIds.slice(start + 1, start + contextLength + 1);

    batches.push({
      inputIds: Tensor.fromArray(new Float32Array(input), contextLength, 1),
      targetIds: Tensor.fromArray(new Float32Array(target), contextLength, 1),
    });
  }

  const lastStart = allIds.length - contextLength - 1;
  if (lastStart > 0 && lastStart % step !== 0) {
    const input = allIds.slice(lastStart, lastStart + contextLength);
    const target = allIds.slice(lastStart + 1, lastStart + contextLength + 1);
    batches.push({
      inputIds: Tensor.fromArray(new Float32Array(input), contextLength, 1),
      targetIds: Tensor.fromArray(new Float32Array(target), contextLength, 1),
    });
  }

  return batches;
}

export function createTrainValBatches(
  tokenizer: Tokenizer,
  corpusPath: string,
  contextLength: number,
  validationRatio = 0.15,
  stride = Math.max(1, Math.floor(contextLength / 2))
): {
  trainBatches: LMBatch[];
  valBatches: LMBatch[];
  trainDocCount: number;
  valDocCount: number;
} {
  const docs = loadCorpusDocuments(corpusPath);
  const { trainDocs, valDocs } = splitTrainValDocuments(docs, validationRatio);
  return {
    trainBatches: createLMBatches(tokenizer, trainDocs, contextLength, stride),
    valBatches: createLMBatches(tokenizer, valDocs, contextLength, contextLength),
    trainDocCount: trainDocs.length,
    valDocCount: valDocs.length,
  };
}
