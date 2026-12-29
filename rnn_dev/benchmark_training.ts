// rnn_dev/benchmark_training.ts

import { Tensor } from "./OshpytTensor.js";
import { TransformerLM } from "./transformer_lm.js";

function makeSyntheticTokens(vocabSize: number, seqLen: number, seed: number): {
  input: Tensor;
  target: Tensor;
} {
  const inArr = new Float32Array(seqLen);
  const tgtArr = new Float32Array(seqLen);
  for (let i = 0; i < seqLen; i++) {
    inArr[i] = ((i * 7 + seed * 13) % (vocabSize - 5)) + 5;
    tgtArr[i] = (((i + 1) * 7 + seed * 13) % (vocabSize - 5)) + 5;
  }
  return {
    input: Tensor.fromArray(inArr, seqLen, 1),
    target: Tensor.fromArray(tgtArr, seqLen, 1),
  };
}

function runBench(label: string, config: {
  vocabSize: number;
  contextLength: number;
  embeddingWidth: number;
  attentionHeads: number;
  layerCount: number;
  feedForwardWidth: number;
}, steps = 8): void {
  const model = new TransformerLM({
    ...config,
    dropout: 0.0,
    activation: "gelu",
    rope: true,
    tieEmbeddings: true,
  });
  const adamState = TransformerLM.createAdamWState();
  const batch = makeSyntheticTokens(config.vocabSize, config.contextLength, 1);

  try {
    // 1 warmup step
    const warm = model.computeLossAndGradients(batch.input, batch.target);
    model.applyAdamW(warm.grads, adamState, 0.001);
    model.destroyGradients(warm.grads);

    const t0 = performance.now();
    let lastLoss = 0;
    for (let s = 0; s < steps; s++) {
      const { loss, grads } = model.computeLossAndGradients(batch.input, batch.target);
      model.applyAdamW(grads, adamState, 0.001);
      model.destroyGradients(grads);
      lastLoss = loss;
    }
    const elapsedMs = performance.now() - t0;
    const tokensProcessed = steps * config.contextLength;
    const tokPerSec = (tokensProcessed / elapsedMs) * 1000;
    const msPerStep = elapsedMs / steps;

    console.log(
      `${label}: ${msPerStep.toFixed(1)} ms/step | ${tokPerSec.toFixed(1)} tok/s ` +
        `(steps=${steps}, seq=${config.contextLength}, lastLoss=${lastLoss.toFixed(3)})`
    );
  } finally {
    TransformerLM.destroyAdamWState(adamState);
    batch.input.destroy();
    batch.target.destroy();
    model.destroy();
  }
}

console.log(`OSHPYT Backend: ${Tensor.isCudaActive() ? "CUDA + cuBLAS GPU" : "CPU (OpenMP/AVX2)"}`);

runBench("Standard (8L / 128w / 128ctx / 2048v)", {
  vocabSize: 2048,
  contextLength: 128,
  embeddingWidth: 128,
  attentionHeads: 4,
  layerCount: 8,
  feedForwardWidth: 512,
}, 8);

runBench("Scaled   (12L / 256w / 256ctx / 2048v)", {
  vocabSize: 2048,
  contextLength: 256,
  embeddingWidth: 256,
  attentionHeads: 8,
  layerCount: 12,
  feedForwardWidth: 1024,
}, 4);
