import { afterEach, beforeEach, expect, test } from "vitest";
import { existsSync, readFileSync } from "node:fs";
import { mkdir, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { bpeTrain, decodeTokens, encodeText } from "../../../rnn_dev/New_tokenizer";
import {
  createSftBatches,
  encodeDocumentWithAssistantMask,
} from "../../../rnn_dev/New_dataset";
import { TransformerLM } from "../../../rnn_dev/transformer_lm";
import { Tensor } from "../../../rnn_dev/OshpytTensor";
import { runTwoStageTraining } from "../../../rnn_dev/trainer_core";
import { distillDataset } from "../../../rnn_dev/distill_dataset";

const scratchDir = join(process.cwd(), ".oshpyt-test-sft-distill");

beforeEach(async () => {
  await rm(scratchDir, { recursive: true, force: true });
  await mkdir(scratchDir, { recursive: true });
});

afterEach(async () => {
  await rm(scratchDir, { recursive: true, force: true });
});

test("encodeDocumentWithAssistantMask matches encodeText and masks System/User turns", async () => {
  const corpusPath = join(scratchDir, "mini_sft.txt");
  const doc = [
    "System: Be concise.",
    "User: Declare count and print it.",
    "Assistant:",
    "Create count as Number;",
    "Set count to 7;",
    "Log count;",
    "User: What is 2 + 2?",
    "Assistant: Four.",
  ].join("\n");

  await writeFile(corpusPath, `${doc}\n===\nPlain prose without turns.\n`, "utf8");
  const tok = bpeTrain(corpusPath, 512);

  const { ids, mask, assistantTokenCount } = encodeDocumentWithAssistantMask(tok, doc);
  const directIds = encodeText(tok, doc, true);

  expect(ids).toEqual(directIds);
  expect(mask.length).toBe(ids.length);
  expect(assistantTokenCount).toBeGreaterThan(0);

  // [BOS] is always masked out, final [EOS] after an Assistant turn is trainable.
  expect(mask[0]).toBe(0);
  expect(mask[mask.length - 1]).toBe(1);

  const assistantDecoded = decodeTokens(
    tok,
    ids.filter((_id, i) => mask[i] === 1)
  );
  expect(assistantDecoded).toContain("Create count as Number;");
  expect(assistantDecoded).toContain("Set count to 7;");
  expect(assistantDecoded).toContain("Log count;");
  expect(assistantDecoded).toContain("Four.");
  expect(assistantDecoded).not.toContain("Be concise.");
  expect(assistantDecoded).not.toContain("Declare count");
  expect(assistantDecoded).not.toContain("What is 2 + 2?");

  const sft = createSftBatches(
    tok,
    [doc, "Plain prose without turns."],
    64,
    32
  );
  expect(sft.trainableDocs).toBe(1);
  expect(sft.batches.length).toBeGreaterThan(0);
  for (const b of sft.batches) {
    b.inputIds.destroy();
    b.targetIds.destroy();
    b.lossMask?.destroy();
  }
});

test("TransformerLM lossMask zeroes out gradients for masked prompt positions", () => {
  const model = new TransformerLM({
    vocabSize: 32,
    contextLength: 16,
    embeddingWidth: 16,
    attentionHeads: 2,
    layerCount: 1,
    feedForwardWidth: 32,
    dropout: 0,
    activation: "gelu",
  });

  const input = Tensor.fromArray(new Float32Array([2, 5, 6, 7, 8, 9]), 6, 1);
  const targetA = Tensor.fromArray(new Float32Array([5, 6, 7, 8, 9, 3]), 6, 1);
  // Alter targets at masked positions (indices 0, 1, 2) while preserving unmasked targets (3, 4, 5).
  const targetB = Tensor.fromArray(new Float32Array([19, 25, 29, 8, 9, 3]), 6, 1);
  const mask = Tensor.fromArray(new Float32Array([0, 0, 0, 1, 1, 1]), 6, 1);

  const resA = model.computeLossAndGradients(input, targetA, mask);
  const resB = model.computeLossAndGradients(input, targetB, mask);

  expect(Math.abs(resA.loss - resB.loss)).toBeLessThan(1e-6);

  const outGradA = resA.grads.outputWeight.download();
  const outGradB = resB.grads.outputWeight.download();
  let maxDiff = 0;
  for (let i = 0; i < outGradA.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(outGradA[i] - outGradB[i]));
  }
  expect(maxDiff).toBeLessThan(1e-6);

  const evalLoss = model.computeEvalLoss(input, targetB, mask);
  expect(Math.abs(evalLoss - resA.loss)).toBeLessThan(1e-6);

  model.destroyGradients(resA.grads);
  model.destroyGradients(resB.grads);
  input.destroy();
  targetA.destroy();
  targetB.destroy();
  mask.destroy();
  model.destroy();
});

test("runTwoStageTraining pretrains Stage 1 and fine-tunes Stage 2 with SFT loss masking", async () => {
  const pretrainPath = join(scratchDir, "pretrain.txt");
  const sftPath = join(scratchDir, "sft.txt");
  const modelDir = join(scratchDir, "model_final");
  const pretrainDir = join(scratchDir, "model_pretrain");

  const proseDocs = Array.from({ length: 8 }, (_, i) =>
    `Document ${i}: OSHPYT uses typed variables like Create x as Number; and Assistant: replies cleanly.`
  ).join("\n===\n");
  await writeFile(pretrainPath, proseDocs, "utf8");

  const qaDocs = Array.from({ length: 8 }, (_, i) =>
    `User: Print number ${i}\nAssistant:\nCreate n as Number;\nSet n to ${i};\nLog n;`
  ).join("\n===\n");
  await writeFile(sftPath, qaDocs, "utf8");

  const stages: string[] = [];
  const res = await runTwoStageTraining(
    {
      pretrainCorpusPath: pretrainPath,
      sftCorpusPath: sftPath,
      modelDir,
      pretrainModelDir: pretrainDir,
      maxVocabSize: 256,
      contextLength: 32,
      embeddingWidth: 32,
      attentionHeads: 2,
      layerCount: 1,
      feedForwardWidth: 64,
      pretrainEpochs: 2,
      sftEpochs: 2,
      validationSplit: 0.2,
    },
    {
      onStageStart: (stage, info) => {
        stages.push(`${stage}:${String(info.sftMasking)}`);
      },
    }
  );

  expect(stages).toEqual(["pretrain:false", "sft:true"]);
  expect(res.pretrain?.history.length).toBe(2);
  expect(res.sft.history.length).toBe(2);
  expect(res.sft.config.vocabSize).toBe(res.pretrain?.config.vocabSize);
  expect(existsSync(join(modelDir, "config.json"))).toBe(true);
  expect(existsSync(join(modelDir, "tokenizer", "vocab.json"))).toBe(true);
  res.sft.model.destroy();
});

test("distillDataset verifies OSHPYT syntax with repair, filters unsafe apps, writes corpus, and resumes", async () => {
  await writeFile(join(scratchDir, ".env"), "GEMINI_API_KEY=fake-teacher-key\n", "utf8");

  let callIndex = 0;
  const mockFetch: typeof fetch = async (input, init) => {
    const url = String(input);
    if (!url.endsWith("/v1beta/interactions")) {
      throw new Error(`Unexpected URL: ${url}`);
    }

    const body = JSON.parse(String(init?.body ?? "{}"));
    const promptText = String(body.input ?? "");
    callIndex += 1;

    // Repair pass triggered by syntax error in broken OSHPYT candidate
    if (promptText.includes("Fix this OSHPYT v3.1 syntax error")) {
      return new Response(
        JSON.stringify({
          id: `distill-repair-${callIndex}`,
          output_text: "```oshpyt\nCreate fixed as Number;\nSet fixed to 12;\nLog fixed;\n```",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (promptText.includes("working OSHPYT v3.1 programs")) {
      return new Response(
        JSON.stringify({
          id: `distill-osh-${callIndex}`,
          output_text: JSON.stringify([
            {
              prompt: "Add 5 and 9 in OSHPYT",
              code: "Create a as Number;\nSet a to 5;\nLog a + 9;",
            },
            {
              prompt: "Assign 12 cleanly after fixing syntax",
              code: "Create fixed as Number;\nSet fixed to ;",
            },
          ]),
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (promptText.includes("Q&A dialogues")) {
      return new Response(
        JSON.stringify({
          id: `distill-qa-${callIndex}`,
          output_text: JSON.stringify([
            {
              turns: [
                {
                  user: "How does BPE tokenization handle new words?",
                  assistant: "It breaks rare words into known subword pieces and printable ASCII symbols.",
                },
                {
                  user: "Why does that help small models?",
                  assistant: "It avoids unknown token failures while keeping the vocabulary compact.",
                },
              ],
            },
          ]),
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (promptText.includes("HTML or SVG examples")) {
      return new Response(
        JSON.stringify({
          id: `distill-app-${callIndex}`,
          output_text: JSON.stringify([
            {
              prompt: "External CDN script should be rejected",
              markup: '<!doctype html><html><body><script src="https://cdn.example.com/lib.js"></script></body></html>',
            },
            {
              prompt: "Create an SVG solar badge",
              markup: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><circle cx="50" cy="50" r="30" fill="#ffb703"/></svg>',
            },
          ]),
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    throw new Error(`Unexpected prompt: ${promptText}`);
  };

  const manifest1 = await distillDataset({
    rootDir: scratchDir,
    oshpytCount: 2,
    qaCount: 1,
    appCount: 1,
    batchSize: 4,
    concurrency: 1,
    fetchImpl: mockFetch,
  });

  expect(manifest1.totals.oshpyt).toBe(2);
  expect(manifest1.totals.qa).toBe(1);
  expect(manifest1.totals.app).toBe(1);
  expect(manifest1.totals.all).toBe(4);
  expect(manifest1.stats.repairedOshpyt).toBe(1);
  expect(manifest1.stats.rejected).toBeGreaterThanOrEqual(1);

  const corpusText = readFileSync(join(scratchDir, "data", "distilled_sft.txt"), "utf8");
  expect(corpusText).toContain("User: Add 5 and 9 in OSHPYT\nAssistant:\nCreate a as Number;");
  expect(corpusText).toContain("Set fixed to 12;");
  expect(corpusText).toContain("User: How does BPE tokenization handle new words?");
  expect(corpusText).toContain("viewBox=");
  expect(corpusText).not.toContain("cdn.example.com");

  // Resume with identical target counts should perform zero extra API calls
  const callsBeforeResume = callIndex;
  const manifest2 = await distillDataset({
    rootDir: scratchDir,
    oshpytCount: 2,
    qaCount: 1,
    appCount: 1,
    resume: true,
    fetchImpl: mockFetch,
  });
  expect(manifest2.totals.all).toBe(4);
  expect(callIndex).toBe(callsBeforeResume);
});

test("RoPE + Weight Tying gradients match finite differences and KV Cache matches full forward", () => {
  const ropeModel = new TransformerLM({
    vocabSize: 12,
    contextLength: 10,
    embeddingWidth: 8,
    attentionHeads: 2,
    layerCount: 2,
    feedForwardWidth: 16,
    dropout: 0,
    activation: "gelu",
    rope: true,
    tieEmbeddings: true,
  });

  const x = Tensor.fromArray(new Float32Array([2, 4, 5, 6, 7]), 5, 1);
  const y = Tensor.fromArray(new Float32Array([4, 5, 6, 7, 3]), 5, 1);

  // 1. Finite-difference gradient check on RoPE qWeight & kWeight + tied tokenEmbedding
  const { grads } = ropeModel.computeLossAndGradients(x, y);
  const eps = 1e-3;

  const checkGrad = (tensor: Tensor, gradTensor: Tensor, idx: number) => {
    const orig = tensor.download();
    const gAnalytic = gradTensor.download()[idx];

    const up = new Float32Array(orig);
    up[idx] += eps;
    tensor.upload(up);
    const lp = ropeModel.computeEvalLoss(x, y);

    const down = new Float32Array(orig);
    down[idx] -= eps;
    tensor.upload(down);
    const lm = ropeModel.computeEvalLoss(x, y);

    tensor.upload(orig);
    const gNum = (lp - lm) / (2 * eps);
    const absDiff = Math.abs(gAnalytic - gNum);
    const rel = absDiff / (Math.abs(gAnalytic) + Math.abs(gNum) + 1e-6);
    expect(absDiff < 1e-4 || rel < 0.015).toBe(true);
  };

  checkGrad(ropeModel.layers[0].qWeight, grads.layers[0].qWeight, 3);
  checkGrad(ropeModel.layers[0].kWeight, grads.layers[0].kWeight, 5);
  checkGrad(ropeModel.tokenEmbedding, grads.tokenEmbedding, 4 * 8 + 2);
  ropeModel.destroyGradients(grads);

  // 2. KV Cache prefill + single-step decode must match full forward logits identically
  for (const useRope of [true, false]) {
    const model = new TransformerLM({
      vocabSize: 12,
      contextLength: 10,
      embeddingWidth: 8,
      attentionHeads: 2,
      layerCount: 2,
      feedForwardWidth: 16,
      dropout: 0,
      activation: "gelu",
      rope: useRope,
      tieEmbeddings: useRope,
    });

    const seq = [2, 4, 6, 8, 5];
    const fullIn = Tensor.fromArray(new Float32Array(seq), seq.length, 1);
    const fullOut = model.forward(fullIn, true);
    const fullLogits = fullOut.logits!.download();
    fullIn.destroy();
    fullOut.hidden.destroy();
    fullOut.logits!.destroy();

    const prefix = Tensor.fromArray(new Float32Array(seq.slice(0, 3)), 3, 1);
    const kv = model.createKVCache(10);
    const pLogits = model.prefillWithCache(prefix, kv, false);
    const pData = pLogits.download();
    pLogits.destroy();
    prefix.destroy();

    for (let i = 0; i < 3 * 12; i++) {
      expect(Math.abs(pData[i] - fullLogits[i])).toBeLessThan(1e-4);
    }

    const s3 = model.stepWithCache(seq[3], kv);
    const s3Data = s3.download();
    s3.destroy();
    for (let v = 0; v < 12; v++) {
      expect(Math.abs(s3Data[v] - fullLogits[3 * 12 + v])).toBeLessThan(1e-4);
    }

    const s4 = model.stepWithCache(seq[4], kv);
    const s4Data = s4.download();
    s4.destroy();
    for (let v = 0; v < 12; v++) {
      expect(Math.abs(s4Data[v] - fullLogits[4 * 12 + v])).toBeLessThan(1e-4);
    }

    model.destroyKVCache(kv);
    model.destroy();
  }

  x.destroy();
  y.destroy();
  ropeModel.destroy();
}, 30_000);

