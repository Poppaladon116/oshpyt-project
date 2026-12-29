import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { rm } from "node:fs/promises";
import { join, resolve } from "node:path";
import { lex } from "../lexer";
import { Parser } from "../parser";
import { Interpreter, RuntimeError } from "../interpreter";
import { ModuleRunner } from "../module-runner";
import { bpeTrain, encodeText, decodeTokens } from "../../../rnn_dev/New_tokenizer";
import { TransformerLM } from "../../../rnn_dev/transformer_lm";
import { Tensor } from "../../../rnn_dev/OshpytTensor";

function parse(source: string) {
  return new Parser(lex(source)).parse();
}

const scratchDir = join(process.cwd(), ".oshpyt-test-v31");

let interpreter: Interpreter;
let logSpy: ReturnType<typeof vi.spyOn>;

beforeEach(async () => {
  await rm(scratchDir, { recursive: true, force: true });
  interpreter = new Interpreter();
  logSpy = vi.spyOn(console, "log").mockImplementation(() => undefined);
});

afterEach(async () => {
  logSpy.mockRestore();
  await rm(scratchDir, { recursive: true, force: true });
});

test("supports v3.1 Constant, Global, Log, %, ;, Returns, and main block", async () => {
  const program = parse(`
    Constant LIMIT is 5;
    Global total as Number;

    Define Remainder(a, b) {
      Return a % b;
    } Returns Number;

    {
      Set total to Call Remainder(17, LIMIT);
      Log total;
    }
  `);

  interpreter.register(program);
  await interpreter.executeTopLevelCalls(program);

  expect(logSpy).toHaveBeenCalledWith(2);
});

test("rejects reassigning a Constant and triggers Fail", async () => {
  const constProg = parse(`
    Constant PI is 3.14;
    Set PI to 3.0;
  `);
  interpreter.register(constProg);
  await expect(interpreter.executeTopLevelCalls(constProg)).rejects.toThrow(
    /Cannot reassign Constant "PI"/
  );

  const failProg = parse(`
    Fail "boom";
  `);
  interpreter.register(failProg);
  await expect(interpreter.executeTopLevelCalls(failProg)).rejects.toThrow(
    RuntimeError
  );
});

test("supports Tensor literals, rectangular checks, and multidimensional slicing", async () => {
  const program = parse(`
    Create m as Tensor;
    Set m to Tensor [
      [1, 2, 3],
      [4, 5, 6]
    ];
    Call Print(m.shape);
    Call Print(m[1, 2]);
    Call Print(TensorToList(m[0, :]));
    Call Print(TensorToList(m[:, 1]));

    Create nums as List;
    Set nums to [10, 20, 30, 40, 50];
    Call Print(nums[1:5:2]);
    Call Print("oshpyt"[:3]);
    Call TensorDestroy(m);
  `);

  interpreter.register(program);
  await interpreter.executeTopLevelCalls(program);

  expect(logSpy).toHaveBeenNthCalledWith(1, [2, 3]);
  expect(logSpy).toHaveBeenNthCalledWith(2, 6);
  expect(logSpy).toHaveBeenNthCalledWith(3, [1, 2, 3]);
  expect(logSpy).toHaveBeenNthCalledWith(4, [2, 5]);
  expect(logSpy).toHaveBeenNthCalledWith(5, [20, 40]);
  expect(logSpy).toHaveBeenNthCalledWith(6, "osh");

  const ragged = parse(`
    Create bad as Tensor;
    Set bad to Tensor [[1, 2], [3]];
  `);
  interpreter.register(ragged);
  await expect(interpreter.executeTopLevelCalls(ragged)).rejects.toThrow(/ragged/);
});

test("BPE tokenizer round-trips unseen words and GELU gradients match finite differences", () => {
  const tok = bpeTrain(resolve("data/train.txt"), 512);
  const text = "The sun rose over the unseen lighthouse!";
  const ids = encodeText(tok, text, false);
  expect(ids.includes(tok.unkId)).toBe(false);
  expect(decodeTokens(tok, ids)).toBe(text);

  const cfg = {
    vocabSize: 8,
    contextLength: 6,
    embeddingWidth: 8,
    attentionHeads: 2,
    layerCount: 1,
    feedForwardWidth: 16,
    dropout: 0,
    activation: "gelu" as const,
  };
  const m = new TransformerLM(cfg, "engine");
  const x = Tensor.fromArray(new Float32Array([1, 2, 3, 4]), 4, 1);
  const y = Tensor.fromArray(new Float32Array([2, 3, 4, 5]), 4, 1);

  const { grads } = m.computeLossAndGradients(x, y);
  const idx = 10;
  const eps = 1e-3;
  const orig = m.layers[0].fc1Weight.download();
  const gAnalytic = grads.layers[0].fc1Weight.download()[idx];

  const up = new Float32Array(orig);
  up[idx] += eps;
  m.layers[0].fc1Weight.upload(up);
  const lp = m.computeLossAndGradients(x, y);
  m.destroyGradients(lp.grads);

  const down = new Float32Array(orig);
  down[idx] -= eps;
  m.layers[0].fc1Weight.upload(down);
  const lm = m.computeLossAndGradients(x, y);
  m.destroyGradients(lm.grads);

  m.layers[0].fc1Weight.upload(orig);
  const gNum = (lp.loss - lm.loss) / (2 * eps);
  const absDiff = Math.abs(gAnalytic - gNum);
  const rel = absDiff / (Math.abs(gAnalytic) + Math.abs(gNum) + 1e-6);

  expect(absDiff < 1e-4 || rel < 0.01).toBe(true);

  m.destroyGradients(grads);
  x.destroy();
  y.destroy();
  m.destroy();
}, 30_000);

test("runs Volume X training & inference style program with ml.* stdlib imports", async () => {
  const entryPath = join(scratchDir, "v31_train_mini.oshpyt");
  const corpusPath = resolve("data/train.txt").replace(/\\/g, "/");

  const { writeFile, mkdir } = await import("node:fs/promises");
  await mkdir(scratchDir, { recursive: true });
  await writeFile(
    entryPath,
    `
Import ml.tensor as Tensor;
Import ml.io as IO;
Import ml.tokenizer as Tokenizer;
Import ml.data as DataLoader;
Import ml.transformer as Transformer;
Import ml.loss as Loss;
Import ml.grad as Grad;
Import ml.optimizer as Optimizer;

Constant CORPUS is "${corpusPath}";

{
  Create tok as Tokenizer;
  Set tok to Tokenizer.BPETrain(CORPUS, 256);

  Create raw as String;
  Set raw to IO.ReadText(CORPUS);
  Create ids as List;
  Set ids to Tokenizer.Encode(tok, raw, false);

  Create loader as DataLoader;
  Set loader to DataLoader.CausalLM(ids, 1, 16, false);

  Create model as Model;
  Set model to Transformer.CausalLM({
    vocab_size: Tokenizer.VocabSize(tok),
    context_length: 16,
    embedding_width: 32,
    attention_heads: 2,
    layer_count: 1,
    feed_forward_width: 64,
    dropout: 0.0
  });

  Create opt as Optimizer;
  Set opt to Optimizer.AdamW(Transformer.Parameters(model), 0.01, 0.9, 0.999, 0.00000001, 0.01);

  Call DataLoader.Reset(loader);
  Create batch as Batch;
  Set batch to DataLoader.Next(loader);

  Create logits as Tensor;
  Set logits to Transformer.Forward(model, batch.inputs);
  Create loss as Tensor;
  Set loss to Loss.CrossEntropy(logits, batch.targets, -1);

  Call Optimizer.ZeroGrad(opt);
  Call Grad.Backward(loss);
  Call Grad.ClipGlobalNorm(Transformer.Parameters(model), 1.0);
  Call Optimizer.Step(opt);

  Log Tensor.Item(loss);
  Call Tensor.Destroy(logits);
  Call Transformer.Destroy(model);
}
`.trim()
  );

  await new ModuleRunner(interpreter).run(entryPath);

  expect(logSpy).toHaveBeenCalledTimes(1);
  const lossVal = logSpy.mock.calls[0][0];
  expect(typeof lossVal).toBe("number");
  expect(Number.isFinite(lossVal)).toBe(true);
  expect(lossVal as number).toBeGreaterThan(0);
});
