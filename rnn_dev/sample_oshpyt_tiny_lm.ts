import * as fs from "node:fs";
import path from "node:path";
import { Tensor } from "./OshpytTensor";
import { OshpytTokenizer } from "./tokenizer";

const MODEL_DIR = process.env.MODEL_DIR ??
  path.join(process.cwd(), "rnn_dev", "models", "oshpyt_tiny_lm");

type ModelMeta = {
  architecture: string;
  vocabularySize: number;
  embeddingSize: number;
  hiddenSize: number;
  sequenceLength: number;
  epochs: number;
  learningRate: number;
};

function loadFloat32(
  filePath: string,
  count: number
): Float32Array {
  const buffer = fs.readFileSync(filePath);

  if (buffer.byteLength !== count * Float32Array.BYTES_PER_ELEMENT) {
    throw new Error(
      `Invalid tensor file ${filePath}; expected ${count * 4} bytes.`
    );
  }

  return new Float32Array(
    buffer.buffer.slice(
      buffer.byteOffset,
      buffer.byteOffset + buffer.byteLength
    )
  );
}

function zeros(size: number): Float32Array {
  return new Float32Array(size);
}

function oneHot(
  tokenId: number,
  vocabularySize: number
): Float32Array {
  const vector = zeros(vocabularySize);
  vector[tokenId] = 1;
  return vector;
}

function argmax(values: Float32Array): number {
  let bestIndex = 0;
  let bestValue = -Infinity;

  for (let i = 0; i < values.length; i++) {
    if (values[i] > bestValue) {
      bestValue = values[i];
      bestIndex = i;
    }
  }

  return bestIndex;
}

function reluArray(values: Float32Array): Float32Array {
  const result = new Float32Array(values.length);

  for (let i = 0; i < result.length; i++) {
    result[i] = Math.max(0, values[i]);
  }

  return result;
}

function destroyAll(tensors: Tensor[]): void {
  for (const tensor of tensors) {
    tensor.destroy();
  }
}

function main(): void {
  const metaPath = path.join(MODEL_DIR, "model_meta.json");

  if (!fs.existsSync(metaPath)) {
    throw new Error(`Missing model metadata: ${metaPath}`);
  }

  const meta = JSON.parse(
    fs.readFileSync(metaPath, "utf8")
  ) as ModelMeta;

  const tokenizer = new OshpytTokenizer();
  tokenizer.load(path.join(MODEL_DIR, "tokenizer.json"));

  const tokenEmbedding = Tensor.fromArray(
    loadFloat32(
      path.join(MODEL_DIR, "token_embedding.bin"),
      meta.vocabularySize * meta.embeddingSize
    ),
    meta.vocabularySize,
    meta.embeddingSize
  );

  const W1 = Tensor.fromArray(
    loadFloat32(
      path.join(MODEL_DIR, "W1.bin"),
      meta.embeddingSize * meta.hiddenSize
    ),
    meta.embeddingSize,
    meta.hiddenSize
  );

  const W2 = Tensor.fromArray(
    loadFloat32(
      path.join(MODEL_DIR, "W2.bin"),
      meta.hiddenSize * meta.hiddenSize
    ),
    meta.hiddenSize,
    meta.hiddenSize
  );

  const Wout = Tensor.fromArray(
    loadFloat32(
      path.join(MODEL_DIR, "Wout.bin"),
      meta.hiddenSize * meta.vocabularySize
    ),
    meta.hiddenSize,
    meta.vocabularySize
  );

  function predictNext(tokenId: number): number {
    const input = Tensor.fromArray(
      oneHot(tokenId, meta.vocabularySize),
      1,
      meta.vocabularySize
    );

    const embedding = Tensor.allocate(1, meta.embeddingSize);
    const z1 = Tensor.allocate(1, meta.hiddenSize);
    const h1 = Tensor.allocate(1, meta.hiddenSize);
    const z2 = Tensor.allocate(1, meta.hiddenSize);
    const h2 = Tensor.allocate(1, meta.hiddenSize);
    const logits = Tensor.allocate(1, meta.vocabularySize);
    const probabilities = Tensor.allocate(1, meta.vocabularySize);

    try {
      input.matmulTo(tokenEmbedding, embedding);

      embedding.matmulTo(W1, z1);
      h1.update(reluArray(z1.download()));

      h1.matmulTo(W2, z2);
      h2.update(reluArray(z2.download()));

      h2.matmulTo(Wout, logits);
      probabilities.update(logits.download());
      probabilities.softmax();

      return argmax(probabilities.download());
    } finally {
      destroyAll([
        input,
        embedding,
        z1,
        h1,
        z2,
        h2,
        logits,
        probabilities,
      ]);
    }
  }

  const prompt =
    process.argv.slice(2).join(" ").trim() || "oshpyt";

  const ids = tokenizer.encode(prompt, true, false);

  if (ids.length === 0) {
    throw new Error("Prompt produced no tokens.");
  }

  const generated = [...ids];
  let currentId = generated[generated.length - 1];

  for (let step = 0; step < 40; step++) {
    const nextId = predictNext(currentId);
    generated.push(nextId);
    currentId = nextId;

    if (nextId === tokenizer.EOS_ID) {
      break;
    }
  }

  console.log("Prompt:", prompt);
  console.log("Generated:", tokenizer.decode(generated));

  destroyAll([tokenEmbedding, W1, W2, Wout]);
}

main();