import * as fs from "node:fs";
import path from "node:path";
import { Tensor } from "./OshpytTensor";
import { TextDataset } from "./dataset";
import { OshpytTokenizer } from "./tokenizer";

const DATA_PATH = path.join(process.cwd(), "data.txt");
const MODEL_DIR = process.env.MODEL_DIR ??
  path.join(process.cwd(), "rnn_dev", "models", "oshpyt_tiny_lm");

const TOKENIZER_PATH = path.join(MODEL_DIR, "tokenizer.json");

const MAX_VOCAB_SIZE = 512;
const SEQUENCE_LENGTH = 1;

// Start deliberately small. Make this work before scaling.
const EMBEDDING_SIZE = 64;
const HIDDEN_SIZE = 128;

const BATCH_SIZE = 16;
const STEPS_PER_EPOCH = 500;
const EPOCHS = 30;

const LEARNING_RATE = 0.003;
const GRADIENT_CLIP = 1.0;

type ModelMeta = {
  architecture: string;
  vocabularySize: number;
  embeddingSize: number;
  hiddenSize: number;
  sequenceLength: number;
  epochs: number;
  learningRate: number;
};

function zeros(size: number): Float32Array {
  return new Float32Array(size);
}

function randomValues(size: number, scale: number): Float32Array {
  const values = new Float32Array(size);

  for (let i = 0; i < size; i++) {
    values[i] = (Math.random() * 2 - 1) * scale;
  }

  return values;
}

function addArrays(
  left: Float32Array,
  right: Float32Array
): Float32Array {
  if (left.length !== right.length) {
    throw new Error(
      `Add mismatch: ${left.length} versus ${right.length}.`
    );
  }

  const result = new Float32Array(left.length);

  for (let i = 0; i < result.length; i++) {
    result[i] = left[i] + right[i];
  }

  return result;
}

function addInto(
  destination: Float32Array,
  source: Float32Array
): void {
  if (destination.length !== source.length) {
    throw new Error(
      `Gradient accumulation mismatch: ${destination.length} versus ${source.length}.`
    );
  }

  for (let i = 0; i < destination.length; i++) {
    destination[i] += source[i];
  }
}

function reluArray(values: Float32Array): Float32Array {
  const result = new Float32Array(values.length);

  for (let i = 0; i < values.length; i++) {
    result[i] = Math.max(0, values[i]);
  }

  return result;
}

function reluBackwardArray(
  gradient: Float32Array,
  preActivation: Float32Array
): Float32Array {
  if (gradient.length !== preActivation.length) {
    throw new Error("ReLU backward shape mismatch.");
  }

  const result = new Float32Array(gradient.length);

  for (let i = 0; i < gradient.length; i++) {
    result[i] = preActivation[i] > 0 ? gradient[i] : 0;
  }

  return result;
}

function clipGradient(
  values: Float32Array,
  limit: number
): Float32Array {
  const clipped = new Float32Array(values.length);

  for (let i = 0; i < values.length; i++) {
    clipped[i] = Math.max(
      -limit,
      Math.min(limit, values[i])
    );
  }

  return clipped;
}

function isFiniteArray(values: Float32Array): boolean {
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) {
      return false;
    }
  }

  return true;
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

function oneHot(
  tokenId: number,
  vocabularySize: number
): Float32Array {
  if (tokenId < 0 || tokenId >= vocabularySize) {
    throw new Error(`Invalid token ID ${tokenId}.`);
  }

  const vector = zeros(vocabularySize);
  vector[tokenId] = 1;
  return vector;
}

function outputGradient(
  probabilities: Float32Array,
  targetId: number
): Float32Array {
  const gradient = new Float32Array(probabilities);
  gradient[targetId] -= 1;
  return gradient;
}

function saveTensor(filePath: string, tensor: Tensor): void {
  const values = tensor.download();

  fs.writeFileSync(
    filePath,
    Buffer.from(
      values.buffer,
      values.byteOffset,
      values.byteLength
    )
  );
}

function destroyAll(tensors: Tensor[]): void {
  for (const tensor of tensors) {
    tensor.destroy();
  }
}

class TinyOshpytLM {
  readonly vocabularySize: number;

  // Embedding table: [vocab, embedding]
  readonly tokenEmbedding: Tensor;

  // Dense layers:
  // [embedding, hidden] -> [hidden, hidden] -> [hidden, vocab]
  readonly W1: Tensor;
  readonly W2: Tensor;
  readonly Wout: Tensor;

  constructor(vocabularySize: number) {
    this.vocabularySize = vocabularySize;

    this.tokenEmbedding = Tensor.fromArray(
      randomValues(
        vocabularySize * EMBEDDING_SIZE,
        Math.sqrt(2 / vocabularySize)
      ),
      vocabularySize,
      EMBEDDING_SIZE
    );

    this.W1 = Tensor.fromArray(
      randomValues(
        EMBEDDING_SIZE * HIDDEN_SIZE,
        Math.sqrt(2 / EMBEDDING_SIZE)
      ),
      EMBEDDING_SIZE,
      HIDDEN_SIZE
    );

    this.W2 = Tensor.fromArray(
      randomValues(
        HIDDEN_SIZE * HIDDEN_SIZE,
        Math.sqrt(2 / HIDDEN_SIZE)
      ),
      HIDDEN_SIZE,
      HIDDEN_SIZE
    );

    this.Wout = Tensor.fromArray(
      randomValues(
        HIDDEN_SIZE * vocabularySize,
        Math.sqrt(2 / HIDDEN_SIZE)
      ),
      HIDDEN_SIZE,
      vocabularySize
    );
  }

  forward(tokenId: number): {
    input: Tensor;
    embedding: Tensor;
    z1: Tensor;
    h1: Tensor;
    z2: Tensor;
    h2: Tensor;
    logits: Tensor;
    probabilities: Tensor;
  } {
    const input = Tensor.fromArray(
      oneHot(tokenId, this.vocabularySize),
      1,
      this.vocabularySize
    );

    const embedding = Tensor.allocate(1, EMBEDDING_SIZE);
    const z1 = Tensor.allocate(1, HIDDEN_SIZE);
    const h1 = Tensor.allocate(1, HIDDEN_SIZE);
    const z2 = Tensor.allocate(1, HIDDEN_SIZE);
    const h2 = Tensor.allocate(1, HIDDEN_SIZE);
    const logits = Tensor.allocate(1, this.vocabularySize);
    const probabilities = Tensor.allocate(1, this.vocabularySize);

    input.matmulTo(this.tokenEmbedding, embedding);

    embedding.matmulTo(this.W1, z1);
    h1.update(reluArray(z1.download()));

    h1.matmulTo(this.W2, z2);
    h2.update(reluArray(z2.download()));

    h2.matmulTo(this.Wout, logits);
    probabilities.update(logits.download());
    probabilities.softmax();

    return {
      input,
      embedding,
      z1,
      h1,
      z2,
      h2,
      logits,
      probabilities,
    };
  }

  trainOne(inputId: number, targetId: number): {
    loss: number;
    correct: boolean;
  } {
    const step = this.forward(inputId);

    try {
      const probabilities = step.probabilities.download();
      const probability = Math.max(
        probabilities[targetId],
        1e-12
      );

      const loss = -Math.log(probability);
      const correct = argmax(probabilities) === targetId;

      // dLogits = softmax(logits) - oneHot(target)
      const dLogits = Tensor.fromArray(
        outputGradient(probabilities, targetId),
        1,
        this.vocabularySize
      );

      const dWout = Tensor.allocate(
        HIDDEN_SIZE,
        this.vocabularySize
      );

      const dh2 = Tensor.allocate(1, HIDDEN_SIZE);

      dWout.backwardTo(step.h2, dLogits);
      dh2.gradInputTo(this.Wout, dLogits);

      const dz2Values = reluBackwardArray(
        dh2.download(),
        step.z2.download()
      );

      const dz2 = Tensor.fromArray(
        dz2Values,
        1,
        HIDDEN_SIZE
      );

      const dW2 = Tensor.allocate(
        HIDDEN_SIZE,
        HIDDEN_SIZE
      );

      const dh1 = Tensor.allocate(1, HIDDEN_SIZE);

      dW2.backwardTo(step.h1, dz2);
      dh1.gradInputTo(this.W2, dz2);

      const dz1Values = reluBackwardArray(
        dh1.download(),
        step.z1.download()
      );

      const dz1 = Tensor.fromArray(
        dz1Values,
        1,
        HIDDEN_SIZE
      );

      const dW1 = Tensor.allocate(
        EMBEDDING_SIZE,
        HIDDEN_SIZE
      );

      const dEmbedding = Tensor.allocate(
        1,
        EMBEDDING_SIZE
      );

      dW1.backwardTo(step.embedding, dz1);
      dEmbedding.gradInputTo(this.W1, dz1);

      const dTokenEmbedding = Tensor.allocate(
        this.vocabularySize,
        EMBEDDING_SIZE
      );

      dTokenEmbedding.backwardTo(step.input, dEmbedding);

      const rawGradients = [
        dTokenEmbedding.download(),
        dW1.download(),
        dW2.download(),
        dWout.download(),
      ];

      if (!rawGradients.every(isFiniteArray)) {
        throw new Error(
          "Non-finite gradient detected; lower the learning rate."
        );
      }

      const clippedEmbeddingGradient = Tensor.fromArray(
        clipGradient(rawGradients[0], GRADIENT_CLIP),
        this.vocabularySize,
        EMBEDDING_SIZE
      );

      const clippedW1Gradient = Tensor.fromArray(
        clipGradient(rawGradients[1], GRADIENT_CLIP),
        EMBEDDING_SIZE,
        HIDDEN_SIZE
      );

      const clippedW2Gradient = Tensor.fromArray(
        clipGradient(rawGradients[2], GRADIENT_CLIP),
        HIDDEN_SIZE,
        HIDDEN_SIZE
      );

      const clippedWoutGradient = Tensor.fromArray(
        clipGradient(rawGradients[3], GRADIENT_CLIP),
        HIDDEN_SIZE,
        this.vocabularySize
      );

      this.tokenEmbedding.optimizerStep(
        clippedEmbeddingGradient,
        LEARNING_RATE
      );
      this.W1.optimizerStep(
        clippedW1Gradient,
        LEARNING_RATE
      );
      this.W2.optimizerStep(
        clippedW2Gradient,
        LEARNING_RATE
      );
      this.Wout.optimizerStep(
        clippedWoutGradient,
        LEARNING_RATE
      );

      destroyAll([
        dLogits,
        dWout,
        dh2,
        dz2,
        dW2,
        dh1,
        dz1,
        dW1,
        dEmbedding,
        dTokenEmbedding,
        clippedEmbeddingGradient,
        clippedW1Gradient,
        clippedW2Gradient,
        clippedWoutGradient,
      ]);

      return { loss, correct };
    } finally {
      destroyAll([
        step.input,
        step.embedding,
        step.z1,
        step.h1,
        step.z2,
        step.h2,
        step.logits,
        step.probabilities,
      ]);
    }
  }

  save(modelDir: string, tokenizer: OshpytTokenizer, epoch: number): void {
    fs.mkdirSync(modelDir, { recursive: true });

    saveTensor(
      path.join(modelDir, "token_embedding.bin"),
      this.tokenEmbedding
    );
    saveTensor(path.join(modelDir, "W1.bin"), this.W1);
    saveTensor(path.join(modelDir, "W2.bin"), this.W2);
    saveTensor(path.join(modelDir, "Wout.bin"), this.Wout);

    const meta: ModelMeta = {
      architecture: "oshpyt_tiny_token_embedding_relu_lm",
      vocabularySize: this.vocabularySize,
      embeddingSize: EMBEDDING_SIZE,
      hiddenSize: HIDDEN_SIZE,
      sequenceLength: SEQUENCE_LENGTH,
      epochs: epoch,
      learningRate: LEARNING_RATE,
    };

    fs.writeFileSync(
      path.join(modelDir, "model_meta.json"),
      JSON.stringify(meta, null, 2)
    );

    tokenizer.save(path.join(modelDir, "tokenizer.json"));
  }

  destroy(): void {
    destroyAll([
      this.tokenEmbedding,
      this.W1,
      this.W2,
      this.Wout,
    ]);
  }
}

async function main(): Promise<void> {
  console.log("--- OSHPYT TINY LANGUAGE MODEL TRAINING ---");

  if (!fs.existsSync(DATA_PATH)) {
    throw new Error(`Missing training corpus: ${DATA_PATH}`);
  }

  const corpus = fs.readFileSync(DATA_PATH, "utf8");

  const tokenizer = new OshpytTokenizer();
  tokenizer.buildVocab(corpus, MAX_VOCAB_SIZE);

  const dataset = new TextDataset(
    corpus,
    tokenizer,
    SEQUENCE_LENGTH
  );

  console.log(
    `Vocabulary: ${tokenizer.vocabSize}; training positions: ${dataset.length}`
  );

  const model = new TinyOshpytLM(tokenizer.vocabSize);

  try {
    for (let epoch = 1; epoch <= EPOCHS; epoch++) {
      let totalLoss = 0;
      let totalCorrect = 0;
      let totalPredictions = 0;

      for (let batchIndex = 0; batchIndex < STEPS_PER_EPOCH; batchIndex++) {
        const batch = dataset.randomBatch(BATCH_SIZE);

        for (let item = 0; item < BATCH_SIZE; item++) {
          const inputId = batch.inputIds[item];
          const targetId = batch.targetIds[item];

          const result = model.trainOne(inputId, targetId);

          totalLoss += result.loss;
          totalPredictions++;

          if (result.correct) {
            totalCorrect++;
          }
        }
      }

      const averageLoss =
        totalLoss / Math.max(totalPredictions, 1);

      const accuracy =
        (totalCorrect / Math.max(totalPredictions, 1)) * 100;

      console.log(
        `Epoch ${epoch}/${EPOCHS} ` +
          `Loss=${averageLoss.toFixed(4)} ` +
          `Accuracy=${accuracy.toFixed(2)}%`
      );

      model.save(MODEL_DIR, tokenizer, epoch);
    }

    console.log("\nOSHPYT: Tiny LM training complete.");
    console.log(`Saved model: ${MODEL_DIR}`);
  } finally {
    model.destroy();
  }
}

main().catch((error) => {
  console.error(
    "CRITICAL TRAINING ERROR:",
    error instanceof Error ? error.message : error
  );

  process.exitCode = 1;
});