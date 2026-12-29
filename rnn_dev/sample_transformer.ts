// rnn_dev/sample_transformer.ts

import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { loadTokenizer } from "./New_tokenizer.js";
import { TransformerLM, generateTextWithModel } from "./transformer_lm.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT =
  path.basename(__dirname) === "dist"
    ? path.resolve(__dirname, "..", "..")
    : path.resolve(__dirname, "..");
const MODEL_DIR = path.join(PROJECT_ROOT, "models", "oshpyt_transformer_v1");
const TOKENIZER_DIR = path.join(MODEL_DIR, "tokenizer");

const TEMPERATURE = 0.5;
const TOP_K = 10;
const MAX_NEW_TOKENS = 48;

async function main(): Promise<void> {
  console.log("Loading tokenizer...");
  const tokenizer = loadTokenizer(TOKENIZER_DIR);

  console.log("Loading model...");
  const model = TransformerLM.loadCheckpoint(MODEL_DIR);

  const prompt = process.argv[2] ?? "The";
  const generated = generateTextWithModel(
    model,
    tokenizer,
    prompt,
    MAX_NEW_TOKENS,
    TEMPERATURE,
    TOP_K
  );

  console.log(`Prompt: "${prompt}"`);
  console.log(`Generated: ${prompt} ${generated}`);

  model.destroy();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
