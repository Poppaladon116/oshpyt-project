// rnn_dev/server_transformer.ts

import * as http from "node:http";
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

const PORT = 3000;
const TEMPERATURE = 0.5;
const TOP_K = 10;
const MAX_NEW_TOKENS = 64;

let tokenizer: ReturnType<typeof loadTokenizer> | null = null;
let model: TransformerLM | null = null;

export function generateResponse(
  prompt: string,
  loadedModel = model,
  loadedTokenizer = tokenizer,
  temperature = TEMPERATURE,
  maxNewTokens = MAX_NEW_TOKENS,
  topK = TOP_K
): string {
  if (!loadedTokenizer || !loadedModel) {
    throw new Error("Model not loaded.");
  }

  return generateTextWithModel(
    loadedModel,
    loadedTokenizer,
    prompt,
    maxNewTokens,
    temperature,
    topK
  );
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url ?? "/", `http://localhost:${PORT}`);

  if (url.pathname === "/health") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ status: "ok" }));
    return;
  }

  if (url.pathname === "/v1/chat/completions" && req.method === "POST") {
    let body = "";

    req.on("data", (chunk) => {
      body += chunk.toString();
    });

    req.on("end", () => {
      try {
        const data = JSON.parse(body);
        const messages = data.messages ?? [];

        const lastMessage =
          messages
            .filter((m: any) => m.role === "user")
            .pop() ?? { content: "" };

        const prompt = String(lastMessage.content ?? "");
        const reply = generateResponse(prompt);

        const response = {
          id: "oshpyt-" + Date.now(),
          object: "chat.completion",
          created: Math.floor(Date.now() / 1000),
          model: "oshpyt_transformer_v1",
          choices: [
            {
              index: 0,
              message: {
                role: "assistant",
                content: reply,
              },
              finish_reason: "stop",
            },
          ],
        };

        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify(response));
      } catch (err) {
        res.writeHead(400, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: "Invalid request" }));
      }
    });

    return;
  }

  res.writeHead(404, { "Content-Type": "application/json" });
  res.end(JSON.stringify({ error: "Not found" }));
});

async function main(): Promise<void> {
  console.log("Loading tokenizer...");
  tokenizer = loadTokenizer(TOKENIZER_DIR);

  console.log("Loading model...");
  model = TransformerLM.loadCheckpoint(MODEL_DIR);

  server.listen(PORT, () => {
    console.log(`Oshpyt transformer server listening on http://localhost:${PORT}`);
    console.log("Endpoints:");
    console.log("  GET  /health");
    console.log("  POST /v1/chat/completions");
  });
}

const isEntrypoint =
  process.argv[1] &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isEntrypoint) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
