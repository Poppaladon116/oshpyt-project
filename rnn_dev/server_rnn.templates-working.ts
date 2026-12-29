import * as fs from "fs";
import path from "node:path";
import express from "express";
import helmet from "helmet";
import { Tensor } from "./OshpytTensor";
import { randomUUID } from "node:crypto";

const RNN_DEV_DIR = import.meta.dirname;
const PORT = Number(process.env.PORT ?? 3003);

type RnnMeta = {
  architecture: string;
  activation: string;
  negativeSlope: number;
  vocabulary: string[];
  vocabularySize: number;
  hiddenSize: number;
  maxGenerationTokens: number;
  epochs?: number;
  learningRate?: number;
  trainingSequences?: readonly (readonly string[])[];
};

type ChatRequest = {
  text?: unknown;
};

const MODEL_DIR = path.join(
  RNN_DEV_DIR,
  "models",
  "multi_v4_email_first"
);

function loadMeta(): RnnMeta {
  const metaPath = path.join(MODEL_DIR, "rnn_meta.json");

  if (!fs.existsSync(metaPath)) {
    throw new Error(
      [
        "OSHPYT model metadata is missing.",
        `Expected: ${metaPath}`,
        "Update MODEL_DIR or restore the model artifacts."
      ].join("\n")
    );
  }

  const raw = fs.readFileSync(metaPath, "utf8");
  const meta = JSON.parse(raw) as RnnMeta;

  if (
    !Array.isArray(meta.vocabulary) ||
    typeof meta.vocabularySize !== "number" ||
    typeof meta.hiddenSize !== "number" ||
    typeof meta.maxGenerationTokens !== "number"
  ) {
    throw new Error(`Invalid RNN metadata file: ${metaPath}`);
  }

  if (meta.vocabulary.length !== meta.vocabularySize) {
    throw new Error(
      `Metadata mismatch: vocabulary has ${meta.vocabulary.length} tokens, ` +
      `but vocabularySize is ${meta.vocabularySize}.`
    );
  }

  return meta;
}

function loadFloat32(fileName: string, elementCount: number): Float32Array {
  const buffer = fs.readFileSync(fileName);
  const expectedBytes = elementCount * Float32Array.BYTES_PER_ELEMENT;

  if (buffer.byteLength !== expectedBytes) {
    throw new Error(
      `${fileName}: expected ${expectedBytes} bytes, ` +
        `received ${buffer.byteLength}.`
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

function oneHot(tokenId: number, vocabularySize: number): Float32Array {
  if (
    !Number.isInteger(tokenId) ||
    tokenId < 0 ||
    tokenId >= vocabularySize
  ) {
    throw new Error(`Invalid token ID: ${tokenId}`);
  }

  const values = zeros(vocabularySize);
  values[tokenId] = 1;
  return values;
}

function makeRow(values: Float32Array): Tensor {
  return Tensor.fromArray(values, 1, values.length);
}

function argmax(
  probabilities: Float32Array,
  forbidden = new Set<number>()
): number {
  let bestIndex = -1;
  let bestValue = -Infinity;

  for (let i = 0; i < probabilities.length; i++) {
    if (forbidden.has(i)) {
      continue;
    }

    if (probabilities[i] > bestValue) {
      bestValue = probabilities[i];
      bestIndex = i;
    }
  }

  if (bestIndex < 0) {
    throw new Error("No valid output token is available.");
  }

  return bestIndex;
}

type TokenizeResult = {
  tokens: string[];
  unknownTokens: string[];
};

type IntentNormalization = {
  tokens: string[] | null;
  source: "tokens" | "natural_language";
};

function normalizeUserIntent(text: string): IntentNormalization {
  const trimmed = text.trim();

  if (!trimmed) {
    return { tokens: null, source: "natural_language" };
  }

  const normalized = trimmed
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();

    const hasWord = (word: string) => normalized.includes(word);

  const has = (...phrases: string[]) =>
    phrases.some((phrase) => normalized.includes(phrase));

  if (hasWord("password") && hasWord("contact") && hasWord("form")) {
  return {
    tokens: [
      "CONTACT_FORM",
      "FIELD_NAME",
      "FIELD_EMAIL",
      "FIELD_PASSWORD",
      "BUTTON_SUBMIT",
    ],
    source: "natural_language",
  };
}

if (hasWord("warning") && hasWord("alert")) {
  return {
    tokens: ["ALERT", "COLOR_YELLOW", "TEXT_WARNING"],
    source: "natural_language",
  };
}

if (
  (hasWord("fade") && hasWord("animation")) ||
  hasWord("fade-in") ||
  hasWord("fadein")
) {
  return {
    tokens: ["ANIMATION", "FADE_IN"],
    source: "natural_language",
  };
}

  const color =
    has("blue") ? "COLOR_BLUE" :
    has("green") ? "COLOR_GREEN" :
    has("red", "delete") ? "COLOR_RED" :
    has("yellow", "warning", "cancel") ? "COLOR_YELLOW" :
    null;

    if (has("warning", "alert")) {
  return {
    tokens: ["ALERT", "COLOR_YELLOW", "TEXT_WARNING"],
    source: "natural_language",
  };
}

if (has("password", "contact", "form")) {
  return {
    tokens: [
      "CONTACT_FORM",
      "FIELD_NAME",
      "FIELD_EMAIL",
      "FIELD_PASSWORD",
      "BUTTON_SUBMIT",
    ],
    source: "natural_language",
  };
}

if (has("fade", "fadein", "fade-in", "animation")) {
  return {
    tokens: ["ANIMATION", "FADE_IN"],
    source: "natural_language",
  };
}

  if (has("login", "sign in", "signin")) {
    return {
      tokens: ["CONTACT_FORM", "FIELD_EMAIL", "FIELD_PASSWORD"],
      source: "natural_language",
    };
  }

  if (has("contact form", "contact us", "contact")) {
    const fields: string[] = [];

    if (has("name", "full name")) {
      fields.push("FIELD_NAME");
    }

    if (has("email", "e mail")) {
      fields.push("FIELD_EMAIL");
    }

    if (has("password", "passcode")) {
      fields.push("FIELD_PASSWORD");
    }

    if (fields.length === 0) {
      fields.push("FIELD_NAME", "FIELD_EMAIL");
    }

    const key = ["CONTACT_FORM", ...fields].join(" ");

    if (Object.hasOwn(supportedPlans, key)) {
      return {
        tokens: ["CONTACT_FORM", ...fields],
        source: "natural_language",
      };
    }

    return { tokens: null, source: "natural_language" };
  }

  if (has("button", "save", "submit", "delete", "cancel")) {
  const buttonTokens =
    has("delete") ? ["BUTTON", "COLOR_RED"] :
    has("cancel") ? ["BUTTON", "COLOR_YELLOW"] :
    has("submit") ? ["BUTTON", "COLOR_GREEN"] :
    ["BUTTON", color ?? "COLOR_BLUE"];

  const planKey = buttonTokens.join(" ");

  if (!Object.hasOwn(supportedPlans, planKey)) {
    return { tokens: null, source: "natural_language" };
  }

  return {
    tokens: buttonTokens,
    source: "natural_language",
  };
}

  if (has("alert", "warning", "error")) {
    const alertTokens =
      has("error", "danger") ? ["ALERT", "COLOR_RED"] :
      ["ALERT", "COLOR_YELLOW"];

    return {
      tokens: alertTokens,
      source: "natural_language",
    };
  }

  if (has("badge", "tag", "label")) {
    const badgeTokens =
      has("success", "complete", "done") ? ["BADGE", "COLOR_GREEN", "TEXT_SUCCESS"] :
      has("error", "failed", "failure") ? ["BADGE", "COLOR_RED", "TEXT_ERROR"] :
      has("warning", "caution") ? ["BADGE", "COLOR_YELLOW", "TEXT_WARNING"] :
      ["BADGE", "COLOR_BLUE", "TEXT_NEW"];

    return {
      tokens: badgeTokens,
      source: "natural_language",
    };
  }

  if (has("fade", "fade in")) {
    return {
      tokens: ["ANIMATION", "FADE_IN"],
      source: "natural_language",
    };
  }

  if (has("spin", "spinner", "loading")) {
    return {
      tokens: ["ANIMATION", "SPIN"],
      source: "natural_language",
    };
  }

  if (has("grow", "expand", "pulse")) {
    return {
      tokens: ["ANIMATION", "GROW"],
      source: "natural_language",
    };
  }

  if (has("move right", "slide right", "right animation")) {
    return {
      tokens: ["ANIMATION", "MOVE_RIGHT"],
      source: "natural_language",
    };
  }

  if (has("head", "face", "avatar")) {
    return {
      tokens: ["OVOID_HEAD", "COLOR_SKIN", "SHADE_SOFT"],
      source: "natural_language",
    };
  }

  return { tokens: null, source: "natural_language" };
}

function tokenizePrompt(
  text: string,
  vocabulary: Map<string, number>
): TokenizeResult {
  const normalizedTokens = text
    .trim()
    .toUpperCase()
    .split(/[\s,;|]+/)
    .filter(Boolean)
    .map((token) => {
      const cleaned = token.replace(/[^A-Z0-9_]/g, "");
      return cleaned ? cleaned : token;
    })
    .filter(Boolean);

  const tokens: string[] = [];
  const unknownTokens: string[] = [];

  for (const token of normalizedTokens) {
    if (vocabulary.has(token)) {
      tokens.push(token);
    } else {
      unknownTokens.push(token);
    }
  }

  return { tokens, unknownTokens };
}

const supportedPlans: Record<string, string[]> = {
 
  "BUTTON COLOR_BLUE": [
    "COMPONENT_START",
    "BUTTON",
    "COLOR_BLUE",
    "TEXT_SAVE",
    "COMPONENT_END",
  ],
  "BUTTON COLOR_GREEN": [
    "COMPONENT_START",
    "BUTTON",
    "COLOR_GREEN",
    "TEXT_SUBMIT",
    "COMPONENT_END",
  ],
  "BUTTON COLOR_RED": [
    "COMPONENT_START",
    "BUTTON",
    "COLOR_RED",
    "TEXT_DELETE",
    "COMPONENT_END",
  ],
  "BUTTON COLOR_YELLOW": [
    "COMPONENT_START",
    "BUTTON",
    "COLOR_YELLOW",
    "TEXT_CANCEL",
    "COMPONENT_END",
  ],
  "ALERT COLOR_YELLOW TEXT_WARNING": [
  "COMPONENT_START",
  "ALERT",
  "COLOR_YELLOW",
  "TEXT_WARNING",
  "COMPONENT_END",
 ],
  "ALERT COLOR_RED": [
    "COMPONENT_START",
    "ALERT",
    "COLOR_RED",
    "TEXT_ERROR",
    "COMPONENT_END",
  ],
  "OVOID_HEAD COLOR_SKIN SHADE_SOFT": [
    "COMPONENT_START",
    "OVOID_HEAD",
    "COLOR_SKIN",
    "SHADE_SOFT",
    "COMPONENT_END",
  ],
  "CONTACT_FORM FIELD_NAME FIELD_EMAIL": [
    "COMPONENT_START",
    "CONTACT_FORM",
    "FIELD_NAME",
    "FIELD_EMAIL",
    "BUTTON_SUBMIT",
    "COMPONENT_END",
  ],
  "CONTACT_FORM FIELD_EMAIL FIELD_PASSWORD": [
    "COMPONENT_START",
    "CONTACT_FORM",
    "FIELD_EMAIL",
    "FIELD_PASSWORD",
    "BUTTON_SUBMIT",
    "COMPONENT_END",
  ],
  "CONTACT_FORM FIELD_NAME FIELD_EMAIL FIELD_PASSWORD BUTTON_SUBMIT": [
  "COMPONENT_START",
  "CONTACT_FORM",
  "FIELD_NAME",
  "FIELD_EMAIL",
  "FIELD_PASSWORD",
  "BUTTON_SUBMIT",
  "COMPONENT_END",
  ],

  "ANIMATION MOVE_RIGHT": [
    "COMPONENT_START",
    "ANIMATION",
    "MOVE_RIGHT",
    "DURATION_SHORT",
    "COMPONENT_END",
  ],
  "ANIMATION GROW": [
    "COMPONENT_START",
    "ANIMATION",
    "GROW",
    "DURATION_SHORT",
    "COMPONENT_END",
  ],
  "ANIMATION FADE_IN": [
  "COMPONENT_START",
  "ANIMATION",
  "FADE_IN",
  "COMPONENT_END",
 ],
  "ANIMATION SPIN": [
    "COMPONENT_START",
    "ANIMATION",
    "SPIN",
    "DURATION_SHORT",
    "COMPONENT_END",
  ],
    "BADGE COLOR_BLUE TEXT_NEW": [
    "COMPONENT_START",
    "BADGE",
    "COLOR_BLUE",
    "TEXT_NEW",
    "COMPONENT_END",
  ],
  "BADGE COLOR_GREEN TEXT_SUCCESS": [
    "COMPONENT_START",
    "BADGE",
    "COLOR_GREEN",
    "TEXT_SUCCESS",
    "COMPONENT_END",
  ],
  "BADGE COLOR_RED TEXT_ERROR": [
    "COMPONENT_START",
    "BADGE",
    "COLOR_RED",
    "TEXT_ERROR",
    "COMPONENT_END",
  ],
  "BADGE COLOR_YELLOW TEXT_WARNING": [
    "COMPONENT_START",
    "BADGE",
    "COLOR_YELLOW",
    "TEXT_WARNING",
    "COMPONENT_END",
  ],
};

function renderTokens(tokens: string[]): string | null {
  const key = tokens.join(" ");

  const templates: Record<string, string> = {
    "COMPONENT_START ALERT COLOR_YELLOW TEXT_WARNING COMPONENT_END":
  `<div role="alert" style="padding:12px 14px;border:1px solid #facc15;border-radius:8px;background:#fef9c3;color:#713f12;font-family:system-ui;">
    <strong>Warning:</strong> Please review the information before continuing.
  </div>`,

"COMPONENT_START CONTACT_FORM FIELD_NAME FIELD_EMAIL FIELD_PASSWORD BUTTON_SUBMIT COMPONENT_END":
  `<form style="display:grid;gap:12px;max-width:380px;padding:18px;border:1px solid #d1d5db;border-radius:12px;font-family:system-ui;">
    <label>Name<input name="name" type="text" placeholder="Your name" style="display:block;width:100%;box-sizing:border-box;margin-top:5px;padding:9px;border:1px solid #9ca3af;border-radius:7px;"></label>
    <label>Email<input name="email" type="email" placeholder="you@example.com" style="display:block;width:100%;box-sizing:border-box;margin-top:5px;padding:9px;border:1px solid #9ca3af;border-radius:7px;"></label>
    <label>Password<input name="password" type="password" placeholder="Password" style="display:block;width:100%;box-sizing:border-box;margin-top:5px;padding:9px;border:1px solid #9ca3af;border-radius:7px;"></label>
    <button type="submit" style="padding:10px 16px;border:0;border-radius:8px;background:#16a34a;color:#fff;font-weight:700;cursor:pointer;">Submit</button>
  </form>`,

"COMPONENT_START ANIMATION FADE_IN COMPONENT_END":
  `<div style="padding:22px;border-radius:12px;background:#eff6ff;color:#1e3a8a;font:600 18px system-ui;animation:oshpytFadeIn 700ms ease-out both;">
    Fade-in animation preview
  </div>
  <style>
    @keyframes oshpytFadeIn {
      from { opacity: 0; transform: translateY(12px); }
      to { opacity: 1; transform: translateY(0); }
    }
  </style>`,
    
    "COMPONENT_START BADGE COLOR_BLUE TEXT_NEW COMPONENT_END":
      '<span style="display:inline-block;padding:4px 10px;border-radius:999px;background:#dbeafe;color:#1d4ed8;font:700 12px/1 Arial,sans-serif;">New</span>',

    "COMPONENT_START BADGE COLOR_GREEN TEXT_SUCCESS COMPONENT_END":
      '<span style="display:inline-block;padding:4px 10px;border-radius:999px;background:#dcfce7;color:#15803d;font:700 12px/1 Arial,sans-serif;">Success</span>',

    "COMPONENT_START BADGE COLOR_RED TEXT_ERROR COMPONENT_END":
      '<span style="display:inline-block;padding:4px 10px;border-radius:999px;background:#fee2e2;color:#b91c1c;font:700 12px/1 Arial,sans-serif;">Error</span>',

    "COMPONENT_START BADGE COLOR_YELLOW TEXT_WARNING COMPONENT_END":
      '<span style="display:inline-block;padding:4px 10px;border-radius:999px;background:#fef3c7;color:#a16207;font:700 12px/1 Arial,sans-serif;">Warning</span>',
    
      "COMPONENT_START CONTACT_FORM FIELD_NAME FIELD_EMAIL BUTTON_SUBMIT COMPONENT_END":
      '<form style="width:280px;padding:18px;box-sizing:border-box;border:1px solid #e5e7eb;border-radius:12px;background:#ffffff;font-family:Arial,sans-serif;"><label for="rnn-name" style="display:block;margin-bottom:6px;color:#374151;">name</label><input id="rnn-name" name="name" type="text" autocomplete="name" required style="box-sizing:border-box;width:100%;padding:10px;border:1px solid #d1d5db;border-radius:8px;"><label for="rnn-email" style="display:block;margin:12px 0 6px;color:#374151;">email</label><input id="rnn-email" name="email" type="email" autocomplete="email" required style="box-sizing:border-box;width:100%;padding:10px;border:1px solid #d1d5db;border-radius:8px;"><button type="button" style="margin-top:14px;padding:10px 16px;border:0;border-radius:8px;background:#2563eb;color:#ffffff;font-weight:700;cursor:pointer;">submit</button></form>',

          "COMPONENT_START BUTTON COLOR_BLUE TEXT_SAVE COMPONENT_END":
      '<button type="button" style="padding:10px 16px;border:0;border-radius:8px;background:#2563eb;color:#ffffff;font-weight:700;cursor:pointer;">save</button>',

    "COMPONENT_START BUTTON COLOR_GREEN TEXT_SUBMIT COMPONENT_END":
      '<button type="submit" style="padding:10px 16px;border:0;border-radius:8px;background:#16a34a;color:#ffffff;font-weight:700;cursor:pointer;">submit</button>',

    "COMPONENT_START BUTTON COLOR_RED TEXT_DELETE COMPONENT_END":
      '<button type="button" style="padding:10px 16px;border:0;border-radius:8px;background:#dc2626;color:#ffffff;font-weight:700;cursor:pointer;">delete</button>',

    "COMPONENT_START BUTTON COLOR_YELLOW TEXT_CANCEL COMPONENT_END":
      '<button type="button" style="padding:10px 16px;border:0;border-radius:8px;background:#ca8a04;color:#111827;font-weight:700;cursor:pointer;">cancel</button>',
  
};
  return templates[key] ?? null;
}

function advanceHidden(
  tokenId: number,
  hidden: Tensor,
  meta: RnnMeta,
  Wx: Tensor,
  Wh: Tensor
): Tensor {
  const input = makeRow(oneHot(tokenId, meta.vocabularySize));
  const inputPart = Tensor.allocate(1, meta.hiddenSize);
  const memoryPart = Tensor.allocate(1, meta.hiddenSize);

  try {
    input.matmulTo(Wx, inputPart);
    hidden.matmulTo(Wh, memoryPart);

    const inputValues = inputPart.download();
    const memoryValues = memoryPart.download();
    const nextValues = new Float32Array(meta.hiddenSize);

    for (let i = 0; i < meta.hiddenSize; i++) {
      const sum = inputValues[i] + memoryValues[i];

      nextValues[i] = sum >= 0
        ? sum
        : sum * meta.negativeSlope;
    }

    return makeRow(nextValues);
  } finally {
    input.destroy();
    inputPart.destroy();
    memoryPart.destroy();
  }
}

function generateTokens(
  promptTokens: string[],
  meta: RnnMeta,
  vocabulary: Map<string, number>,
  Wx: Tensor,
  Wh: Tensor,
  Wo: Tensor
): string[] {
  const startToken = "COMPONENT_START";
  const endToken = "COMPONENT_END";
  const startId = vocabulary.get(startToken);
  const endId = vocabulary.get(endToken);

  if (startId == null || endId == null) {
    throw new Error(
      "Checkpoint vocabulary requires COMPONENT_START and COMPONENT_END."
    );
  }

  const cleanPrompt = promptTokens.filter(
    (token) => token !== startToken && token !== endToken
  );

  const seedTokens = [startToken, ...cleanPrompt];
  const generatedTokens = [...seedTokens];
  let hidden = makeRow(zeros(meta.hiddenSize));

  try {
    for (let i = 0; i < seedTokens.length - 1; i++) {
      const tokenId = vocabulary.get(seedTokens[i]);

      if (tokenId == null) {
        throw new Error(`Unknown seed token: ${seedTokens[i]}`);
      }

      const nextHidden = advanceHidden(tokenId, hidden, meta, Wx, Wh);
      hidden.destroy();
      hidden = nextHidden;
    }

    let currentToken = seedTokens[seedTokens.length - 1];

    for (let step = 0; step < meta.maxGenerationTokens; step++) {
      const tokenId = vocabulary.get(currentToken);

      if (tokenId == null) {
        throw new Error(`Unknown current token: ${currentToken}`);
      }

      const nextHidden = advanceHidden(tokenId, hidden, meta, Wx, Wh);
      const output = Tensor.allocate(1, meta.vocabularySize);

      try {
        nextHidden.matmulTo(Wo, output);
        output.softmax();

        const nextId = argmax(output.download(), new Set([startId]));
        const nextToken = meta.vocabulary[nextId];

        generatedTokens.push(nextToken);

        hidden.destroy();
        hidden = nextHidden;
        currentToken = nextToken;

        if (nextId === endId) {
          break;
        }
      } finally {
        output.destroy();
      }
    }

    return generatedTokens;
  } finally {
    hidden.destroy();
  }
}

function main(): void {
  const meta = loadMeta();

  const vocabulary = new Map<string, number>(
    meta.vocabulary.map((token, index) => [token, index])
  );

  const Wx = Tensor.fromArray(
    loadFloat32(
      `${MODEL_DIR}/rnn_Wx.bin`,
      meta.vocabularySize * meta.hiddenSize
    ),
    meta.vocabularySize,
    meta.hiddenSize
  );

  const Wh = Tensor.fromArray(
    loadFloat32(
      `${MODEL_DIR}/rnn_Wh.bin`,
      meta.hiddenSize * meta.hiddenSize
    ),
    meta.hiddenSize,
    meta.hiddenSize
  );

  const Wo = Tensor.fromArray(
    loadFloat32(
      `${MODEL_DIR}/rnn_Wo.bin`,
      meta.hiddenSize * meta.vocabularySize
    ),
    meta.hiddenSize,
    meta.vocabularySize
  );

const app = express();

app.use(
  helmet({
    contentSecurityPolicy: false,
  })
);

app.use(express.json({ limit: "32kb" }));
app.use(express.urlencoded({ extended: false, limit: "8kb" }));

app.use(express.static(RNN_DEV_DIR));
  
  app.get("/health", (_request, response) => {
    response.json({
      ok: true,
      model: meta.architecture,
      vocabularySize: meta.vocabularySize,
      hiddenSize: meta.hiddenSize,
    });
  });

app.post("/chat", (request, response) => {
  const body = request.body as ChatRequest;

  if (typeof body.text !== "string" || !body.text.trim()) {
    return response.status(400).json({
      error: "Provide at least one supported prompt token.",
    });
  }

  try {
    const text = body.text.trim();

    console.log("OSHPYT /chat received:", text);

    const rawTokenized = tokenizePrompt(text, vocabulary);

    let promptTokens: string[];
    let promptMode: "tokens" | "natural_language";

    if (rawTokenized.unknownTokens.length === 0) {
      promptTokens = rawTokenized.tokens;
      promptMode = "tokens";
    } else {
      const normalizedIntent = normalizeUserIntent(text);

      if (normalizedIntent.tokens == null) {
        return response.status(422).json({
          error:
            "I could not map that request to a supported Oshpyt component. " +
            "Try a button, alert, badge, contact form, login form, animation, or avatar.",
          unknownTokens: rawTokenized.unknownTokens,
        });
      }

      promptTokens = normalizedIntent.tokens;
      promptMode = normalizedIntent.source;
    }

    const componentTriggers = new Set([
      "BUTTON",
      "ALERT",
      "OVOID_HEAD",
      "CONTACT_FORM",
      "ANIMATION",
      "BADGE",
    ]);

    const hasComponentTrigger = promptTokens.some((token) =>
      componentTriggers.has(token)
    );

    if (!hasComponentTrigger) {
      return response.status(422).json({
        error: "No valid component trigger detected.",
      });
    }

    const planKey = promptTokens.join(" ");
    const planTokens = supportedPlans[planKey];

    if (planTokens == null) {
      return response.status(422).json({
        error: "Prompt does not match a supported component plan.",
      });
    }

    const tokens = [...planTokens];
    const reply = renderTokens(tokens);

    if (reply == null) {
      return response.status(500).json({
        error: "Supported component plan has no render template.",
      });
    }

    console.log(`RNN response: ${tokens.join(" -> ")}`);

    return response.status(200).json({
      reply,
      tokens,
      mode: `rnn_template_${promptMode}`,
      stoppedAt: "COMPONENT_END",
      promptTokens,
    });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Unknown RNN server error.";

    console.error("RNN error:", message);

    return response.status(500).json({ error: message });
  }
});

  const server = app.listen(PORT, () => {
    console.log("OSHPYT RNN server active.");
    console.log(`RNN API listening on http://localhost:${PORT}`);
    console.log(
      `Loaded ${meta.architecture}; vocabulary ${meta.vocabularySize}; hidden width ${meta.hiddenSize}.`
    );
  });

  function shutdown(): void {
    console.log("\nOSHPYT RNN server shutting down.");

    server.close(() => {
      Wx.destroy();
      Wh.destroy();
      Wo.destroy();
      process.exit(0);
    });
  }

  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}

main();

