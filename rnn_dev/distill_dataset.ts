// rnn_dev/distill_dataset.ts

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import {
  OSHPYT_V31_LANGUAGE_SPEC,
  OshpytAIBridge,
  stripCodeFences,
  verifyOshpytSyntax,
} from "../oshpyt_language/runtime/ai-bridge.js";

export type DistillCategory = "oshpyt" | "qa" | "app";

export interface DistillTurn {
  user: string;
  assistant: string;
}

export interface DistilledRecord {
  id: string;
  category: DistillCategory;
  topic: string;
  turns: DistillTurn[];
  document: string;
  verified: boolean;
  createdAt: string;
}

export interface DistillProgress {
  category: DistillCategory;
  topic: string;
  acceptedTotal: number;
  acceptedByCategory: Record<DistillCategory, number>;
  targetsByCategory: Record<DistillCategory, number>;
  rejected: number;
  repaired: number;
  apiCalls: number;
}

export interface DistillManifest {
  updatedAt: string;
  outJsonlPath: string;
  outCorpusPath: string;
  totals: Record<DistillCategory, number> & { all: number };
  stats: {
    apiCalls: number;
    repairedOshpyt: number;
    rejected: number;
    duplicatesSkipped: number;
  };
}

export interface DistillDatasetOptions {
  rootDir?: string;
  outJsonlPath?: string;
  outCorpusPath?: string;
  manifestPath?: string;
  oshpytCount?: number;
  qaCount?: number;
  appCount?: number;
  batchSize?: number;
  concurrency?: number;
  repairOshpyt?: boolean;
  maxRetriesPerBatch?: number;
  resume?: boolean;
  textModel?: string;
  codeModel?: string;
  fetchImpl?: typeof fetch;
  onProgress?: (stats: DistillProgress) => void;
}

const OSHPYT_TOPICS = [
  "typed variables, Constant constants, and modulo/arithmetic expressions",
  "Define functions with multiple parameters, Return values, and nested calls",
  "When / Otherwise conditionals with and / or / not Boolean logic",
  "While and Repeat loops using Break and Continue control flow",
  "List creation, Push, Pop, Length, .length property, and Python-style slicing",
  "Dict objects, bracket key access, Keys(), and Contains() lookups",
  "String concatenation, slicing, Split, Join, ToNumber, and ToString conversions",
  "Tensor literals, .shape inspection, 2D slicing, and ml.tensor MatMul / Add / Mul",
  "ml.tensor neural activations: GELU, RowSoftmax, TopKSample, and LastRow",
  "ml.tokenizer BPE training, encoding, decoding, and vocabulary inspection",
  "ml.transformer CausalLM forward pass, Load, and Save workflows",
  "ml.io reading, writing, directory creation, and existence checks",
  "ml.ai conversational workflows using AI.Ask, AI.Interact, and AI.WriteOshpyt",
  "classic math & CS algorithms (Fibonacci, primes, GCD, factorial, binary search)",
  "statistical computations on Lists (mean, min, max, prefix sums, dot product)",
  "input validation and defensive Fail error handling in OSHPYT utilities",
  "text parsing, simple token classification, and mini command dispatchers",
  "small neural-net linear layer forward pass combining Tensor literals and ml.tensor",
];

const QA_TOPICS = [
  "OSHPYT v3.1 variable declarations, Global vs Create vs Constant, and strong typing",
  "how to write OSHPYT v3.1 Define functions, Returns clauses, and Call statements",
  "debugging common OSHPYT syntax errors (missing semicolons, Wrong When/then braces)",
  "using OSHPYT v3.1 lists, dictionaries, and start:stop:stride slicing effectively",
  "how ml.tensor works with the native C++ OpenMP/AVX2 engine",
  "how BPE tokenization splits unknown words into subwords without failing",
  "Transformer self-attention, causal masking, RMSNorm, and GELU explained clearly",
  "how AdamW, gradient clipping, cosine learning rate, and SFT masking improve training",
  "classic data structures and algorithms (hash tables, stacks, queues, binary search)",
  "software engineering best practices (modularity, testing, API design, security)",
  "physics and astronomy fundamentals (gravity, orbits, optics, electromagnetism, stars)",
  "biology, chemistry, and thermodynamics everyday scientific explanations",
  "earth science, atmosphere, oceans, and renewable energy systems",
  "step-by-step problem solving, unit conversions, and practical reasoning",
];

const APP_TOPICS = [
  "clean standalone SVG vector diagrams (solar system, neural network, wave chart, compass)",
  "interactive unit converter and scientific calculator single-file HTML widgets",
  "timer, stopwatch, and Pomodoro focus countdown offline web apps",
  "CSS color palette generator and live contrast checker single-file HTML tools",
  "interactive physics/math visualizer (sine wave, projectile arc, bouncing particle canvas)",
  "compact offline study flashcard or quiz HTML mini-app",
  "dice roller, score tracker, or tic-tac-toe single-file interactive mini-game",
  "SVG data visualization bar/sparkline cards and dashboard badge templates",
  "SVG geometric mandalas, circuit board patterns, and clean app logos",
  "offline tip calculator, loan estimator, and percentage change HTML widgets",
  "interactive binary/hex converter and ASCII code inspector micro-tools",
  "live markdown or JSON formatter single-file offline textarea utilities",
  "SVG thermometer, speedometer gauge, and progress ring components",
  "offline habit tracker, checklist, and mini Kanban note card HTML widgets",
  "interactive metronome, BPM tapper, or CSS grid playground micro-apps",
  "SVG constellation maps, mountain landscapes, and pixel-grid icons",
];

const DIFFICULTY_ANGLES = [
  "practical everyday example",
  "clean educational walkthrough",
  "compact algorithmic pattern",
  "edge-case safe implementation",
  "interactive multi-step task",
  "minimal zero-bloat utility",
  "clear annotated beginner template",
  "visual step-by-step demonstration",
  "focused single-purpose micro-program",
  "creative geometric or math theme",
];

/**
 * Normalizes typography and strips non-ASCII characters so BPE vocab remains OOV-free.
 */
export function normalizeToCleanAscii(text: string): string {
  return text
    .replace(/\r\n/g, "\n")
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201C\u201D]/g, '"')
    .replace(/[\u2013\u2014]/g, "-")
    .replace(/\u2026/g, "...")
    .replace(/\u00D7/g, "*")
    .replace(/\u00F7/g, "/")
    .replace(/[^\x09\x0A\x20-\x7E]/g, "")
    .replace(/===/g, "---")
    .trim();
}

function cleanTurnText(text: string, rolePrefix?: "user" | "assistant"): string {
  let out = normalizeToCleanAscii(text);
  if (rolePrefix === "user") {
    out = out.replace(/^user\s*:\s*/i, "");
  } else if (rolePrefix === "assistant") {
    out = out.replace(/^assistant\s*:\s*/i, "");
  }
  return out.trim();
}

function extractPartialJsonObjects(text: string): any[] {
  const results: any[] = [];
  let inString = false;
  let escapeNext = false;
  let depth = 0;
  let objStart = -1;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inString) {
      if (escapeNext) {
        escapeNext = false;
      } else if (ch === "\\") {
        escapeNext = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }

    if (ch === '"') {
      inString = true;
      continue;
    }
    if (ch === "{") {
      if (depth === 0) objStart = i;
      depth += 1;
    } else if (ch === "}") {
      if (depth > 0) {
        depth -= 1;
        if (depth === 0 && objStart !== -1) {
          const slice = text.slice(objStart, i + 1);
          try {
            results.push(JSON.parse(slice));
          } catch {
            // Skip malformed individual object while salvaging neighboring objects.
          }
          objStart = -1;
        }
      }
    }
  }
  return results;
}

function extractJsonArray(rawText: string): any[] {
  const cleaned = stripCodeFences(rawText);
  try {
    const direct = JSON.parse(cleaned);
    if (Array.isArray(direct)) return direct;
    if (direct && Array.isArray(direct.items)) return direct.items;
    if (direct && Array.isArray(direct.examples)) return direct.examples;
  } catch {
    // Fall back to array span and per-object salvage.
  }

  const start = cleaned.indexOf("[");
  const end = cleaned.lastIndexOf("]");
  if (start !== -1 && end > start) {
    try {
      const parsed = JSON.parse(cleaned.slice(start, end + 1));
      if (Array.isArray(parsed)) return parsed;
    } catch {
      // Salvage complete individual `{...}` items even if one entry had an unescaped char.
    }
  }

  const salvaged = extractPartialJsonObjects(start !== -1 ? cleaned.slice(start) : cleaned);
  if (salvaged.length > 0) {
    return salvaged;
  }
  throw new Error("Gemini response did not contain a valid JSON array.");
}

export function formatRecordDocument(category: DistillCategory, turns: DistillTurn[]): string {
  const lines: string[] = [];
  for (const turn of turns) {
    const u = turn.user.trim();
    const a = turn.assistant.trim();
    lines.push(`User: ${u}`);
    if (category === "oshpyt" || category === "app" || a.includes("\n")) {
      lines.push("Assistant:");
      lines.push(a);
    } else {
      lines.push(`Assistant: ${a}`);
    }
  }
  return lines.join("\n");
}

function validateOshpytCandidate(
  prompt: string,
  codeRaw: string
):
  | { ok: true; turn: DistillTurn }
  | { ok: false; code: string; reason: string } {
  const cleanPrompt = cleanTurnText(prompt, "user");
  const cleanCode = normalizeToCleanAscii(stripCodeFences(codeRaw));

  if (cleanPrompt.length < 6 || cleanCode.length < 15) {
    return { ok: false, code: cleanCode, reason: "Prompt or code too short." };
  }

  const check = verifyOshpytSyntax(cleanCode);
  if (!check.ok) {
    return {
      ok: false,
      code: cleanCode,
      reason: `${check.phase} error at ${check.line}:${check.col}: ${check.message}`,
    };
  }
  if (check.statements < 1) {
    return { ok: false, code: cleanCode, reason: "No statements parsed." };
  }

  return { ok: true, turn: { user: cleanPrompt, assistant: cleanCode } };
}

function validateQaCandidate(rawTurns: unknown): { ok: true; turns: DistillTurn[] } | { ok: false; reason: string } {
  if (!Array.isArray(rawTurns) || rawTurns.length === 0) {
    return { ok: false, reason: "Empty turns array." };
  }

  const turns: DistillTurn[] = [];
  for (const t of rawTurns) {
    if (!t || typeof (t as any).user !== "string" || typeof (t as any).assistant !== "string") {
      continue;
    }
    const user = cleanTurnText((t as any).user, "user");
    const assistant = cleanTurnText((t as any).assistant, "assistant");
    if (user.length < 6 || assistant.length < 12) {
      continue;
    }
    turns.push({ user, assistant });
  }

  if (turns.length === 0) {
    return { ok: false, reason: "No valid user/assistant turns." };
  }
  return { ok: true, turns };
}

function validateAppCandidate(
  prompt: string,
  markupRaw: string
): { ok: true; turn: DistillTurn } | { ok: false; reason: string } {
  const cleanPrompt = cleanTurnText(prompt, "user");
  const stripped = stripCodeFences(markupRaw.replace(/^```(?:html|svg|xml)?\s*/i, "").replace(/```\s*$/, ""));
  const cleanMarkup = normalizeToCleanAscii(stripped);

  if (cleanPrompt.length < 6 || cleanMarkup.length < 40) {
    return { ok: false, reason: "Prompt or app markup too short." };
  }

  const lower = cleanMarkup.toLowerCase();
  const isSvg = lower.includes("<svg") && lower.includes("</svg>");
  const isHtml =
    (lower.includes("<!doctype html") || lower.includes("<html") || lower.includes("<div")) &&
    (lower.includes("</html>") || lower.includes("</svg>") || lower.includes("</script>") || lower.includes("</div>"));

  if (!isSvg && !isHtml) {
    return { ok: false, reason: "Missing valid self-contained HTML or SVG tags." };
  }

  const withoutXmlNs = cleanMarkup.replace(
    /\bxmlns(?::[a-z0-9_-]+)?\s*=\s*["']http:\/\/www\.w3\.org\/[^"']*["']/gi,
    ""
  );
  if (
    /https?:\/\//i.test(withoutXmlNs) ||
    /\blocalhost\b/i.test(withoutXmlNs) ||
    /<script[^>]+type\s*=\s*["']module["']/i.test(withoutXmlNs)
  ) {
    return { ok: false, reason: "App contains external URLs or non-offline module script." };
  }

  return { ok: true, turn: { user: cleanPrompt, assistant: cleanMarkup } };
}

function buildBatchPrompt(
  category: DistillCategory,
  topic: string,
  angle: string,
  count: number,
  batchIdx: number
): { system: string; prompt: string } {
  if (category === "oshpyt") {
    return {
      system:
        `${OSHPYT_V31_LANGUAGE_SPEC}\n` +
        `Also emit STRICT pure ASCII JSON with ZERO markdown outside strings.`,
      prompt:
        `Generate ${count} distinct, realistic training examples of User prompts paired with working OSHPYT v3.1 programs.\n` +
        `Focus area (batch ${batchIdx + 1}, style: ${angle}): ${topic}.\n` +
        `Rules for EVERY program:\n` +
        `1. Keep prompts diverse and natural (question or imperative instruction).\n` +
        `2. Keep each OSHPYT program concise (5 to 22 lines), pure ASCII, and 100% valid OSHPYT v3.1 syntax (note: comments start with '--', every statement ends with ';', blocks use '{ ... };', functions end with '} Returns <Type>;', lists/dicts use valid expressions).\n` +
        `3. Do NOT use unsupported features like classes, try/catch, or bare '==='.\n` +
        `Return ONLY a JSON array of objects matching:\n` +
        `[{"prompt":"Write an OSHPYT program to ...","code":"Create x as Number;\\n..."}]`,
    };
  }

  if (category === "qa") {
    return {
      system:
        `You are creating crisp, accurate multi-turn supervised fine-tuning dialogues for a compact AI assistant.\n` +
        `Keep every answer factual, direct, concise (1-4 sentences or short code snippet), and strictly pure ASCII.`,
      prompt:
        `Generate ${count} distinct 2-turn or 3-turn Q&A dialogues.\n` +
        `Topic focus (batch ${batchIdx + 1}, style: ${angle}): ${topic}.\n` +
        `Rules:\n` +
        `- Turn 1 is a realistic User question and clear Assistant answer; Turn 2 (and optional Turn 3) is a relevant follow-up.\n` +
        `- When showing OSHPYT code snippets, follow exact OSHPYT v3.1 syntax (Create/Set/Constant/Define ... Returns Type/When ... then/While/Log).\n` +
        `- Avoid '===' separators and non-ASCII symbols.\n` +
        `Return ONLY a JSON array of objects matching:\n` +
        `[{"turns":[{"user":"...","assistant":"..."},{"user":"...","assistant":"..."}]}]`,
    };
  }

  return {
    system:
      `You are building compact, self-contained, offline-first HTML and SVG mini-apps for supervised fine-tuning.\n` +
      `All examples MUST be pure ASCII, have zero external HTTP/CDN links, zero localhost calls, and no <script type="module">.`,
    prompt:
      `Generate ${count} distinct compact standalone HTML or SVG examples.\n` +
      `Focus (batch ${batchIdx + 1}, style: ${angle}): ${topic}.\n` +
      `Rules:\n` +
      `- Prefer compact pure SVG artwork/diagrams (viewBox, shapes, clean palette) or focused single-file HTML widgets (inline <style> and tiny vanilla <script>, keep each markup under 900 chars).\n` +
      `- Escape all newlines as \\n and double quotes properly inside JSON strings.\n` +
      `- Must render offline via file:// with no external links (W3C xmlns is fine).\n` +
      `Return ONLY a valid JSON array of objects matching:\n` +
      `[{"prompt":"Build a standalone ...","markup":"<svg xmlns=\\"http://www.w3.org/2000/svg\\" viewBox=\\"0 0 200 120\\">...</svg>"}]`,
  };
}

function loadExistingRecords(jsonlPath: string): DistilledRecord[] {
  if (!existsSync(jsonlPath)) return [];
  const lines = readFileSync(jsonlPath, "utf8").split(/\r?\n/);
  const records: DistilledRecord[] = [];
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      const parsed = JSON.parse(trimmed) as DistilledRecord;
      if (parsed && typeof parsed.document === "string" && Array.isArray(parsed.turns)) {
        records.push(parsed);
      }
    } catch {
      // Skip partial trailing line if a prior run crashed mid-write.
    }
  }
  return records;
}

function promptDedupeKey(category: DistillCategory, turns: DistillTurn[]): string {
  const firstPrompt = turns[0]?.user ?? "";
  return `${category}:${firstPrompt.toLowerCase().replace(/\s+/g, " ").trim()}`;
}

/**
 * Uses the user's Gemini API key via OshpytAIBridge as a Teacher Data Factory
 * to generate, verify, and persist SFT training records in `.jsonl` and `===` `.txt` format.
 */
export async function distillDataset(
  options: DistillDatasetOptions = {}
): Promise<DistillManifest> {
  const rootDir = options.rootDir ?? process.cwd();
  const outJsonlPath = path.resolve(
    rootDir,
    options.outJsonlPath ?? path.join("data", "distilled_sft.jsonl")
  );
  const outCorpusPath = path.resolve(
    rootDir,
    options.outCorpusPath ?? path.join("data", "distilled_sft.txt")
  );
  const manifestPath = path.resolve(
    rootDir,
    options.manifestPath ?? path.join("data", "distilled_manifest.json")
  );

  const targetsByCategory: Record<DistillCategory, number> = {
    oshpyt: Math.max(0, Math.floor(options.oshpytCount ?? 600)),
    qa: Math.max(0, Math.floor(options.qaCount ?? 600)),
    app: Math.max(0, Math.floor(options.appCount ?? 300)),
  };

  const batchSize = Math.max(1, Math.min(20, Math.floor(options.batchSize ?? 10)));
  const concurrency = Math.max(1, Math.min(8, Math.floor(options.concurrency ?? 3)));
  const repairOshpyt = options.repairOshpyt ?? true;
  const maxRetries = Math.max(1, Math.min(6, Math.floor(options.maxRetriesPerBatch ?? 3)));
  const resume = options.resume ?? true;

  const timeoutFetch: typeof fetch =
    options.fetchImpl ??
    ((input, init) =>
      globalThis.fetch(input, {
        ...init,
        signal: init?.signal ?? AbortSignal.timeout(75_000),
      }));

  const bridge = new OshpytAIBridge({
    rootDir,
    provider: "gemini",
    textModel: options.textModel,
    codeModel: options.codeModel,
    fetchImpl: timeoutFetch,
  });

  const status = bridge.getStatus();
  if (!status.geminiConfigured) {
    throw new Error(
      "GEMINI_API_KEY (or GOOGLE_API_KEY) must be configured in environment or .env to run Teacher Distillation."
    );
  }

  mkdirSync(path.dirname(outJsonlPath), { recursive: true });
  mkdirSync(path.dirname(outCorpusPath), { recursive: true });
  mkdirSync(path.dirname(manifestPath), { recursive: true });

  const records: DistilledRecord[] = resume ? loadExistingRecords(outJsonlPath) : [];
  const seenPrompts = new Set<string>();
  const acceptedByCategory: Record<DistillCategory, number> = {
    oshpyt: 0,
    qa: 0,
    app: 0,
  };

  for (const rec of records) {
    acceptedByCategory[rec.category] = (acceptedByCategory[rec.category] ?? 0) + 1;
    seenPrompts.add(promptDedupeKey(rec.category, rec.turns));
  }

  let rejected = 0;
  let repairedOshpyt = 0;
  let duplicatesSkipped = 0;
  let apiCalls = 0;
  let fatalError: Error | null = null;

  const flushOutputs = () => {
    const jsonlContent =
      records.map((r) => JSON.stringify(r)).join("\n") + (records.length > 0 ? "\n" : "");
    writeFileSync(outJsonlPath, jsonlContent, "utf8");

    const corpusText =
      records.map((r) => r.document).join("\n===\n") + (records.length > 0 ? "\n" : "");
    writeFileSync(outCorpusPath, corpusText, "utf8");

    const manifest: DistillManifest = {
      updatedAt: new Date().toISOString(),
      outJsonlPath: path.relative(rootDir, outJsonlPath).split(path.sep).join("/"),
      outCorpusPath: path.relative(rootDir, outCorpusPath).split(path.sep).join("/"),
      totals: {
        oshpyt: acceptedByCategory.oshpyt,
        qa: acceptedByCategory.qa,
        app: acceptedByCategory.app,
        all: records.length,
      },
      stats: {
        apiCalls,
        repairedOshpyt,
        rejected,
        duplicatesSkipped,
      },
    };
    writeFileSync(manifestPath, JSON.stringify(manifest, null, 2), "utf8");
    return manifest;
  };

  const getTopicsForCategory = (cat: DistillCategory) =>
    cat === "oshpyt" ? OSHPYT_TOPICS : cat === "qa" ? QA_TOPICS : APP_TOPICS;

  const callGeminiWithBackoff = async (
    prompt: string,
    system: string,
    model: string
  ): Promise<string> => {
    let lastErr: unknown;
    for (let attempt = 1; attempt <= maxRetries; attempt++) {
      if (fatalError) throw fatalError;
      try {
        apiCalls += 1;
        const res = await bridge.ask(prompt, system, model, "gemini");
        return res.text;
      } catch (err) {
        lastErr = err;
        const msg = err instanceof Error ? err.message : String(err);
        if (/AI request failed \((401|402|403)\)/.test(msg)) {
          fatalError = new Error(msg);
          throw fatalError;
        }
        if (attempt < maxRetries) {
          const delayMs = 400 * Math.pow(2, attempt - 1);
          await new Promise((r) => setTimeout(r, delayMs));
        }
      }
    }
    throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
  };

  const categories: DistillCategory[] = ["oshpyt", "qa", "app"];
  let serialCounter = records.length;

  for (const category of categories) {
    const target = targetsByCategory[category];
    if (acceptedByCategory[category] >= target) {
      continue;
    }

    const topics = getTopicsForCategory(category);
    const modelName = category === "oshpyt" ? status.models.code : status.models.text;
    const categoryBatchCap = category === "app" ? Math.min(batchSize, 3) : batchSize;
    let batchCursor = 0;
    let stagnantBatches = 0;
    const maxStagnantBatches = 16;

    while (acceptedByCategory[category] < target && stagnantBatches < maxStagnantBatches && !fatalError) {
      const remaining = target - acceptedByCategory[category];
      const neededWaves = Math.ceil(remaining / categoryBatchCap);
      const workerCount = Math.min(concurrency, Math.max(1, neededWaves));

      const waveJobs: Promise<{ topic: string; added: number }>[] = [];

      for (let w = 0; w < workerCount; w++) {
        const myBatchIdx = batchCursor++;
        const topic = topics[myBatchIdx % topics.length];
        const angle = DIFFICULTY_ANGLES[Math.floor(myBatchIdx / topics.length) % DIFFICULTY_ANGLES.length];
        const askCount = Math.min(categoryBatchCap, Math.max(2, remaining));
        const { system, prompt } = buildBatchPrompt(category, topic, angle, askCount, myBatchIdx);

        waveJobs.push(
          (async () => {
            let items: any[] = [];
            try {
              const rawText = await callGeminiWithBackoff(prompt, system, modelName);
              items = extractJsonArray(rawText);
            } catch {
              rejected += 1;
              return { topic, added: 0 };
            }

            let addedHere = 0;
            const pendingRepairs: Array<{ rawPrompt: string; code: string; reason: string }> = [];
            const acceptTurns = (turns: DistillTurn[]) => {
              if (acceptedByCategory[category] >= target) return;
              const dedupe = promptDedupeKey(category, turns);
              if (seenPrompts.has(dedupe)) {
                duplicatesSkipped += 1;
                return;
              }
              seenPrompts.add(dedupe);

              const document = formatRecordDocument(category, turns);
              serialCounter += 1;
              records.push({
                id: `${category}_${serialCounter}`,
                category,
                topic,
                turns,
                document,
                verified: true,
                createdAt: new Date().toISOString(),
              });
              acceptedByCategory[category] += 1;
              addedHere += 1;
            };

            for (const item of items) {
              if (acceptedByCategory[category] >= target) {
                break;
              }
              if (!item || typeof item !== "object") {
                rejected += 1;
                continue;
              }

              if (category === "oshpyt") {
                const rawPrompt = String((item as any).prompt ?? "");
                const rawCode = String((item as any).code ?? "");
                const check = validateOshpytCandidate(rawPrompt, rawCode);

                if (check.ok) {
                  acceptTurns([check.turn]);
                } else if (repairOshpyt && check.code.length >= 10) {
                  pendingRepairs.push({ rawPrompt, code: check.code, reason: check.reason });
                } else {
                  rejected += 1;
                }
              } else if (category === "qa") {
                const qaCheck = validateQaCandidate((item as any).turns);
                if (qaCheck.ok) {
                  acceptTurns(qaCheck.turns);
                } else {
                  rejected += 1;
                }
              } else {
                const rawPrompt = String((item as any).prompt ?? "");
                const rawMarkup = String((item as any).markup ?? (item as any).html ?? (item as any).code ?? "");
                const appCheck = validateAppCandidate(rawPrompt, rawMarkup);
                if (appCheck.ok) {
                  acceptTurns([appCheck.turn]);
                } else {
                  rejected += 1;
                }
              }
            }

            if (pendingRepairs.length > 0 && acceptedByCategory[category] < target) {
              await Promise.all(
                pendingRepairs.map(async (req) => {
                  if (acceptedByCategory[category] >= target) return;
                  try {
                    const repairPrompt =
                      `Fix this OSHPYT v3.1 syntax error and return ONLY valid OSHPYT v3.1 code.\n` +
                      `Task: ${req.rawPrompt}\nError: ${req.reason}\nCode:\n\`\`\`oshpyt\n${req.code}\n\`\`\``;
                    const repairedText = await callGeminiWithBackoff(
                      repairPrompt,
                      OSHPYT_V31_LANGUAGE_SPEC,
                      modelName
                    );
                    const recheck = validateOshpytCandidate(req.rawPrompt, repairedText);
                    if (recheck.ok) {
                      repairedOshpyt += 1;
                      acceptTurns([recheck.turn]);
                    } else {
                      rejected += 1;
                    }
                  } catch {
                    rejected += 1;
                  }
                })
              );
            }

            return { topic, added: addedHere };
          })()
        );
      }

      const waveResults = await Promise.all(waveJobs);
      const waveAdded = waveResults.reduce((sum, r) => sum + r.added, 0);
      if (waveAdded === 0) {
        stagnantBatches += 1;
      } else {
        stagnantBatches = 0;
      }

      flushOutputs();
      if (fatalError) {
        throw fatalError;
      }
      options.onProgress?.({
        category,
        topic: waveResults[waveResults.length - 1]?.topic ?? "",
        acceptedTotal: records.length,
        acceptedByCategory: { ...acceptedByCategory },
        targetsByCategory: { ...targetsByCategory },
        rejected,
        repaired: repairedOshpyt,
        apiCalls,
      });
    }
  }

  if (fatalError) {
    flushOutputs();
    throw fatalError;
  }

  return flushOutputs();
}

function parseDistillCli(argv: string[]): DistillDatasetOptions {
  const args = argv.slice(2);
  const opts: DistillDatasetOptions = {
    oshpytCount: 400,
    qaCount: 400,
    appCount: 200,
    batchSize: 10,
    concurrency: 3,
    resume: true,
    repairOshpyt: true,
  };

  for (let i = 0; i < args.length; i++) {
    const tok = args[i];
    if (tok === "--oshpyt" && args[i + 1]) {
      opts.oshpytCount = Number(args[++i]);
    } else if (tok === "--qa" && args[i + 1]) {
      opts.qaCount = Number(args[++i]);
    } else if (tok === "--app" && args[i + 1]) {
      opts.appCount = Number(args[++i]);
    } else if (tok === "--batch-size" && args[i + 1]) {
      opts.batchSize = Number(args[++i]);
    } else if (tok === "--concurrency" && args[i + 1]) {
      opts.concurrency = Number(args[++i]);
    } else if (tok === "--out-corpus" && args[i + 1]) {
      opts.outCorpusPath = args[++i];
    } else if (tok === "--out-jsonl" && args[i + 1]) {
      opts.outJsonlPath = args[++i];
    } else if (tok === "--no-resume") {
      opts.resume = false;
    } else if (tok === "--no-repair") {
      opts.repairOshpyt = false;
    } else if (tok === "--text-model" && args[i + 1]) {
      opts.textModel = args[++i];
    } else if (tok === "--code-model" && args[i + 1]) {
      opts.codeModel = args[++i];
    } else if (tok === "--preset" && args[i + 1]) {
      const preset = args[++i].toLowerCase();
      if (preset === "small") {
        opts.oshpytCount = 40;
        opts.qaCount = 40;
        opts.appCount = 20;
      } else if (preset === "medium") {
        opts.oshpytCount = 400;
        opts.qaCount = 400;
        opts.appCount = 200;
      } else if (preset === "full") {
        opts.oshpytCount = 1200;
        opts.qaCount = 1200;
        opts.appCount = 600;
      } else {
        throw new Error(`Unknown preset "${preset}". Expected small, medium, or full.`);
      }
    }
  }

  return opts;
}

const isEntrypoint =
  process.argv[1] &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isEntrypoint) {
  const opts = parseDistillCli(process.argv);
  console.log(
    `Starting Gemini Teacher Distillation: oshpyt=${opts.oshpytCount}, qa=${opts.qaCount}, app=${opts.appCount} ` +
      `(batch=${opts.batchSize}, concurrency=${opts.concurrency}, resume=${opts.resume})`
  );

  distillDataset({
    ...opts,
    onProgress: (p) => {
      console.log(
        `[${p.category}] accepted: oshpyt=${p.acceptedByCategory.oshpyt}/${p.targetsByCategory.oshpyt}, ` +
          `qa=${p.acceptedByCategory.qa}/${p.targetsByCategory.qa}, ` +
          `app=${p.acceptedByCategory.app}/${p.targetsByCategory.app} ` +
          `(repaired=${p.repaired}, rejected=${p.rejected}, calls=${p.apiCalls})`
      );
    },
  })
    .then((manifest) => {
      console.log("Teacher distillation finished:");
      console.log(JSON.stringify(manifest, null, 2));
    })
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}
