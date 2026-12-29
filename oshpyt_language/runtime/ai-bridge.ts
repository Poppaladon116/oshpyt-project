import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import * as path from "node:path";
import { lex, LexerError } from "./lexer";
import { ParserError, Parser } from "./parser";
import { encodeText, loadTokenizer, type Tokenizer } from "../../rnn_dev/New_tokenizer";
import {
  TransformerLM,
  generateTextWithModel,
} from "../../rnn_dev/transformer_lm";

export type AIProvider = "auto" | "gemini" | "openai" | "ollama" | "local";

export interface AIBridgeConfig {
  provider: AIProvider;
  textModel?: string;
  codeModel?: string;
  imageModel?: string;
  videoModel?: string;
  baseUrl?: string;
  rootDir?: string;
  fetchImpl?: typeof fetch;
}

export interface AIStatus {
  activeProvider: Exclude<AIProvider, "auto">;
  requestedProvider: AIProvider;
  geminiConfigured: boolean;
  openaiConfigured: boolean;
  ollamaUrl: string;
  localModelReady: boolean;
  models: {
    text: string;
    code: string;
    image: string;
    video: string;
  };
}

export interface AIAskResult {
  text: string;
  provider: string;
  model: string;
  interactionId?: string;
}

export interface InteractionGenerationConfig {
  temperature?: number;
  top_k?: number;
  top_p?: number;
  repetition_penalty?: number;
  max_output_tokens?: number;
}

export interface LocalInteractionRequest {
  model?: string;
  input: string | Array<{ type?: string; text?: string }>;
  system_instruction?: string;
  previous_interaction_id?: string;
  generation_config?: InteractionGenerationConfig;
  store?: boolean;
  stream?: boolean;
}

export interface LocalInteractionResponse {
  id: string;
  status: "completed";
  model: string;
  created: string;
  previous_interaction_id?: string;
  input: string;
  system_instruction?: string;
  steps: Array<{
    type: "model_output";
    content: Array<{ type: "text"; text: string }>;
  }>;
  output_text: string;
  usage: {
    input_tokens: number;
    output_tokens: number;
    total_tokens: number;
  };
}

export interface AIOshpytResult {
  code: string;
  verified: boolean;
  attempts: number;
  savedPath?: string;
  provider: string;
  model: string;
  statements: number;
}

export interface AIMediaResult {
  path: string;
  mimeType: string;
  bytes: number;
  provider: string;
  model: string;
}

export interface AIAppResult {
  outDir: string;
  files: string[];
  provider: string;
  model: string;
  summary: string;
}

export const OSHPYT_V31_LANGUAGE_SPEC = `You are writing valid OSHPYT v3.1 source code. Follow ONLY this exact grammar:
- Line comments start with: -- comment
- Constants & variables (semicolon ; ends statements):
  Constant NAME is 42;
  Global total as Number;
  Create items as List;
  Set items to [1, 2, 3];
- Allowed types: Number, String, Boolean, List, Tensor, Model, Tokenizer, DataLoader, Optimizer
- Functions (note "} Returns Type;" at the end):
  Define Add(a, b) {
    Return a + b;
  } Returns Number;
  Create s as Number;
  Set s to Call Add(3, 4);
- Conditionals:
  When s >= 5 then {
    Log s;
  } Otherwise {
    Log "small";
  };
- Loops:
  While i < 5 {
    Set i to i + 1;
  };
  Repeat 3 times {
    Log "tick";
  };
  Use Break; or Continue; inside loops.
- Built-ins: Log expr;, Print(expr), Fail "msg";, Push(list, val), Pop(list), Length(x), Get(list, idx), ToString(x), ToNumber(s), TypeOf(x), Input("prompt").
- Slicing: list[1:4], text[:3], tensor[0, :]
- Standard library modules (use Import ml.<name> as Alias;):
  Import ml.tensor as Tensor;        -- Zeros, Ones, RandomNormal, FromList, Shape, Transpose, MatMul, Add, Sub, Mul, GELU, RowSoftmax, TopKSample, LastRow, Append, TakeLast, ToList, Destroy
  Import ml.tokenizer as Tokenizer;  -- BPETrain, Load, Save, Encode, Decode, EOSId, VocabSize
  Import ml.transformer as Transformer; -- CausalLM, Forward, ContextLength, Load, Save, Destroy
  Import ml.io as IO;                -- ReadText, WriteText, Exists, MakeDir, Remove
  Import ml.ai as AI;                -- Ask, WriteOshpyt, CheckOshpyt, GenerateImage, GenerateVideo, BuildApp, Status, Configure
- Tensor literal:
  Create m as Tensor;
  Set m to Tensor [[1, 2], [3, 4]];
- Return ONLY clean runnable OSHPYT code inside one \`\`\`oshpyt fenced block or raw OSHPYT statements.`;

interface ParsedEnv {
  geminiKey?: string;
  openaiKey?: string;
  openaiBaseUrl?: string;
  ollamaUrl?: string;
  provider?: string;
  textModel?: string;
  codeModel?: string;
  imageModel?: string;
  videoModel?: string;
}

/**
 * Parses a workspace .env file without mutating process.env or exposing secrets.
 */
function readDotEnv(rootDir: string): Record<string, string> {
  const envPath = path.join(rootDir, ".env");
  if (!existsSync(envPath)) return {};

  const parsed: Record<string, string> = {};
  const lines = readFileSync(envPath, "utf8").split(/\r?\n/);
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    const eqIdx = line.indexOf("=");
    if (eqIdx <= 0) continue;
    const key = line.slice(0, eqIdx).trim();
    let val = line.slice(eqIdx + 1).trim();
    if (
      (val.startsWith('"') && val.endsWith('"')) ||
      (val.startsWith("'") && val.endsWith("'"))
    ) {
      val = val.slice(1, -1);
    }
    parsed[key] = val;
  }
  return parsed;
}

/**
 * Strips optional markdown code fences from generated source or JSON responses.
 */
export function stripCodeFences(raw: string): string {
  const trimmed = raw.trim();
  const fenced = trimmed.match(/```(?:oshpyt|json|txt)?\s*\r?\n([\s\S]*?)```/i);
  if (fenced) {
    return fenced[1].trim();
  }
  return trimmed.replace(/^```[\w-]*\s*/, "").replace(/```\s*$/, "").trim();
}

/**
 * Syntax-checks OSHPYT source code using the real lexer and parser.
 */
export function verifyOshpytSyntax(
  source: string
):
  | { ok: true; statements: number }
  | { ok: false; message: string; line: number; col: number; phase: "lexer" | "parser" } {
  try {
    const tokens = lex(source);
    const ast = new Parser(tokens).parse();
    return { ok: true, statements: ast.length };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    const locObj = (err as { location?: { line?: number; col?: number } })?.location;
    const match = message.match(/(\d+):(\d+)/);
    const line = locObj?.line ?? (match ? Number(match[1]) : 1);
    const col = locObj?.col ?? (match ? Number(match[2]) : 1);
    const phase =
      err instanceof LexerError
        ? "lexer"
        : err instanceof ParserError || err instanceof Error
          ? "parser"
          : "parser";
    return { ok: false, message, line, col, phase };
  }
}

/**
 * Resolves a safe child path inside targetDir, rejecting directory escapes.
 */
function resolveSafeChild(targetDir: string, relPath: string): string {
  const cleaned = relPath.replace(/^[/\\]+/, "");
  const absBase = path.resolve(targetDir);
  const absChild = path.resolve(absBase, cleaned);
  const rel = path.relative(absBase, absChild);
  if (!rel || rel.startsWith("..") || path.isAbsolute(rel)) {
    throw new Error(`Unsafe generated file path outside target directory: ${relPath}`);
  }
  return absChild;
}

/**
 * Multi-provider AI bridge enabling OSHPYT programs and the IDE to call
 * Gemini, OpenAI-compatible APIs, local Ollama, or the local OSHPYT Transformer.
 */
export class OshpytAIBridge {
  private config: AIBridgeConfig;
  private localCache?: { dir: string; model: TransformerLM; tokenizer: Tokenizer };
  private localInteractions = new Map<string, LocalInteractionResponse>();
  private externalTurns = new Map<string, { system?: string; messages: Array<{ role: "user" | "assistant"; content: string }> }>();
  private interactionCounter = 0;
  private lastInteractionId?: string;

  constructor(initialConfig: Partial<AIBridgeConfig> = {}) {
    this.config = {
      provider: initialConfig.provider ?? "auto",
      textModel: initialConfig.textModel,
      codeModel: initialConfig.codeModel,
      imageModel: initialConfig.imageModel,
      videoModel: initialConfig.videoModel,
      baseUrl: initialConfig.baseUrl,
      rootDir: initialConfig.rootDir ?? process.cwd(),
      fetchImpl: initialConfig.fetchImpl,
    };
  }

  configure(provider: string, model?: string, baseUrl?: string): AIStatus {
    const normalized = provider.trim().toLowerCase() as AIProvider;
    const valid: AIProvider[] = ["auto", "gemini", "openai", "ollama", "local"];
    if (!valid.includes(normalized)) {
      throw new Error(
        `Unknown AI provider "${provider}". Expected one of: ${valid.join(", ")}.`
      );
    }

    this.config.provider = normalized;
    if (model && model.trim() !== "") {
      this.config.textModel = model.trim();
      this.config.codeModel = model.trim();
    } else if (model === "") {
      this.config.textModel = undefined;
      this.config.codeModel = undefined;
    }

    if (baseUrl !== undefined) {
      this.config.baseUrl = baseUrl.trim() || undefined;
    }

    return this.getStatus();
  }

  getLastInteractionId(): string | undefined {
    return this.lastInteractionId;
  }

  resetConversation(): void {
    this.lastInteractionId = undefined;
  }

  getLocalInteraction(id: string): LocalInteractionResponse | undefined {
    return this.localInteractions.get(id);
  }

  setFetchImpl(fetchImpl?: typeof fetch): void {
    this.config.fetchImpl = fetchImpl;
  }

  private getFetch(): typeof fetch {
    return this.config.fetchImpl ?? globalThis.fetch;
  }

  private readEnv(): ParsedEnv {
    const rootDir = this.config.rootDir ?? process.cwd();
    const dot = readDotEnv(rootDir);
    const get = (k: string): string | undefined => {
      const val = process.env[k] ?? dot[k];
      return val && val.trim() !== "" ? val.trim() : undefined;
    };

    return {
      geminiKey: get("GEMINI_API_KEY") ?? get("GOOGLE_API_KEY"),
      openaiKey: get("OPENAI_API_KEY") ?? get("OSHPYT_AI_API_KEY"),
      openaiBaseUrl: get("OSHPYT_AI_BASE_URL") ?? get("OPENAI_BASE_URL"),
      ollamaUrl: get("OSHPYT_LOCAL_AI_URL") ?? get("OLLAMA_HOST"),
      provider: get("OSHPYT_AI_PROVIDER"),
      textModel: get("OSHPYT_AI_MODEL"),
      codeModel: get("OSHPYT_AI_CODE_MODEL"),
      imageModel: get("OSHPYT_AI_IMAGE_MODEL"),
      videoModel: get("OSHPYT_AI_VIDEO_MODEL"),
    };
  }

  private getLocalModelDir(): string {
    return path.join(this.config.rootDir ?? process.cwd(), "models", "oshpyt_transformer_v1");
  }

  private isLocalModelReady(): boolean {
    const dir = this.getLocalModelDir();
    return (
      existsSync(path.join(dir, "config.json")) &&
      existsSync(path.join(dir, "tokenizer", "vocab.json"))
    );
  }

  private resolveActiveProvider(env: ParsedEnv): Exclude<AIProvider, "auto"> {
    const requested =
      this.config.provider !== "auto"
        ? this.config.provider
        : ((env.provider as AIProvider | undefined) ?? "auto");

    if (requested !== "auto") {
      return requested;
    }

    if (env.geminiKey) return "gemini";
    if (env.openaiKey) return "openai";
    if (env.ollamaUrl) return "ollama";
    return "local";
  }

  private resolveModels(
    provider: Exclude<AIProvider, "auto">,
    env: ParsedEnv
  ): AIStatus["models"] {
    switch (provider) {
      case "gemini":
        return {
          text: this.config.textModel ?? env.textModel ?? "gemini-helium",
          code: this.config.codeModel ?? env.codeModel ?? "gemini-4-neon",
          image: this.config.imageModel ?? env.imageModel ?? "gemini-nano-banana-3",
          video: this.config.videoModel ?? env.videoModel ?? "gemini-omni-1.2-flash",
        };
      case "openai":
        return {
          text: this.config.textModel ?? env.textModel ?? "gpt-4o-mini",
          code: this.config.codeModel ?? env.codeModel ?? "gpt-4o-mini",
          image: this.config.imageModel ?? env.imageModel ?? "gpt-image-1",
          video: this.config.videoModel ?? env.videoModel ?? "unsupported",
        };
      case "ollama":
        return {
          text: this.config.textModel ?? env.textModel ?? "llama3.2",
          code: this.config.codeModel ?? env.codeModel ?? "qwen2.5-coder",
          image: "unsupported",
          video: "unsupported",
        };
      case "local":
        return {
          text: "oshpyt_transformer_v1",
          code: "oshpyt_transformer_v1",
          image: "oshpyt_transformer_v1 (svg)",
          video: "unsupported",
        };
    }
  }

  getStatus(): AIStatus {
    const env = this.readEnv();
    const activeProvider = this.resolveActiveProvider(env);
    return {
      activeProvider,
      requestedProvider: this.config.provider,
      geminiConfigured: Boolean(env.geminiKey),
      openaiConfigured: Boolean(env.openaiKey),
      ollamaUrl: this.config.baseUrl ?? env.ollamaUrl ?? "http://127.0.0.1:11434",
      localModelReady: this.isLocalModelReady(),
      models: this.resolveModels(activeProvider, env),
    };
  }

  private ensureExternalConfigured(
    provider: Exclude<AIProvider, "auto">,
    capability: string
  ): void {
    if (provider === "local") {
      throw new Error(
        `No external AI backend configured for ${capability}. Set GEMINI_API_KEY (recommended for text, code, images, and video), OPENAI_API_KEY, or OLLAMA_HOST, or call AI.Configure("ollama", "llama3.2").`
      );
    }
  }

  private async postJson(
    url: string,
    body: unknown,
    headers: Record<string, string>
  ): Promise<any> {
    const fn = this.getFetch();
    const res = await fn(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...headers,
      },
      body: JSON.stringify(body),
    });

    const rawText = await res.text();
    let json: any;
    try {
      json = rawText ? JSON.parse(rawText) : {};
    } catch {
      json = { raw: rawText };
    }

    if (!res.ok) {
      const detail = json?.error?.message ?? json?.error ?? rawText.slice(0, 300);
      throw new Error(`AI request failed (${res.status}): ${detail}`);
    }
    return json;
  }

  private extractGeminiText(data: any): string {
    if (typeof data?.output_text === "string" && data.output_text.trim() !== "") {
      return data.output_text;
    }
    const chunks: string[] = [];
    for (const step of data?.steps ?? []) {
      if (step?.type !== "model_output" && step?.type !== "model_turn") continue;
      for (const item of step?.content ?? []) {
        if (item?.type === "text" && typeof item.text === "string") {
          chunks.push(item.text);
        }
      }
    }
    if (chunks.length > 0) {
      return chunks.join("\n").trim();
    }
    throw new Error("Gemini Interactions response contained no text output.");
  }

  private async callGeminiInteraction(
    apiKey: string,
    payload: Record<string, unknown>
  ): Promise<any> {
    const base = (this.config.baseUrl ?? "https://generativelanguage.googleapis.com").replace(
      /\/+$/,
      ""
    );
    return this.postJson(`${base}/v1beta/interactions`, payload, {
      "x-goog-api-key": apiKey,
    });
  }

  private loadLocalRuntime(): { model: TransformerLM; tokenizer: Tokenizer } {
    const dir = this.getLocalModelDir();
    if (!this.isLocalModelReady()) {
      throw new Error(
        `Local checkpoint missing at ${dir}, and no external AI API key (GEMINI_API_KEY / OPENAI_API_KEY / OLLAMA_HOST) is configured.`
      );
    }

    if (!this.localCache || this.localCache.dir !== dir) {
      const tokenizer = loadTokenizer(path.join(dir, "tokenizer"));
      const model = TransformerLM.loadCheckpoint(dir);
      this.localCache = { dir, model, tokenizer };
    }

    return { model: this.localCache.model, tokenizer: this.localCache.tokenizer };
  }

  private normalizeInteractionInput(
    input: LocalInteractionRequest["input"]
  ): string {
    if (typeof input === "string") {
      return input;
    }
    if (Array.isArray(input)) {
      const parts: string[] = [];
      for (const item of input) {
        if (item && typeof item.text === "string") {
          parts.push(item.text);
        }
      }
      return parts.join("\n").trim();
    }
    throw new Error("Interaction input must be a string or an array of text content parts.");
  }

  private collectLocalHistory(previousId?: string): LocalInteractionResponse[] {
    if (!previousId) return [];
    const chain: LocalInteractionResponse[] = [];
    const visited = new Set<string>();
    let cursor: string | undefined = previousId;

    while (cursor) {
      if (visited.has(cursor)) {
        throw new Error(`Circular previous_interaction_id chain at "${cursor}".`);
      }
      visited.add(cursor);
      const found = this.localInteractions.get(cursor);
      if (!found) {
        throw new Error(`Unknown previous_interaction_id "${cursor}".`);
      }
      chain.push(found);
      cursor = found.previous_interaction_id;
    }

    chain.reverse();
    return chain;
  }

  private buildLocalInteractionPrompt(
    inputText: string,
    history: LocalInteractionResponse[],
    systemInstruction?: string
  ): string {
    const cleanSys = systemInstruction?.trim() || history.find((h) => h.system_instruction)?.system_instruction;
    if (history.length === 0 && !cleanSys) {
      return inputText;
    }

    const lines: string[] = [];
    if (cleanSys) {
      lines.push(`System: ${cleanSys}`);
    }
    for (const turn of history) {
      lines.push(`User: ${turn.input}`);
      lines.push(`Assistant: ${turn.output_text}`);
    }
    lines.push(`User: ${inputText}`);
    lines.push(`Assistant:`);
    return lines.join("\n");
  }

  private cleanLocalTurnText(raw: string, isConversational: boolean): string {
    let text = raw;
    const sepIdx = text.indexOf("===");
    if (sepIdx !== -1) {
      text = text.slice(0, sepIdx);
    }
    if (isConversational) {
      const nextTurn = text.search(/\r?\nUser:/);
      if (nextTurn !== -1) {
        text = text.slice(0, nextTurn);
      }
    }
    return text.trim();
  }

  /**
   * Executes a stateful or stateless interaction against the local OSHPYT Transformer
   * using the Gemini Interactions API request/response schema.
   */
  createLocalInteraction(request: LocalInteractionRequest): LocalInteractionResponse {
    const inputText = this.normalizeInteractionInput(request.input);
    const history = this.collectLocalHistory(request.previous_interaction_id);
    const fullPrompt = this.buildLocalInteractionPrompt(
      inputText,
      history,
      request.system_instruction
    );

    const { model, tokenizer } = this.loadLocalRuntime();
    const cfg = request.generation_config ?? {};
    const maxTokens = Math.max(1, Math.min(512, Math.floor(cfg.max_output_tokens ?? 64)));
    const temperature = Math.max(0.05, Math.min(2.0, cfg.temperature ?? 0.5));
    const topK = Math.max(1, Math.min(200, Math.floor(cfg.top_k ?? 10)));
    const topP = Math.max(0.05, Math.min(1.0, cfg.top_p ?? 0.9));
    const repPen = Math.max(1.0, Math.min(2.5, cfg.repetition_penalty ?? 1.15));

    const isConversational =
      history.length > 0 ||
      Boolean(request.system_instruction?.trim()) ||
      inputText.includes("User:");

    const rawOutput = generateTextWithModel(
      model,
      tokenizer,
      fullPrompt,
      maxTokens,
      temperature,
      topK,
      topP,
      repPen
    );
    const outputText = this.cleanLocalTurnText(rawOutput, isConversational) || rawOutput.trim();

    const inputTokens = Math.min(
      model.config.contextLength,
      encodeText(tokenizer, fullPrompt, true).length
    );
    const outputTokens = encodeText(tokenizer, outputText, false).length;

    this.interactionCounter += 1;
    const id = `local_int_${Date.now()}_${this.interactionCounter}`;
    const response: LocalInteractionResponse = {
      id,
      status: "completed",
      model: request.model?.trim() || "oshpyt_transformer_v1",
      created: new Date().toISOString(),
      ...(request.previous_interaction_id
        ? { previous_interaction_id: request.previous_interaction_id }
        : {}),
      input: inputText,
      ...(request.system_instruction?.trim()
        ? { system_instruction: request.system_instruction.trim() }
        : {}),
      steps: [
        {
          type: "model_output",
          content: [{ type: "text", text: outputText }],
        },
      ],
      output_text: outputText,
      usage: {
        input_tokens: inputTokens,
        output_tokens: outputTokens,
        total_tokens: inputTokens + outputTokens,
      },
    };

    if (request.store !== false) {
      this.localInteractions.set(id, response);
      this.lastInteractionId = id;
    }

    return response;
  }

  /**
   * Formats a LocalInteractionResponse as Gemini Interactions SSE event objects.
   */
  buildLocalInteractionStreamEvents(response: LocalInteractionResponse): Array<Record<string, unknown>> {
    const events: Array<Record<string, unknown>> = [
      {
        event_type: "interaction.created",
        interaction: {
          id: response.id,
          status: "in_progress",
          model: response.model,
        },
      },
      {
        event_type: "step.start",
        step_index: 0,
        step: { type: "model_output" },
      },
    ];

    const tokens = response.output_text.match(/\S+\s*/g) ?? [response.output_text];
    for (const chunk of tokens) {
      if (!chunk) continue;
      events.push({
        event_type: "step.delta",
        step_index: 0,
        delta: { type: "text", text: chunk },
      });
    }

    events.push(
      { event_type: "step.stop", step_index: 0 },
      { event_type: "interaction.completed", interaction: response }
    );
    return events;
  }

  async ask(
    prompt: string,
    systemInstruction?: string,
    modelOverride?: string,
    providerOverride?: AIProvider,
    previousInteractionId?: string
  ): Promise<AIAskResult> {
    const env = this.readEnv();
    const provider =
      providerOverride && providerOverride !== "auto"
        ? providerOverride
        : this.resolveActiveProvider(env);
    const models = this.resolveModels(provider, env);
    const model = modelOverride?.trim() || models.text;

    if (provider === "local") {
      const interaction = this.createLocalInteraction({
        model,
        input: prompt,
        system_instruction: systemInstruction,
        previous_interaction_id: previousInteractionId,
        store: true,
      });
      return {
        text: interaction.output_text,
        provider: "local",
        model: interaction.model,
        interactionId: interaction.id,
      };
    }

    if (provider === "gemini") {
      if (!env.geminiKey) {
        throw new Error("Gemini provider selected, but GEMINI_API_KEY / GOOGLE_API_KEY is not set.");
      }
      const payload: Record<string, unknown> = {
        model,
        input: prompt,
      };
      if (systemInstruction) {
        payload.system_instruction = systemInstruction;
      }
      if (previousInteractionId) {
        payload.previous_interaction_id = previousInteractionId;
      }
      const data = await this.callGeminiInteraction(env.geminiKey, payload);
      if (typeof data?.id === "string") {
        this.lastInteractionId = data.id;
      }
      return {
        text: this.extractGeminiText(data),
        provider: "gemini",
        model,
        interactionId: typeof data?.id === "string" ? data.id : undefined,
      };
    }

    const priorSession = previousInteractionId
      ? this.externalTurns.get(previousInteractionId)
      : undefined;
    const effectiveSystem = systemInstruction ?? priorSession?.system;
    const priorMessages = priorSession?.messages ?? [];

    if (provider === "openai") {
      if (!env.openaiKey) {
        throw new Error("OpenAI-compatible provider selected, but OPENAI_API_KEY is not set.");
      }
      const base = (
        this.config.baseUrl ??
        env.openaiBaseUrl ??
        "https://api.openai.com/v1"
      ).replace(/\/+$/, "");
      const messages = [
        ...(effectiveSystem ? [{ role: "system", content: effectiveSystem }] : []),
        ...priorMessages,
        { role: "user" as const, content: prompt },
      ];
      const data = await this.postJson(
        `${base}/chat/completions`,
        { model, messages, temperature: 0.3 },
        { Authorization: `Bearer ${env.openaiKey}` }
      );
      const text = data?.choices?.[0]?.message?.content;
      if (typeof text !== "string") {
        throw new Error("OpenAI-compatible response contained no message content.");
      }
      const trimmed = text.trim();
      this.interactionCounter += 1;
      const interactionId = `ext_int_${Date.now()}_${this.interactionCounter}`;
      this.externalTurns.set(interactionId, {
        system: effectiveSystem,
        messages: [
          ...priorMessages,
          { role: "user", content: prompt },
          { role: "assistant", content: trimmed },
        ],
      });
      this.lastInteractionId = interactionId;
      return { text: trimmed, provider: "openai", model, interactionId };
    }

    // Ollama local HTTP endpoint
    const ollamaBase = (
      this.config.baseUrl ??
      env.ollamaUrl ??
      "http://127.0.0.1:11434"
    ).replace(/\/+$/, "");
    const messages = [
      ...(effectiveSystem ? [{ role: "system", content: effectiveSystem }] : []),
      ...priorMessages,
      { role: "user" as const, content: prompt },
    ];
    const data = await this.postJson(
      `${ollamaBase}/api/chat`,
      { model, messages, stream: false },
      {}
    );
    const text = data?.message?.content ?? data?.response;
    if (typeof text !== "string") {
      throw new Error("Ollama response contained no message content.");
    }
    const trimmed = text.trim();
    this.interactionCounter += 1;
    const interactionId = `ext_int_${Date.now()}_${this.interactionCounter}`;
    this.externalTurns.set(interactionId, {
      system: effectiveSystem,
      messages: [
        ...priorMessages,
        { role: "user", content: prompt },
        { role: "assistant", content: trimmed },
      ],
    });
    this.lastInteractionId = interactionId;
    return { text: trimmed, provider: "ollama", model, interactionId };
  }

  /**
   * Generates OSHPYT v3.1 source code and iteratively verifies/repairs it
   * against the real OSHPYT lexer and parser.
   */
  async writeOshpyt(
    task: string,
    savePath?: string,
    providerOverride?: AIProvider
  ): Promise<AIOshpytResult> {
    const env = this.readEnv();
    const provider =
      providerOverride && providerOverride !== "auto"
        ? providerOverride
        : this.resolveActiveProvider(env);
    const models = this.resolveModels(provider, env);

    const isLocal = provider === "local";
    let prompt = isLocal
      ? `User: ${task}\nAssistant:\n`
      : `Write a complete, clean OSHPYT v3.1 program for this task:\n${task}\n\n` +
        `Return ONLY valid OSHPYT v3.1 source code.`;

    let lastCode = "";
    let lastError = "Unknown syntax error";
    const maxAttempts = 3;

    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      let rawText: string;
      let resProvider: string = provider;
      let resModel: string = models.code;

      if (isLocal) {
        const localRes = this.createLocalInteraction({
          model: models.code,
          input: prompt,
          generation_config: {
            max_output_tokens: 96,
            temperature: attempt === 1 ? 0.35 : 0.55,
            top_k: 12,
          },
          store: false,
        });
        rawText = localRes.output_text;
        resModel = localRes.model;
      } else {
        const res = await this.ask(prompt, OSHPYT_V31_LANGUAGE_SPEC, models.code, provider);
        rawText = res.text;
        resProvider = res.provider;
        resModel = res.model;
      }

      lastCode = stripCodeFences(rawText);
      const check = verifyOshpytSyntax(lastCode);

      if (check.ok) {
        if (savePath && savePath.trim() !== "") {
          mkdirSync(dirnameSafe(savePath), { recursive: true });
          writeFileSync(savePath, lastCode + "\n", "utf8");
        }
        return {
          code: lastCode,
          verified: true,
          attempts: attempt,
          savedPath: savePath,
          provider: resProvider,
          model: resModel,
          statements: check.statements,
        };
      }

      lastError = `${check.phase} error at ${check.line}:${check.col}: ${check.message}`;
      prompt = isLocal
        ? `User: Write valid OSHPYT v3.1 code (${lastError}): ${task}\nAssistant:\n`
        : `Your previous OSHPYT v3.1 code failed syntax verification:\n${lastError}\n\n` +
          `Previous code:\n\`\`\`oshpyt\n${lastCode}\n\`\`\`\n\n` +
          `Fix the syntax error and return ONLY valid OSHPYT v3.1 source code for: ${task}`;
    }

    throw new Error(
      `Generated OSHPYT code did not pass parser verification after ${maxAttempts} attempts (${lastError}).`
    );
  }

  private async decodeMediaBytes(
    item: any,
    apiKey?: string
  ): Promise<{ buffer: Buffer; mimeType: string }> {
    const mimeType = String(item?.mime_type ?? "application/octet-stream");
    if (typeof item?.data === "string" && item.data.length > 0) {
      return { buffer: Buffer.from(item.data, "base64"), mimeType };
    }
    if (typeof item?.uri === "string" && item.uri.length > 0) {
      const fn = this.getFetch();
      const headers: Record<string, string> = apiKey ? { "x-goog-api-key": apiKey } : {};
      const res = await fn(item.uri, { headers });
      if (!res.ok) {
        throw new Error(`Failed to download generated media (${res.status}).`);
      }
      const arr = await res.arrayBuffer();
      return { buffer: Buffer.from(arr), mimeType };
    }
    throw new Error("Media output did not include inline data or a downloadable uri.");
  }

  private findMediaBlock(data: any, kind: "image" | "video"): any {
    const direct = kind === "image" ? data?.output_image : data?.output_video;
    if (direct && (direct.data || direct.uri)) {
      return direct;
    }
    for (const step of data?.steps ?? []) {
      if (step?.type !== "model_output" && step?.type !== "model_turn") continue;
      for (const item of step?.content ?? []) {
        if (item?.type === kind && (item.data || item.uri)) {
          return item;
        }
      }
    }
    return undefined;
  }

  async generateImage(
    prompt: string,
    outPath: string,
    aspectRatio = "1:1",
    imageSize = "1K",
    providerOverride?: AIProvider
  ): Promise<AIMediaResult> {
    const env = this.readEnv();
    const provider =
      providerOverride && providerOverride !== "auto"
        ? providerOverride
        : this.resolveActiveProvider(env);
    const models = this.resolveModels(provider, env);

    if (provider === "local") {
      const localRes = this.createLocalInteraction({
        model: models.image,
        input: `User: Create a standalone SVG graphic for: ${prompt}\nAssistant:\n`,
        generation_config: { max_output_tokens: 128, temperature: 0.4, top_k: 12 },
        store: false,
      });

      let svgMarkup = stripCodeFences(localRes.output_text);
      const svgMatch = svgMarkup.match(/<svg[\s\S]*?<\/svg>/i);
      if (svgMatch) {
        svgMarkup = svgMatch[0];
      } else if (/<svg\b/i.test(svgMarkup)) {
        svgMarkup = `${svgMarkup}</svg>`;
      } else {
        const safePrompt = prompt.replace(/[<>&"']/g, "").slice(0, 48);
        const safeNote = (svgMarkup || "Local OSHPYT SVG").replace(/[<>&"']/g, "").slice(0, 56);
        svgMarkup =
          `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360">\n` +
          `  <rect width="640" height="360" rx="18" fill="#111827"/>\n` +
          `  <circle cx="520" cy="110" r="64" fill="#4f8cff" opacity="0.28"/>\n` +
          `  <circle cx="140" cy="270" r="90" fill="#3ddc97" opacity="0.18"/>\n` +
          `  <text x="36" y="150" fill="#f3f4f6" font-family="sans-serif" font-size="24" font-weight="bold">${safePrompt}</text>\n` +
          `  <text x="36" y="196" fill="#9ca3af" font-family="monospace" font-size="14">${safeNote}</text>\n` +
          `</svg>\n`;
      }

      const svgPath = outPath.replace(/\.png$/i, ".svg");
      mkdirSync(dirnameSafe(svgPath), { recursive: true });
      const buffer = Buffer.from(svgMarkup, "utf8");
      writeFileSync(svgPath, buffer);
      return {
        path: svgPath,
        mimeType: "image/svg+xml",
        bytes: buffer.length,
        provider: "local",
        model: models.image,
      };
    }

    this.ensureExternalConfigured(provider, "image generation");

    if (provider === "gemini") {
      if (!env.geminiKey) {
        throw new Error("GEMINI_API_KEY / GOOGLE_API_KEY is required for Gemini image generation.");
      }
      const data = await this.callGeminiInteraction(env.geminiKey, {
        model: models.image,
        input: prompt,
        response_modalities: ["text", "image"],
        generation_config: { thinking_level: "medium" },
        response_format: {
          type: "image",
          aspect_ratio: aspectRatio,
          image_size: imageSize,
          mime_type: "image/png",
        },
      });

      const block = this.findMediaBlock(data, "image");
      if (!block) {
        throw new Error("Gemini response contained no generated image.");
      }
      const { buffer, mimeType } = await this.decodeMediaBytes(block, env.geminiKey);
      mkdirSync(dirnameSafe(outPath), { recursive: true });
      writeFileSync(outPath, buffer);
      return {
        path: outPath,
        mimeType,
        bytes: buffer.length,
        provider: "gemini",
        model: models.image,
      };
    }

    if (provider === "openai") {
      if (!env.openaiKey) {
        throw new Error("OPENAI_API_KEY is required for OpenAI-compatible image generation.");
      }
      const base = (
        this.config.baseUrl ??
        env.openaiBaseUrl ??
        "https://api.openai.com/v1"
      ).replace(/\/+$/, "");
      const data = await this.postJson(
        `${base}/images/generations`,
        { model: models.image, prompt, response_format: "b64_json" },
        { Authorization: `Bearer ${env.openaiKey}` }
      );
      const b64 = data?.data?.[0]?.b64_json;
      if (typeof b64 !== "string") {
        throw new Error("OpenAI image response missing b64_json.");
      }
      const buffer = Buffer.from(b64, "base64");
      mkdirSync(dirnameSafe(outPath), { recursive: true });
      writeFileSync(outPath, buffer);
      return {
        path: outPath,
        mimeType: "image/png",
        bytes: buffer.length,
        provider: "openai",
        model: models.image,
      };
    }

    throw new Error(`Provider "${provider}" does not support image generation.`);
  }

  async generateVideo(
    prompt: string,
    outPath: string,
    durationSeconds = 6,
    resolution = "720p",
    aspectRatio = "16:9",
    providerOverride?: AIProvider
  ): Promise<AIMediaResult> {
    const env = this.readEnv();
    const provider =
      providerOverride && providerOverride !== "auto"
        ? providerOverride
        : this.resolveActiveProvider(env);
    this.ensureExternalConfigured(provider, "video generation");
    const models = this.resolveModels(provider, env);

    if (provider !== "gemini") {
      throw new Error(
        `Video generation requires the Gemini Omni backend (set GEMINI_API_KEY). Active provider is "${provider}".`
      );
    }
    if (!env.geminiKey) {
      throw new Error("GEMINI_API_KEY / GOOGLE_API_KEY is required for Gemini video generation.");
    }

    const clampedDuration = Math.max(3, Math.min(15, Math.round(durationSeconds)));
    const data = await this.callGeminiInteraction(env.geminiKey, {
      model: models.video,
      input: prompt,
      response_modalities: ["video"],
      response_format: {
        type: "video",
        duration: `${clampedDuration}s`,
        resolution,
        aspect_ratio: aspectRatio,
      },
    });

    const block = this.findMediaBlock(data, "video");
    if (!block) {
      throw new Error("Gemini Omni response contained no generated video.");
    }
    const { buffer, mimeType } = await this.decodeMediaBytes(block, env.geminiKey);
    mkdirSync(dirnameSafe(outPath), { recursive: true });
    writeFileSync(outPath, buffer);
    return {
      path: outPath,
      mimeType,
      bytes: buffer.length,
      provider: "gemini",
      model: models.video,
    };
  }

  async buildApp(
    spec: string,
    outDir: string,
    providerOverride?: AIProvider
  ): Promise<AIAppResult> {
    const env = this.readEnv();
    const provider =
      providerOverride && providerOverride !== "auto"
        ? providerOverride
        : this.resolveActiveProvider(env);
    const models = this.resolveModels(provider, env);

    if (provider === "local") {
      const localRes = this.createLocalInteraction({
        model: models.code,
        input: `User: Build a standalone HTML app for: ${spec}\nAssistant:\n`,
        generation_config: { max_output_tokens: 160, temperature: 0.4, top_k: 12 },
        store: false,
      });

      const cleanedLocal = stripCodeFences(localRes.output_text);
      let files: Array<{ path: string; content: string }> | undefined;
      let summary = `Created offline app via local ${localRes.model}.`;

      try {
        const parsedLocal = JSON.parse(cleanedLocal) as {
          summary?: string;
          files?: Array<{ path: string; content: string }>;
        };
        if (Array.isArray(parsedLocal.files) && parsedLocal.files.length > 0) {
          files = parsedLocal.files;
          if (parsedLocal.summary) summary = parsedLocal.summary;
        }
      } catch {
        // Local SFT model may emit HTML/SVG directly instead of a JSON wrapper.
      }

      if (!files) {
        const isFullDoc = /<!doctype html|<html\b/i.test(cleanedLocal);
        const safeSpec = spec.replace(/[<>&]/g, "");
        const bodyContent = cleanedLocal || `<p>${safeSpec}</p>`;
        const htmlContent = isFullDoc
          ? bodyContent
          : `<!doctype html>\n<html lang="en">\n<head>\n  <meta charset="utf-8">\n  <meta name="viewport" content="width=device-width,initial-scale=1">\n  <title>${safeSpec.slice(0, 60)}</title>\n  <style>body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;margin:2rem;line-height:1.5}main{max-width:720px;margin:auto;padding:1.5rem;border:1px solid #334155;border-radius:12px;background:#1e293b}</style>\n</head>\n<body>\n  <main>\n    <h1>${safeSpec.slice(0, 80)}</h1>\n    ${bodyContent}\n  </main>\n</body>\n</html>\n`;
        files = [{ path: "index.html", content: htmlContent }];
      }

      mkdirSync(outDir, { recursive: true });
      const written: string[] = [];
      for (const file of files) {
        if (!file || typeof file.path !== "string" || typeof file.content !== "string") continue;
        const target = resolveSafeChild(outDir, file.path);
        mkdirSync(path.dirname(target), { recursive: true });
        writeFileSync(target, file.content, "utf8");
        written.push(file.path);
      }

      return {
        outDir,
        files: written,
        provider: "local",
        model: localRes.model,
        summary,
      };
    }

    this.ensureExternalConfigured(provider, "building multi-file apps");

    const sys =
      `You are a software architect building clean, self-contained, offline-first web applications.\n` +
      `IMPORTANT portability rules:\n` +
      `- Build apps to work standalone when opened offline via file:// or downloaded to another phone/PC, without requiring localhost.\n` +
      `- Prefer a single self-contained index.html with inline <style> and <script>, OR relative ./ paths with classic <script src="./app.js" defer></script> (avoid <script type="module"> which fails file:// CORS).\n` +
      `- Do NOT hardcode localhost URLs or /api/* server calls unless explicitly asked.\n` +
      `Return ONLY valid JSON matching:\n` +
      `{"summary":"short description","files":[{"path":"index.html","content":"..."}]}\n` +
      `For any .oshpyt file included, follow OSHPYT v3.1 rules:\n${OSHPYT_V31_LANGUAGE_SPEC}`;

    const res = await this.ask(
      `Build a clean runnable application in ${outDir} for:\n${spec}`,
      sys,
      models.code,
      provider
    );

    const cleaned = stripCodeFences(res.text);
    const parsed = JSON.parse(cleaned) as {
      summary?: string;
      files?: Array<{ path: string; content: string }>;
    };

    if (!Array.isArray(parsed.files) || parsed.files.length === 0) {
      throw new Error("App generator did not return a non-empty files array.");
    }

    mkdirSync(outDir, { recursive: true });
    const written: string[] = [];

    for (const file of parsed.files) {
      if (!file || typeof file.path !== "string" || typeof file.content !== "string") {
        continue;
      }
      const target = resolveSafeChild(outDir, file.path);
      if (file.path.endsWith(".oshpyt")) {
        const check = verifyOshpytSyntax(file.content);
        if (!check.ok) {
          throw new Error(
            `Generated OSHPYT file "${file.path}" failed syntax check (${check.line}:${check.col}: ${check.message}).`
          );
        }
      }
      mkdirSync(path.dirname(target), { recursive: true });
      writeFileSync(target, file.content, "utf8");
      written.push(file.path);
    }

    if (written.length === 0) {
      throw new Error("No valid files were emitted by app generator.");
    }

    return {
      outDir,
      files: written,
      provider: res.provider,
      model: res.model,
      summary: parsed.summary ?? `Created ${written.length} files in ${outDir}.`,
    };
  }
}

function dirnameSafe(p: string): string {
  return path.dirname(path.resolve(p));
}
