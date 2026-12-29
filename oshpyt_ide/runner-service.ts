import { existsSync, readdirSync, rmSync, statSync } from "node:fs";
import * as path from "node:path";
import { lex, LexerError, type Token } from "../oshpyt_language/runtime/lexer";
import { Parser, ParserError, type Node } from "../oshpyt_language/runtime/parser";
import { Interpreter, type RuntimeValue } from "../oshpyt_language/runtime/interpreter";
import { ModuleRunner } from "../oshpyt_language/runtime/module-runner";
import { OshpytAIBridge, type AIProvider } from "../oshpyt_language/runtime/ai-bridge";
import { isOpaqueValue, OshpytNativeBridge } from "../oshpyt_language/runtime/native-llm";
import { loadTokenizer, type Tokenizer } from "../rnn_dev/New_tokenizer";
import {
  runTransformerTraining,
  type EpochMetrics,
} from "../rnn_dev/trainer_core";
import {
  TransformerLM,
  generateTextWithModel,
  type FFNActivation,
  type TransformerConfig,
} from "../rnn_dev/transformer_lm";
import {
  buildStandaloneAppHtml,
  packageDirectoryAsZip,
} from "./export-bundle";
import { listWorkspaceFiles, resolveSafeWorkspacePath } from "./workspace-fs";

export interface DiagnosticInfo {
  message: string;
  line: number;
  col: number;
  phase: "lexer" | "parser" | "runtime";
}

export interface GeneratedArtifact {
  id: string;
  kind: "app" | "image" | "video" | "oshpyt" | "file";
  name: string;
  path: string;
  url: string;
  entryUrl?: string;
  files?: string[];
  size: number;
  updatedAt: number;
}

export interface CheckResult {
  ok: boolean;
  tokenCount: number;
  tokens: Token[];
  ast: Node[];
  error?: DiagnosticInfo;
}

export interface RunResult {
  ok: boolean;
  output: string[];
  durationMs: number;
  error?: DiagnosticInfo;
}

function extractLocation(message: string): { line: number; col: number } {
  const match = message.match(/(\d+):(\d+)/);
  if (!match) {
    return { line: 1, col: 1 };
  }
  return {
    line: Number(match[1]),
    col: Number(match[2]),
  };
}

function formatRuntimeOutput(value: RuntimeValue): string {
  if (isOpaqueValue(value)) {
    const shape = value.shape ? ` shape=[${value.shape.join(", ")}]` : "";
    return `<${value.__oshpytType} #${value.handle}${shape}>`;
  }
  if (Array.isArray(value)) {
    return `[${value.map((v) => formatRuntimeOutput(v)).join(", ")}]`;
  }
  if (typeof value === "object" && value !== null) {
    const pairs = Object.keys(value).map(
      (k) => `"${k}": ${formatRuntimeOutput((value as Record<string, RuntimeValue>)[k])}`
    );
    return `{${pairs.join(", ")}}`;
  }
  return String(value);
}

export function checkOshpytSource(source: string): CheckResult {
  let tokens: Token[] = [];
  try {
    tokens = lex(source);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    const { line, col } = extractLocation(message);
    return {
      ok: false,
      tokenCount: 0,
      tokens: [],
      ast: [],
      error: {
        message,
        line,
        col,
        phase: err instanceof LexerError ? "lexer" : "parser",
      },
    };
  }

  try {
    const ast = new Parser(tokens).parse();
    return {
      ok: true,
      tokenCount: tokens.length,
      tokens,
      ast,
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    const { line, col } = extractLocation(message);
    return {
      ok: false,
      tokenCount: tokens.length,
      tokens,
      ast: [],
      error: {
        message,
        line,
        col,
        phase: err instanceof ParserError ? "parser" : "lexer",
      },
    };
  }
}

export async function runOshpytProgram(
  rootDir: string,
  options: {
    source?: string;
    filePath?: string;
    preloadFiles?: string[];
    stdinLines?: string[];
  }
): Promise<RunResult> {
  const startedAt = Date.now();
  const output: string[] = [];
  const stdinQueue = [...(options.stdinLines ?? [])];

  const interpreter = new Interpreter(
    async (prompt) => {
      const next = stdinQueue.shift() ?? "";
      output.push(`${prompt}${next}`);
      return next;
    },
    new OshpytNativeBridge(rootDir),
    (value) => {
      output.push(formatRuntimeOutput(value));
    }
  );

  const runner = new ModuleRunner(interpreter);

  try {
    if (options.preloadFiles && options.preloadFiles.length > 0) {
      await runner.runFiles(
        options.preloadFiles.map((rel) => path.resolve(rootDir, rel))
      );
    }

    if (options.source !== undefined) {
      const virtualPath = options.filePath
        ? path.resolve(rootDir, options.filePath)
        : path.resolve(rootDir, "oshpyt_language", "scratch.oshpyt");
      await runner.runSource(options.source, virtualPath);
    } else if (options.filePath) {
      await runner.run(path.resolve(rootDir, options.filePath));
    } else {
      throw new Error("Either source or filePath must be provided.");
    }

    return {
      ok: true,
      output,
      durationMs: Date.now() - startedAt,
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    const { line, col } = extractLocation(message);
    const phase =
      err instanceof LexerError
        ? "lexer"
        : err instanceof ParserError
          ? "parser"
          : "runtime";

    return {
      ok: false,
      output,
      durationMs: Date.now() - startedAt,
      error: { message, line, col, phase },
    };
  }
}

export class IdeModelManager {
  readonly aiBridge: OshpytAIBridge;
  private model: TransformerLM | null = null;
  private tokenizer: Tokenizer | null = null;
  private training = false;

  constructor(private readonly rootDir: string) {
    this.aiBridge = new OshpytAIBridge({ rootDir });
  }

  getAiStatus() {
    return this.aiBridge.getStatus();
  }

  private classifyGeneratedKind(fileName: string): GeneratedArtifact["kind"] {
    const ext = path.extname(fileName).toLowerCase();
    if ([".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"].includes(ext)) return "image";
    if ([".mp4", ".webm", ".mov", ".m4v"].includes(ext)) return "video";
    if (ext === ".oshpyt") return "oshpyt";
    return "file";
  }

  listGeneratedArtifacts(): GeneratedArtifact[] {
    const baseDir = path.join(this.rootDir, "generated");
    if (!existsSync(baseDir)) return [];

    const items: GeneratedArtifact[] = [];
    const walk = (dir: string) => {
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        const rel = path.relative(baseDir, full).split(path.sep).join("/");

        if (entry.isDirectory()) {
          const children = readdirSync(full, { withFileTypes: true });
          const hasHtml = children.some(
            (c) => c.isFile() && c.name.toLowerCase().endsWith(".html")
          );
          if (hasHtml || entry.name.startsWith("app_")) {
            const files: string[] = [];
            let totalBytes = 0;
            let newest = statSync(full).mtimeMs;
            const collect = (subDir: string) => {
              for (const sub of readdirSync(subDir, { withFileTypes: true })) {
                const subFull = path.join(subDir, sub.name);
                if (sub.isDirectory()) {
                  collect(subFull);
                } else if (sub.isFile()) {
                  const st = statSync(subFull);
                  totalBytes += st.size;
                  newest = Math.max(newest, st.mtimeMs);
                  files.push(path.relative(full, subFull).split(path.sep).join("/"));
                }
              }
            };
            collect(full);
            files.sort();
            const entryFile = files.includes("index.html")
              ? "index.html"
              : files.find((f) => f.toLowerCase().endsWith(".html")) ?? files[0] ?? "";
            items.push({
              id: rel,
              kind: "app",
              name: entry.name,
              path: rel,
              url: `/generated/${rel}`,
              entryUrl: entryFile ? `/generated/${rel}/${entryFile}` : undefined,
              files,
              size: totalBytes,
              updatedAt: newest,
            });
          } else {
            walk(full);
          }
          continue;
        }

        if (!entry.isFile()) continue;
        const st = statSync(full);
        items.push({
          id: rel,
          kind: this.classifyGeneratedKind(entry.name),
          name: entry.name,
          path: rel,
          url: `/generated/${rel}`,
          size: st.size,
          updatedAt: st.mtimeMs,
        });
      }
    };

    walk(baseDir);
    return items.sort((a, b) => b.updatedAt - a.updatedAt);
  }

  deleteGeneratedArtifact(relPath: string): void {
    const { absPath } = this.resolveSafeGeneratedSubpath(relPath);
    if (!existsSync(absPath)) {
      throw new Error(`Generated item not found: ${relPath}`);
    }
    rmSync(absPath, { recursive: true, force: true });
  }

  getGeneratedDownload(
    relPath: string,
    format?: string
  ):
    | { kind: "file"; absPath: string; filename: string }
    | { kind: "buffer"; buffer: Buffer; filename: string; contentType: string } {
    const { absPath } = this.resolveSafeGeneratedSubpath(relPath);
    if (!existsSync(absPath)) {
      throw new Error(`Generated item not found: ${relPath}`);
    }

    const st = statSync(absPath);
    const safeBase = path.basename(absPath).replace(/[^a-zA-Z0-9._-]/g, "_");

    if (st.isDirectory()) {
      if (format === "html") {
        const { filename, html } = buildStandaloneAppHtml(absPath);
        return {
          kind: "buffer",
          buffer: Buffer.from(html, "utf8"),
          filename,
          contentType: "text/html; charset=utf-8",
        };
      }
      const zipBuf = packageDirectoryAsZip(absPath, safeBase);
      return {
        kind: "buffer",
        buffer: zipBuf,
        filename: `${safeBase}.zip`,
        contentType: "application/zip",
      };
    }

    return {
      kind: "file",
      absPath,
      filename: safeBase,
    };
  }

  private resolveSafeGeneratedSubpath(subpath: string): { absPath: string; webPath: string } {
    const cleaned = subpath.replace(/^[/\\]+/, "");
    const base = path.resolve(this.rootDir, "generated");
    const absPath = path.resolve(base, cleaned);
    const rel = path.relative(base, absPath);
    if (!rel || rel.startsWith("..") || path.isAbsolute(rel)) {
      throw new Error(`Invalid generated output path: ${subpath}`);
    }
    return {
      absPath,
      webPath: `/generated/${rel.split(path.sep).join("/")}`,
    };
  }

  async runAiRequest(options: {
    mode?: string;
    prompt: string;
    provider?: AIProvider;
    model?: string;
    previousInteractionId?: string;
    systemInstruction?: string;
    durationSeconds?: number;
    aspectRatio?: string;
  }) {
    const mode = options.mode ?? "oshpyt";
    const prompt = options.prompt.trim();
    if (!prompt) {
      throw new Error("Prompt cannot be empty.");
    }

    const provider = options.provider;
    const stamp = Date.now();

    if (mode === "chat") {
      const res = await this.aiBridge.ask(
        prompt,
        options.systemInstruction,
        options.model,
        provider,
        options.previousInteractionId
      );
      return { mode, ...res };
    }

    if (mode === "oshpyt") {
      const res = await this.aiBridge.writeOshpyt(prompt, undefined, provider);
      return { mode, ...res };
    }

    if (mode === "image") {
      const { absPath } = this.resolveSafeGeneratedSubpath(`image_${stamp}.png`);
      const res = await this.aiBridge.generateImage(
        prompt,
        absPath,
        options.aspectRatio ?? "1:1",
        "1K",
        provider
      );
      const genRoot = path.resolve(this.rootDir, "generated");
      const rel = path.relative(genRoot, path.resolve(res.path)).split(path.sep).join("/");
      const actualWebPath = `/generated/${rel}`;
      return { mode, ...res, webPath: actualWebPath };
    }

    if (mode === "video") {
      const { absPath, webPath } = this.resolveSafeGeneratedSubpath(`video_${stamp}.mp4`);
      const res = await this.aiBridge.generateVideo(
        prompt,
        absPath,
        options.durationSeconds ?? 6,
        "720p",
        options.aspectRatio ?? "16:9",
        provider
      );
      return { mode, ...res, webPath };
    }

    if (mode === "app") {
      const folder = `app_${stamp}`;
      const { absPath, webPath } = this.resolveSafeGeneratedSubpath(folder);
      const res = await this.aiBridge.buildApp(prompt, absPath, provider);
      const entry = res.files.includes("index.html")
        ? `${webPath}/index.html`
        : `${webPath}/${res.files[0]}`;
      return { mode, ...res, webPath, entryUrl: entry };
    }

    throw new Error(`Unsupported AI assistant mode: ${mode}`);
  }

  private get modelDir(): string {
    return path.join(this.rootDir, "models", "oshpyt_transformer_v1");
  }

  private get tokenizerDir(): string {
    return path.join(this.modelDir, "tokenizer");
  }

  private resolveCorpusPath(relCorpus?: string): string {
    if (relCorpus && relCorpus.trim() !== "") {
      const { absPath, normRel } = resolveSafeWorkspacePath(this.rootDir, relCorpus);
      if (!normRel.startsWith("data/") || !normRel.endsWith(".txt")) {
        throw new Error(`Corpus must be a .txt file inside data/: ${relCorpus}`);
      }
      return absPath;
    }

    return path.join(this.rootDir, "data", "train.txt");
  }

  private ensureLoaded(): { model: TransformerLM; tokenizer: Tokenizer } {
    if (!existsSync(this.modelDir) || !existsSync(this.tokenizerDir)) {
      throw new Error("No trained checkpoint found at models/oshpyt_transformer_v1.");
    }

    if (!this.tokenizer) {
      this.tokenizer = loadTokenizer(this.tokenizerDir);
    }
    if (!this.model) {
      this.model = TransformerLM.loadCheckpoint(this.modelDir);
    }
    return { model: this.model, tokenizer: this.tokenizer };
  }

  getStatus() {
    const corpora = listWorkspaceFiles(this.rootDir)
      .filter((f) => f.category === "data")
      .map((f) => f.path);

    const available =
      existsSync(path.join(this.modelDir, "config.json")) &&
      existsSync(path.join(this.tokenizerDir, "vocab.json"));

    if (!available) {
      return {
        available: false,
        training: this.training,
        modelDir: "models/oshpyt_transformer_v1",
        corpora,
      };
    }

    const { model, tokenizer } = this.ensureLoaded();
    return {
      available: true,
      training: this.training,
      modelDir: "models/oshpyt_transformer_v1",
      corpora,
      config: model.config,
      tokenizer: {
        mode: tokenizer.mode,
        vocabSize: tokenizer.vocabSize,
        merges: tokenizer.merges.length,
      },
    };
  }

  generate(options: {
    prompt: string;
    maxTokens?: number;
    temperature?: number;
    topK?: number;
    topP?: number;
    repetitionPenalty?: number;
  }) {
    const startedAt = Date.now();
    const { model, tokenizer } = this.ensureLoaded();
    const maxTokens = Math.max(1, Math.min(128, options.maxTokens ?? 40));
    const temperature = Math.max(0.05, Math.min(2.0, options.temperature ?? 0.5));
    const topK = Math.max(1, Math.min(200, options.topK ?? 10));
    const topP = Math.max(0.05, Math.min(1.0, options.topP ?? 0.9));
    const repetitionPenalty = Math.max(1.0, Math.min(2.5, options.repetitionPenalty ?? 1.15));

    const generated = generateTextWithModel(
      model,
      tokenizer,
      options.prompt,
      maxTokens,
      temperature,
      topK,
      topP,
      repetitionPenalty
    );

    const separator =
      !generated || options.prompt.endsWith("\n") || options.prompt.endsWith(" ")
        ? ""
        : " ";

    return {
      prompt: options.prompt,
      generated,
      fullText: generated ? `${options.prompt}${separator}${generated}` : options.prompt,
      durationMs: Date.now() - startedAt,
    };
  }

  async train(
    options: {
      corpusPath?: string;
      sftMasking?: boolean;
      continueFromCheckpoint?: boolean;
      vocabSize?: number;
      contextLength?: number;
      embeddingWidth?: number;
      attentionHeads?: number;
      layerCount?: number;
      feedForwardWidth?: number;
      activation?: FFNActivation;
      dropout?: number;
      cosineLr?: boolean;
      epochs?: number;
      learningRate?: number;
      validationSplit?: number;
    },
    callbacks?: {
      onStart?: (info: {
        config: TransformerConfig;
        merges: number;
        trainSequences: number;
        valSequences: number;
      }) => void;
      onEpoch?: (event: EpochMetrics) => void;
    }
  ) {
    if (this.training) {
      throw new Error("Training is already in progress.");
    }

    const corpusPath = this.resolveCorpusPath(options.corpusPath);
    if (!existsSync(corpusPath)) {
      throw new Error(`Training corpus not found: ${corpusPath}`);
    }

    this.training = true;
    const startedAt = Date.now();

    try {
      if (this.model) {
        this.model.destroy();
        this.model = null;
      }
      this.tokenizer = null;

      const sftMasking = Boolean(options.sftMasking);
      const initFromModelDir = options.continueFromCheckpoint ? this.modelDir : undefined;

      const result = await runTransformerTraining(
        {
          corpusPath,
          modelDir: this.modelDir,
          initFromModelDir,
          sftMasking,
          maxVocabSize: options.vocabSize ?? 2048,
          contextLength: options.contextLength ?? 128,
          embeddingWidth: options.embeddingWidth ?? 128,
          attentionHeads: options.attentionHeads ?? 4,
          layerCount: options.layerCount ?? 8,
          feedForwardWidth: options.feedForwardWidth,
          activation: options.activation ?? "gelu",
          dropout: options.dropout ?? 0.12,
          cosineLr: options.cosineLr ?? true,
          epochs: options.epochs ?? (sftMasking ? 6 : 12),
          learningRate: options.learningRate ?? (initFromModelDir || sftMasking ? 0.0005 : 0.0025),
          validationSplit: options.validationSplit ?? 0.15,
          yieldBetweenEpochs: true,
        },
        {
          onStart: (info) => callbacks?.onStart?.(info),
          onEpoch: (metrics) => callbacks?.onEpoch?.(metrics),
        }
      );

      this.model = result.model;
      this.tokenizer = result.tokenizer;

      return {
        ok: true,
        corpus: path.relative(this.rootDir, corpusPath).split(path.sep).join("/"),
        config: result.config,
        epochs: result.history.length,
        finalLoss: result.finalTrainLoss,
        finalPerplexity: result.finalTrainPerplexity,
        bestValLoss: result.bestValLoss,
        bestValPerplexity: result.bestValPerplexity,
        history: result.history,
        durationMs: Date.now() - startedAt,
      };
    } finally {
      this.training = false;
    }
  }
}
