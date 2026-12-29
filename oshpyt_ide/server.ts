import cors from "cors";
import express, { type NextFunction, type Request, type Response } from "express";
import rateLimit from "express-rate-limit";
import helmet from "helmet";
import { createHash, createHmac, timingSafeEqual } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import {
  deleteWorkspaceFile,
  listWorkspaceFiles,
  readWorkspaceFile,
  writeWorkspaceFile,
} from "./workspace-fs";
import {
  checkOshpytSource,
  IdeModelManager,
  runOshpytProgram,
} from "./runner-service";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

export interface IdeAppOptions {
  apiToken?: string;
  publicMode?: "ide" | "api-only";
  corsOrigin?: string;
  rateLimitMax?: number;
}

function readServerEnv(rootDir: string): Record<string, string> {
  const envPath = path.join(rootDir, ".env");
  const out: Record<string, string> = {};
  if (existsSync(envPath)) {
    for (const rawLine of readFileSync(envPath, "utf8").split(/\r?\n/)) {
      const line = rawLine.trim();
      if (!line || line.startsWith("#")) continue;
      const eq = line.indexOf("=");
      if (eq <= 0) continue;
      const k = line.slice(0, eq).trim();
      let v = line.slice(eq + 1).trim();
      if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) {
        v = v.slice(1, -1);
      }
      out[k] = v;
    }
  }
  return out;
}

function safeTokenEqual(a: string, b: string): boolean {
  const ha = createHash("sha256").update(a, "utf8").digest();
  const hb = createHash("sha256").update(b, "utf8").digest();
  return timingSafeEqual(ha, hb);
}

function sessionCookieDigest(apiToken: string): string {
  return createHmac("sha256", apiToken).update("oshpyt-studio-session-v1").digest("hex");
}

function parseCookie(header: string | undefined, name: string): string | undefined {
  if (!header) return undefined;
  for (const part of header.split(";")) {
    const idx = part.indexOf("=");
    if (idx <= 0) continue;
    if (part.slice(0, idx).trim() === name) {
      return decodeURIComponent(part.slice(idx + 1).trim());
    }
  }
  return undefined;
}

export function createIdeApp(
  rootDir = path.resolve(__dirname, ".."),
  options: IdeAppOptions = {}
) {
  const dotEnv = readServerEnv(rootDir);
  const envGet = (key: string): string | undefined => {
    const v = process.env[key] ?? dotEnv[key];
    return v && v.trim() !== "" ? v.trim() : undefined;
  };

  const apiToken = options.apiToken ?? envGet("OSHPYT_API_TOKEN");
  const publicMode: "ide" | "api-only" =
    options.publicMode ??
    (envGet("OSHPYT_PUBLIC_MODE") === "api-only" ? "api-only" : "ide");
  const corsOrigin = options.corsOrigin ?? envGet("OSHPYT_CORS_ORIGIN");
  const rateLimitMax =
    options.rateLimitMax ?? Number(envGet("OSHPYT_RATE_LIMIT_MAX") ?? "180");

  const app = express();
  const modelManager = new IdeModelManager(rootDir);

  app.locals.modelManager = modelManager;
  app.locals.aiBridge = modelManager.aiBridge;

  app.set("trust proxy", 1);
  app.use(
    helmet({
      contentSecurityPolicy: false,
      crossOriginEmbedderPolicy: false,
      frameguard: { action: "sameorigin" },
    })
  );

  if (corsOrigin) {
    const allowed = corsOrigin.split(",").map((s) => s.trim()).filter(Boolean);
    app.use(
      cors({
        origin: allowed.includes("*") ? true : allowed,
        credentials: !allowed.includes("*"),
      })
    );
  }

  app.use(express.json({ limit: "2mb" }));

  if (rateLimitMax > 0) {
    const limiter = rateLimit({
      windowMs: 60_000,
      max: rateLimitMax,
      standardHeaders: true,
      legacyHeaders: false,
      message: { error: "Rate limit exceeded. Please wait before sending more requests." },
    });
    app.use("/api/", limiter);
    app.use("/local/", limiter);
  }

  app.get("/api/health", (_req, res) => {
    res.json({
      status: "ok",
      ide: "OSHPYT Studio v3.1",
      authRequired: Boolean(apiToken),
      publicMode,
    });
  });

  app.post("/api/auth/login", (req, res) => {
    if (!apiToken) {
      res.json({ ok: true, authRequired: false });
      return;
    }
    const candidate = String(req.body?.token ?? "");
    if (!candidate || !safeTokenEqual(candidate, apiToken)) {
      res.status(401).json({ error: "Invalid access token." });
      return;
    }
    const digest = sessionCookieDigest(apiToken);
    const secureFlag = req.secure || req.get("x-forwarded-proto") === "https" ? "; Secure" : "";
    res.setHeader(
      "Set-Cookie",
      `__oshpyt_token=${encodeURIComponent(digest)}; HttpOnly; SameSite=Lax; Path=/${secureFlag}`
    );
    res.json({ ok: true, authRequired: true });
  });

  app.post("/api/auth/logout", (_req, res) => {
    res.setHeader(
      "Set-Cookie",
      "__oshpyt_token=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0"
    );
    res.json({ ok: true });
  });

  const requireAuth = (req: Request, res: Response, next: NextFunction) => {
    if (!apiToken) {
      next();
      return;
    }
    const authHdr = req.get("authorization") ?? "";
    const bearer = authHdr.toLowerCase().startsWith("bearer ")
      ? authHdr.slice(7).trim()
      : undefined;
    const headerToken =
      bearer ?? req.get("x-oshpyt-token")?.trim() ?? req.get("x-goog-api-key")?.trim();

    if (headerToken && safeTokenEqual(headerToken, apiToken)) {
      next();
      return;
    }

    const cookieDigest = parseCookie(req.get("cookie"), "__oshpyt_token");
    if (cookieDigest && safeTokenEqual(cookieDigest, sessionCookieDigest(apiToken))) {
      next();
      return;
    }

    res.status(401).json({ error: "Authentication required. Provide OSHPYT_API_TOKEN." });
  };

  const requireIdeWriteMode = (_req: Request, res: Response, next: NextFunction) => {
    if (publicMode === "api-only") {
      res.status(403).json({
        error: "Workspace editing, code execution, and training are disabled in api-only mode.",
      });
      return;
    }
    next();
  };

  app.use(express.static(path.join(__dirname, "public")));
  app.use("/api/", requireAuth);
  app.use("/local/", requireAuth);
  app.use("/generated", requireAuth, express.static(path.join(rootDir, "generated")));

  app.get("/api/files", requireIdeWriteMode, (_req, res) => {
    try {
      res.json({ files: listWorkspaceFiles(rootDir) });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get("/api/file", requireIdeWriteMode, (req, res) => {
    try {
      const relPath = String(req.query.path ?? "");
      const content = readWorkspaceFile(rootDir, relPath);
      res.json({ path: relPath, content });
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  });

  app.put("/api/file", requireIdeWriteMode, (req, res) => {
    try {
      const { path: relPath, content } = req.body ?? {};
      if (typeof relPath !== "string" || typeof content !== "string") {
        res.status(400).json({ error: "path and content strings are required." });
        return;
      }
      const entry = writeWorkspaceFile(rootDir, relPath, content);
      res.json({ ok: true, file: entry });
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  });

  app.delete("/api/file", requireIdeWriteMode, (req, res) => {
    try {
      const relPath = String(req.query.path ?? "");
      deleteWorkspaceFile(rootDir, relPath);
      res.json({ ok: true });
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  });

  app.post("/api/check", requireIdeWriteMode, (req, res) => {
    const source = String(req.body?.source ?? "");
    res.json(checkOshpytSource(source));
  });

  app.post("/api/run", requireIdeWriteMode, async (req, res) => {
    try {
      const { source, filePath, preloadFiles, stdinLines } = req.body ?? {};
      const result = await runOshpytProgram(rootDir, {
        source: typeof source === "string" ? source : undefined,
        filePath: typeof filePath === "string" ? filePath : undefined,
        preloadFiles: Array.isArray(preloadFiles)
          ? preloadFiles.map(String)
          : undefined,
        stdinLines: Array.isArray(stdinLines) ? stdinLines.map(String) : undefined,
      });
      res.json(result);
    } catch (err) {
      res.status(500).json({
        ok: false,
        output: [],
        durationMs: 0,
        error: { message: (err as Error).message, line: 1, col: 1, phase: "runtime" },
      });
    }
  });

  app.get("/api/model/status", (_req, res) => {
    try {
      res.json(modelManager.getStatus());
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post("/api/model/generate", (req, res) => {
    try {
      const { prompt, maxTokens, temperature, topK, topP, repetitionPenalty } = req.body ?? {};
      const result = modelManager.generate({
        prompt: String(prompt ?? "The"),
        maxTokens: maxTokens !== undefined ? Number(maxTokens) : undefined,
        temperature: temperature !== undefined ? Number(temperature) : undefined,
        topK: topK !== undefined ? Number(topK) : undefined,
        topP: topP !== undefined ? Number(topP) : undefined,
        repetitionPenalty:
          repetitionPenalty !== undefined ? Number(repetitionPenalty) : undefined,
      });
      res.json(result);
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  });

  app.post("/api/model/train", requireIdeWriteMode, async (req, res) => {
    const wantsStream = req.headers.accept?.includes("text/event-stream");
    const body = req.body ?? {};
    const trainOpts = {
      corpusPath: typeof body.corpusPath === "string" ? body.corpusPath : undefined,
      sftMasking: body.sftMasking !== undefined ? Boolean(body.sftMasking) : undefined,
      continueFromCheckpoint:
        body.continueFromCheckpoint !== undefined ? Boolean(body.continueFromCheckpoint) : undefined,
      vocabSize: body.vocabSize !== undefined ? Number(body.vocabSize) : undefined,
      contextLength: body.contextLength !== undefined ? Number(body.contextLength) : undefined,
      embeddingWidth: body.embeddingWidth !== undefined ? Number(body.embeddingWidth) : undefined,
      attentionHeads: body.attentionHeads !== undefined ? Number(body.attentionHeads) : undefined,
      layerCount: body.layerCount !== undefined ? Number(body.layerCount) : undefined,
      feedForwardWidth: body.feedForwardWidth !== undefined ? Number(body.feedForwardWidth) : undefined,
      activation: body.activation === "leaky_relu" ? ("leaky_relu" as const) : ("gelu" as const),
      dropout: body.dropout !== undefined ? Number(body.dropout) : undefined,
      cosineLr: body.cosineLr !== undefined ? Boolean(body.cosineLr) : undefined,
      epochs: body.epochs !== undefined ? Number(body.epochs) : undefined,
      learningRate: body.learningRate !== undefined ? Number(body.learningRate) : undefined,
      validationSplit: body.validationSplit !== undefined ? Number(body.validationSplit) : undefined,
    };

    if (wantsStream) {
      res.setHeader("Content-Type", "text/event-stream");
      res.setHeader("Cache-Control", "no-cache");
      res.setHeader("Connection", "keep-alive");

      try {
        const result = await modelManager.train(trainOpts, {
          onStart: (info) => {
            res.write(`event: start\ndata: ${JSON.stringify(info)}\n\n`);
          },
          onEpoch: (ev) => {
            res.write(`event: epoch\ndata: ${JSON.stringify(ev)}\n\n`);
          },
        });
        res.write(`event: done\ndata: ${JSON.stringify(result)}\n\n`);
      } catch (err) {
        res.write(
          `event: error\ndata: ${JSON.stringify({ error: (err as Error).message })}\n\n`
        );
      } finally {
        res.end();
      }
      return;
    }

    try {
      const result = await modelManager.train(trainOpts);
      res.json(result);
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  });

  app.get("/api/ai/status", (_req, res) => {
    try {
      res.json(modelManager.getAiStatus());
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get("/api/generated", (_req, res) => {
    try {
      res.json({ items: modelManager.listGeneratedArtifacts() });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get("/api/generated/download", (req, res) => {
    try {
      const relPath = String(req.query.path ?? "");
      const format = typeof req.query.format === "string" ? req.query.format : undefined;
      const payload = modelManager.getGeneratedDownload(relPath, format);

      if (payload.kind === "file") {
        res.setHeader(
          "Content-Disposition",
          `attachment; filename="${payload.filename}"`
        );
        res.sendFile(payload.absPath, { dotfiles: "allow" });
        return;
      }

      res.setHeader("Content-Type", payload.contentType);
      res.setHeader(
        "Content-Disposition",
        `attachment; filename="${payload.filename}"`
      );
      res.send(payload.buffer);
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  });

  app.delete("/api/generated", (req, res) => {
    try {
      const relPath = String(req.query.path ?? "");
      modelManager.deleteGeneratedArtifact(relPath);
      res.json({ ok: true });
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  });

  app.post("/api/ai/ask", async (req, res) => {
    try {
      const body = req.body ?? {};
      const result = await modelManager.runAiRequest({
        mode: typeof body.mode === "string" ? body.mode : "oshpyt",
        prompt: String(body.prompt ?? ""),
        provider: typeof body.provider === "string" ? (body.provider as any) : "auto",
        model: typeof body.model === "string" ? body.model : undefined,
        previousInteractionId:
          typeof body.previousInteractionId === "string" && body.previousInteractionId.trim() !== ""
            ? body.previousInteractionId
            : undefined,
        systemInstruction:
          typeof body.systemInstruction === "string" && body.systemInstruction.trim() !== ""
            ? body.systemInstruction
            : undefined,
        durationSeconds:
          body.durationSeconds !== undefined ? Number(body.durationSeconds) : undefined,
        aspectRatio: typeof body.aspectRatio === "string" ? body.aspectRatio : undefined,
      });
      res.json(result);
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  });

  app.post("/local/v1beta/interactions", (req, res) => {
    try {
      const body = req.body ?? {};
      const interaction = modelManager.aiBridge.createLocalInteraction({
        model: typeof body.model === "string" ? body.model : undefined,
        input: body.input,
        system_instruction:
          typeof body.system_instruction === "string" ? body.system_instruction : undefined,
        previous_interaction_id:
          typeof body.previous_interaction_id === "string"
            ? body.previous_interaction_id
            : undefined,
        generation_config: body.generation_config,
        store: body.store !== undefined ? Boolean(body.store) : true,
        stream: Boolean(body.stream),
      });

      if (body.stream) {
        res.setHeader("Content-Type", "text/event-stream");
        res.setHeader("Cache-Control", "no-cache");
        res.setHeader("Connection", "keep-alive");
        const events = modelManager.aiBridge.buildLocalInteractionStreamEvents(interaction);
        for (const ev of events) {
          res.write(`data: ${JSON.stringify(ev)}\n\n`);
        }
        res.end();
        return;
      }

      res.json(interaction);
    } catch (err) {
      const msg = (err as Error).message;
      const status = msg.startsWith("Unknown previous_interaction_id") ? 404 : 400;
      res.status(status).json({ error: { message: msg } });
    }
  });

  app.get("/local/v1beta/interactions/:id", (req, res) => {
    const found = modelManager.aiBridge.getLocalInteraction(String(req.params.id ?? ""));
    if (!found) {
      res.status(404).json({ error: { message: "Interaction not found." } });
      return;
    }
    res.json(found);
  });

  return app;
}

const isEntrypoint =
  process.argv[1] &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isEntrypoint) {
  const port = Number(process.env.PORT ?? 3100);
  const host = process.env.HOST ?? "0.0.0.0";
  const app = createIdeApp();
  app.listen(port, host, () => {
    console.log(`OSHPYT Studio IDE running at http://${host}:${port}`);
  });
}
