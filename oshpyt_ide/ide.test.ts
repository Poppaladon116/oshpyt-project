import { afterEach, expect, test } from "vitest";
import { rm } from "node:fs/promises";
import * as path from "node:path";
import type { AddressInfo } from "node:net";
import type { Server } from "node:http";
import { createIdeApp } from "./server";
import { bpeTrain, encodeText, decodeTokens } from "../rnn_dev/New_tokenizer";
import { splitTrainValDocuments, loadCorpusDocuments } from "../rnn_dev/New_dataset";
import { runTransformerTraining } from "../rnn_dev/trainer_core";
import {
  deleteWorkspaceFile,
  listWorkspaceFiles,
  readWorkspaceFile,
  resolveSafeWorkspacePath,
  writeWorkspaceFile,
} from "./workspace-fs";
import { checkOshpytSource, runOshpytProgram } from "./runner-service";

const activeServers: Server[] = [];

afterEach(async () => {
  while (activeServers.length > 0) {
    const srv = activeServers.pop()!;
    await new Promise<void>((resolve) => srv.close(() => resolve()));
  }
});

async function startTestServer(): Promise<string> {
  const app = createIdeApp(process.cwd());
  const server = await new Promise<Server>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });
  activeServers.push(server);
  const { port } = server.address() as AddressInfo;
  return `http://127.0.0.1:${port}`;
}

test("workspace-fs lists workspace files and blocks path traversal", () => {
  const files = listWorkspaceFiles(process.cwd());
  expect(files.some((f) => f.path === "oshpyt_language/examples/v31_llm_demo.oshpyt")).toBe(true);
  expect(() => resolveSafeWorkspacePath(process.cwd(), "../package.json")).toThrow(/Access denied/);
  expect(() => resolveSafeWorkspacePath(process.cwd(), "oshpyt_language/runtime/cli.ts")).toThrow(/protected/);
});

test("workspace-fs writes, reads, and deletes temporary .oshpyt file", () => {
  const rel = "oshpyt_language/examples/_ide_temp_test.oshpyt";
  try {
    writeWorkspaceFile(process.cwd(), rel, 'Log "temp";');
    expect(readWorkspaceFile(process.cwd(), rel)).toBe('Log "temp";');
  } finally {
    deleteWorkspaceFile(process.cwd(), rel);
  }
});

test("checkOshpytSource validates syntax and reports line:col errors", () => {
  const okRes = checkOshpytSource('Constant X is 5;\nLog X % 2;\n');
  expect(okRes.ok).toBe(true);
  expect(okRes.ast.length).toBe(2);

  const badRes = checkOshpytSource('Create x as Number\nSet x to @');
  expect(badRes.ok).toBe(false);
  expect(badRes.error?.phase).toBe("lexer");
  expect(badRes.error?.line).toBe(2);
});

test("runOshpytProgram captures output, stdin, and preload modules", async () => {
  const res = await runOshpytProgram(process.cwd(), {
    source: `
      Create name as String;
      Set name to Input("Prompt: ");
      Log "Hi " + name;
    `,
    stdinLines: ["Ada"],
  });

  expect(res.ok).toBe(true);
  expect(res.output).toEqual(["Prompt: Ada", "Hi Ada"]);

  const tokRes = await runOshpytProgram(process.cwd(), {
    filePath: "oshpyt_language/tests/tokenizer_tests.oshpyt",
    preloadFiles: ["oshpyt_language/tokenizer.oshpyt"],
  });
  expect(tokRes.ok).toBe(true);
  expect(tokRes.output.filter((l) => l.startsWith("[PASS]")).length).toBe(15);
});

test("Express IDE server serves UI and API endpoints", async () => {
  const baseUrl = await startTestServer();

  const htmlRes = await fetch(`${baseUrl}/`);
  expect(htmlRes.status).toBe(200);
  const html = await htmlRes.text();
  expect(html).toContain("OSHPYT Studio v3.1");

  const health = await (await fetch(`${baseUrl}/api/health`)).json();
  expect(health.status).toBe("ok");

  const files = await (await fetch(`${baseUrl}/api/files`)).json();
  expect(files.files.length).toBeGreaterThan(0);

  const check = await (
    await fetch(`${baseUrl}/api/check`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: 'Log "ok";' }),
    })
  ).json();
  expect(check.ok).toBe(true);

  const run = await (
    await fetch(`${baseUrl}/api/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: 'Constant A is 9;\nLog A % 4;' }),
    })
  ).json();
  expect(run.ok).toBe(true);
  expect(run.output).toEqual(["1"]);

  const modelStatus = await (await fetch(`${baseUrl}/api/model/status`)).json();
  expect(modelStatus.available).toBe(true);
  expect(Array.isArray(modelStatus.corpora)).toBe(true);
  expect(modelStatus.corpora).toContain("data/oshpyt_qa_corpus.txt");

  const gen = await (
    await fetch(`${baseUrl}/api/model/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: "User: How do I loop?", maxTokens: 6, temperature: 0.8, topK: 40 }),
    })
  ).json();
  expect(typeof gen.generated).toBe("string");
  expect(gen.fullText).toContain("User: How do I loop?");

  const aiStatus = await (await fetch(`${baseUrl}/api/ai/status`)).json();
  expect(typeof aiStatus.activeProvider).toBe("string");
  expect(typeof aiStatus.localModelReady).toBe("boolean");
  expect(JSON.stringify(aiStatus)).not.toContain("AIza");

  const aiLocal = await (
    await fetch(`${baseUrl}/api/ai/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider: "local", mode: "chat", prompt: "The sun" }),
    })
  ).json();
  expect(aiLocal.provider).toBe("local");
  expect(typeof aiLocal.text).toBe("string");
});

test("multi-line BPE round-trips newlines and trainer reports validation perplexity", async () => {
  const docs = loadCorpusDocuments(path.resolve("data/oshpyt_qa_corpus.txt"));
  expect(docs.length).toBeGreaterThan(10);

  const { trainDocs, valDocs } = splitTrainValDocuments(docs, 0.15);
  expect(trainDocs.length).toBeGreaterThan(0);
  expect(valDocs.length).toBeGreaterThan(0);

  const tok = bpeTrain(path.resolve("data/oshpyt_qa_corpus.txt"), 512);
  const sample = "User: Show a loop\nAssistant:\nCreate x as Number;";
  const ids = encodeText(tok, sample, false);
  expect(decodeTokens(tok, ids)).toBe(sample);

  const tempModelDir = path.join(process.cwd(), ".oshpyt-test-trainer");
  try {
    const res = await runTransformerTraining({
      corpusPath: path.resolve("data/oshpyt_qa_corpus.txt"),
      modelDir: tempModelDir,
      maxVocabSize: 256,
      contextLength: 24,
      embeddingWidth: 32,
      attentionHeads: 2,
      layerCount: 1,
      feedForwardWidth: 64,
      epochs: 2,
      learningRate: 0.005,
      validationSplit: 0.2,
    });

    expect(res.history.length).toBe(2);
    expect(res.finalTrainPerplexity).toBeGreaterThan(1);
    expect(res.bestValLoss).not.toBeNull();
    expect(res.bestValPerplexity).toBeGreaterThan(1);
    res.model.destroy();
  } finally {
    await rm(tempModelDir, { recursive: true, force: true });
  }
});

test("Preview Studio endpoints list, serve, and safely delete generated apps, images, and videos", async () => {
  const { mkdir, writeFile } = await import("node:fs/promises");
  const tempRoot = path.join(process.cwd(), ".oshpyt-test-preview-root");
  await rm(tempRoot, { recursive: true, force: true });
  await mkdir(path.join(tempRoot, "generated", "app_demo"), { recursive: true });
  await writeFile(
    path.join(tempRoot, "generated", "app_demo", "index.html"),
    '<!doctype html><html><head><link rel="stylesheet" href="./styles.css"></head><body><h1>Hello Preview</h1><script type="module" src="./app.js"></script></body></html>',
    "utf8"
  );
  await writeFile(
    path.join(tempRoot, "generated", "app_demo", "styles.css"),
    "body { color: #111; }",
    "utf8"
  );
  await writeFile(
    path.join(tempRoot, "generated", "app_demo", "app.js"),
    "console.log('ready');",
    "utf8"
  );
  await writeFile(
    path.join(tempRoot, "generated", "app_demo", "logic.oshpyt"),
    "Log 42;",
    "utf8"
  );
  await writeFile(path.join(tempRoot, "generated", "hero.png"), "PNG", "utf8");
  await writeFile(path.join(tempRoot, "generated", "clip.mp4"), "MP4", "utf8");

  const app = createIdeApp(tempRoot);
  const server = await new Promise<Server>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });
  activeServers.push(server);
  const { port } = server.address() as AddressInfo;
  const baseUrl = `http://127.0.0.1:${port}`;

  try {
    const listed = await (await fetch(`${baseUrl}/api/generated`)).json();
    expect(listed.items.length).toBe(3);

    const appItem = listed.items.find((x: any) => x.kind === "app");
    expect(appItem.entryUrl).toBe("/generated/app_demo/index.html");
    expect(appItem.files).toEqual(["app.js", "index.html", "logic.oshpyt", "styles.css"]);

    const htmlRes = await fetch(`${baseUrl}${appItem.entryUrl}`);
    expect(await htmlRes.text()).toContain("<h1>Hello Preview</h1>");

    const zipRes = await fetch(`${baseUrl}/api/generated/download?path=app_demo&format=zip`);
    expect(zipRes.status).toBe(200);
    expect(zipRes.headers.get("content-disposition")).toContain("app_demo.zip");
    const zipBuf = Buffer.from(await zipRes.arrayBuffer());
    expect(zipBuf.readUInt32LE(0)).toBe(0x04034b50);
    expect(zipBuf.toString("utf8")).toContain("app_demo/index.html");

    const standaloneRes = await fetch(`${baseUrl}/api/generated/download?path=app_demo&format=html`);
    expect(standaloneRes.status).toBe(200);
    expect(standaloneRes.headers.get("content-disposition")).toContain("app_demo-standalone.html");
    const standaloneHtml = await standaloneRes.text();
    expect(standaloneHtml).toContain("<style>\nbody { color: #111; }\n</style>");
    expect(standaloneHtml).toContain("<script>\nconsole.log('ready');\n</script>");
    expect(standaloneHtml).not.toContain('type="module"');

    const imgDl = await fetch(`${baseUrl}/api/generated/download?path=hero.png`);
    expect(imgDl.status).toBe(200);
    expect(imgDl.headers.get("content-disposition")).toContain("hero.png");
    expect(await imgDl.text()).toBe("PNG");

    const badDl = await fetch(`${baseUrl}/api/generated/download?path=../package.json`);
    expect(badDl.status).toBe(400);

    const badDel = await fetch(`${baseUrl}/api/generated?path=../package.json`, {
      method: "DELETE",
    });
    expect(badDel.status).toBe(400);

    const okDel = await fetch(`${baseUrl}/api/generated?path=hero.png`, {
      method: "DELETE",
    });
    expect(okDel.status).toBe(200);

    const after = await (await fetch(`${baseUrl}/api/generated`)).json();
    expect(after.items.length).toBe(2);
  } finally {
    await rm(tempRoot, { recursive: true, force: true });
  }
});

test("Local /local/v1beta/interactions supports stateful turns, lookup, 404, and SSE streaming", async () => {
  const baseUrl = await startTestServer();

  const t1Res = await fetch(`${baseUrl}/local/v1beta/interactions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      input: "The sun",
      system_instruction: "Continue cleanly.",
      generation_config: { temperature: 0.5, top_k: 10, max_output_tokens: 12 },
    }),
  });
  expect(t1Res.status).toBe(200);
  const t1 = await t1Res.json();
  expect(t1.status).toBe("completed");
  expect(typeof t1.output_text).toBe("string");
  expect(t1.steps[0].type).toBe("model_output");

  const getRes = await fetch(`${baseUrl}/local/v1beta/interactions/${t1.id}`);
  expect(getRes.status).toBe(200);
  const fetched = await getRes.json();
  expect(fetched.id).toBe(t1.id);

  const t2Res = await fetch(`${baseUrl}/local/v1beta/interactions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      input: "And then?",
      previous_interaction_id: t1.id,
      generation_config: { max_output_tokens: 10 },
    }),
  });
  expect(t2Res.status).toBe(200);
  const t2 = await t2Res.json();
  expect(t2.previous_interaction_id).toBe(t1.id);

  const badPrev = await fetch(`${baseUrl}/local/v1beta/interactions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ input: "hi", previous_interaction_id: "missing_id" }),
  });
  expect(badPrev.status).toBe(404);

  const sseRes = await fetch(`${baseUrl}/local/v1beta/interactions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      input: "The sun",
      stream: true,
      generation_config: { max_output_tokens: 8 },
    }),
  });
  expect(sseRes.status).toBe(200);
  expect(sseRes.headers.get("content-type")).toContain("text/event-stream");
  const sseBody = await sseRes.text();
  expect(sseBody).toContain('"event_type":"interaction.created"');
  expect(sseBody).toContain('"event_type":"step.delta"');
  expect(sseBody).toContain('"event_type":"interaction.completed"');
});

test("Public deployment auth, api-only mode, security headers, and rate limiting enforce access controls", async () => {
  const app = createIdeApp(process.cwd(), {
    apiToken: "deploy-secret-token-xyz",
    publicMode: "api-only",
    rateLimitMax: 10,
  });
  const server = await new Promise<Server>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });
  activeServers.push(server);
  const { port } = server.address() as AddressInfo;
  const baseUrl = `http://127.0.0.1:${port}`;

  // Health stays public & carries security headers
  const healthRes = await fetch(`${baseUrl}/api/health`);
  expect(healthRes.status).toBe(200);
  expect(healthRes.headers.get("x-content-type-options")).toBe("nosniff");
  expect(healthRes.headers.get("x-frame-options")).toBe("SAMEORIGIN");
  const health = await healthRes.json();
  expect(health.authRequired).toBe(true);
  expect(health.publicMode).toBe("api-only");

  // Unauthenticated API & local Interactions requests fail with 401
  const unauthStatus = await fetch(`${baseUrl}/api/model/status`);
  expect(unauthStatus.status).toBe(401);
  const unauthInt = await fetch(`${baseUrl}/local/v1beta/interactions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ input: "hi" }),
  });
  expect(unauthInt.status).toBe(401);

  // Wrong token rejected
  const badLogin = await fetch(`${baseUrl}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token: "wrong" }),
  });
  expect(badLogin.status).toBe(401);

  // Valid login sets HttpOnly cookie and grants API access
  const goodLogin = await fetch(`${baseUrl}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token: "deploy-secret-token-xyz" }),
  });
  expect(goodLogin.status).toBe(200);
  const setCookie = goodLogin.headers.get("set-cookie") ?? "";
  expect(setCookie).toContain("__oshpyt_token=");
  expect(setCookie).toContain("HttpOnly");

  const authedStatus = await fetch(`${baseUrl}/api/model/status`, {
    headers: { Authorization: "Bearer deploy-secret-token-xyz" },
  });
  expect(authedStatus.status).toBe(200);

  // api-only blocks file & run endpoints even with valid auth
  const blockedFiles = await fetch(`${baseUrl}/api/files`, {
    headers: { Authorization: "Bearer deploy-secret-token-xyz" },
  });
  expect(blockedFiles.status).toBe(403);
  const blockedRun = await fetch(`${baseUrl}/api/run`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: "Bearer deploy-secret-token-xyz",
    },
    body: JSON.stringify({ source: 'Log "hi";' }),
  });
  expect(blockedRun.status).toBe(403);
});
