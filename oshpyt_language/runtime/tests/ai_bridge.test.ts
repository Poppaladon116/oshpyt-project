import { afterEach, beforeEach, expect, test } from "vitest";
import { existsSync, readFileSync } from "node:fs";
import { mkdir, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { OshpytAIBridge, verifyOshpytSyntax } from "../ai-bridge";
import { Interpreter } from "../interpreter";
import { ModuleRunner } from "../module-runner";
import { OshpytNativeBridge } from "../native-llm";

const scratchDir = join(process.cwd(), ".oshpyt-test-ai");

beforeEach(async () => {
  await rm(scratchDir, { recursive: true, force: true });
  await mkdir(scratchDir, { recursive: true });
});

afterEach(async () => {
  await rm(scratchDir, { recursive: true, force: true });
});

test("verifyOshpytSyntax accepts valid v3.1 code and pinpoints syntax errors", () => {
  const ok = verifyOshpytSyntax("Constant LIMIT is 5;\nLog LIMIT;");
  expect(ok.ok).toBe(true);

  const bad = verifyOshpytSyntax("Create x as Number;\nSet x to ;");
  expect(bad.ok).toBe(false);
  if (!bad.ok) {
    expect(bad.line).toBe(2);
  }
});

test("OshpytAIBridge reads .env, asks Gemini Interactions, repairs invalid OSHPYT code, and writes media/apps", async () => {
  await writeFile(join(scratchDir, ".env"), "GEMINI_API_KEY=test-secret-key\n", "utf8");

  let callCount = 0;
  const mockFetch: typeof fetch = async (input, init) => {
    const url = String(input);
    const body = init?.body ? JSON.parse(String(init.body)) : {};

    if (url.endsWith("/v1beta/interactions")) {
      callCount++;

      if (body.response_modalities?.includes("image")) {
        const pngStub = Buffer.from("PNG_FAKE_BYTES").toString("base64");
        return new Response(
          JSON.stringify({
            id: "int-img-1",
            output_image: { type: "image", mime_type: "image/png", data: pngStub },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      if (body.response_modalities?.includes("video")) {
        const mp4Stub = Buffer.from("MP4_FAKE_BYTES").toString("base64");
        return new Response(
          JSON.stringify({
            id: "int-vid-1",
            output_video: { type: "video", mime_type: "video/mp4", data: mp4Stub },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      if (String(body.system_instruction ?? "").includes("software architect")) {
        return new Response(
          JSON.stringify({
            id: "int-app-1",
            output_text: JSON.stringify({
              summary: "Created counter app",
              files: [
                { path: "index.html", content: "<h1>Counter</h1>" },
                { path: "logic.oshpyt", content: "Constant STEP is 1;\nLog STEP;" },
              ],
            }),
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      // First WriteOshpyt turn intentionally returns a syntax error; second turn returns valid code.
      if (String(body.system_instruction ?? "").includes("OSHPYT v3.1")) {
        const text =
          callCount === 1
            ? "```oshpyt\nCreate n as Number;\nSet n to ;\n```"
            : "```oshpyt\nCreate n as Number;\nSet n to 7;\nLog n;\n```";
        return new Response(JSON.stringify({ id: `int-${callCount}`, output_text: text }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }

      return new Response(
        JSON.stringify({ id: "int-chat-1", output_text: "Gravity curves spacetime." }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    throw new Error(`Unexpected fetch URL in test: ${url}`);
  };

  const bridge = new OshpytAIBridge({ rootDir: scratchDir, fetchImpl: mockFetch });
  const status = bridge.getStatus();
  expect(status.activeProvider).toBe("gemini");
  expect(status.geminiConfigured).toBe(true);

  // 1. Auto-repair invalid OSHPYT on retry
  const oshpytOutPath = join(scratchDir, "out", "demo.oshpyt");
  const codeRes = await bridge.writeOshpyt("Store 7 in n and print it", oshpytOutPath);
  expect(codeRes.verified).toBe(true);
  expect(codeRes.attempts).toBe(2);
  expect(readFileSync(oshpytOutPath, "utf8")).toContain("Create n as Number;");

  // 2. General Q&A
  const chatRes = await bridge.ask("Why do planets orbit stars?");
  expect(chatRes.text).toBe("Gravity curves spacetime.");

  // 3. Image & Video save
  const imgOut = join(scratchDir, "out", "pic.png");
  const imgRes = await bridge.generateImage("Glass bridge", imgOut);
  expect(imgRes.bytes).toBe(Buffer.from("PNG_FAKE_BYTES").length);
  expect(existsSync(imgOut)).toBe(true);

  const vidOut = join(scratchDir, "out", "clip.mp4");
  const vidRes = await bridge.generateVideo("Rolling sea", vidOut, 6, "720p");
  expect(vidRes.bytes).toBe(Buffer.from("MP4_FAKE_BYTES").length);
  expect(existsSync(vidOut)).toBe(true);

  // 4. App builder with embedded .oshpyt syntax check
  const appOut = join(scratchDir, "out", "app");
  const appRes = await bridge.buildApp("Counter web app + OSHPYT logic", appOut);
  expect(appRes.files).toEqual(["index.html", "logic.oshpyt"]);
  expect(readFileSync(join(appOut, "index.html"), "utf8")).toBe("<h1>Counter</h1>");
});

test("OSHPYT programs can Import ml.ai as AI and invoke Ollama/local backends", async () => {
  const logs: string[] = [];
  const nativeBridge = new OshpytNativeBridge(process.cwd());
  nativeBridge.ai.setFetchImpl(async (input) => {
    const url = String(input);
    if (url.endsWith("/api/chat")) {
      return new Response(
        JSON.stringify({ message: { content: "Define Greet(name) {\n  Return name;\n} Returns String;\nLog Call Greet(\"OSHPYT\");" } }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    throw new Error(`Unexpected URL: ${url}`);
  });

  const interpreter = new Interpreter(
    async () => "",
    nativeBridge,
    (v) => logs.push(String(v))
  );
  const runner = new ModuleRunner(interpreter);

  await runner.runSource(
    `
    Import ml.ai as AI;
    {
      Call AI.Configure("ollama", "qwen2.5-coder");
      Create code as String;
      Set code to Call AI.WriteOshpyt("Define Greet returning String");
      Log Call AI.CheckOshpyt(code);
      Call AI.Configure("local", "oshpyt_transformer_v1");
      Create gen as String;
      Set gen to Call AI.Ask("The sun");
      Log Length(gen) > 0;
      Create turn1 as String;
      Set turn1 to Call AI.Interact("How do I declare a variable in OSHPYT?", "", "Answer concisely.");
      Create id1 as String;
      Set id1 to Call AI.LastId();
      Create turn2 as String;
      Set turn2 to Call AI.Interact("Can you give an example?", id1);
      Create id2 as String;
      Set id2 to Call AI.LastId();
      Log Length(turn1) > 0;
      Log Length(turn2) > 0;
      Log id1 != id2;
    }
    `,
    join(scratchDir, "ai_prog.oshpyt")
  );

  expect(logs[0]).toBe("OK");
  expect(logs[1]).toBe("true");
  expect(logs[2]).toBe("true");
  expect(logs[3]).toBe("true");
  expect(logs[4]).toBe("true");
}, 30_000);

test("Local Interactions protocol supports stateful turns, system_instruction, store=false, and SSE stream events", () => {
  const bridge = new OshpytAIBridge({ rootDir: process.cwd() });

  const turn1 = bridge.createLocalInteraction({
    input: "The sun",
    system_instruction: "Write clear English sentences.",
    generation_config: { temperature: 0.5, top_k: 10, max_output_tokens: 16 },
  });

  expect(turn1.id).toMatch(/^local_int_/);
  expect(turn1.status).toBe("completed");
  expect(turn1.output_text.length).toBeGreaterThan(0);
  expect(turn1.steps[0].type).toBe("model_output");
  expect(turn1.steps[0].content[0]).toEqual({ type: "text", text: turn1.output_text });
  expect(turn1.usage.total_tokens).toBe(turn1.usage.input_tokens + turn1.usage.output_tokens);
  expect(bridge.getLocalInteraction(turn1.id)?.output_text).toBe(turn1.output_text);

  const turn2 = bridge.createLocalInteraction({
    input: [{ type: "text", text: "What happened next?" }],
    previous_interaction_id: turn1.id,
    generation_config: { max_output_tokens: 12 },
  });
  expect(turn2.previous_interaction_id).toBe(turn1.id);
  expect(turn2.output_text.length).toBeGreaterThan(0);

  const ephemeral = bridge.createLocalInteraction({
    input: "Stateless prompt",
    store: false,
    generation_config: { max_output_tokens: 8 },
  });
  expect(bridge.getLocalInteraction(ephemeral.id)).toBeUndefined();

  const streamEvents = bridge.buildLocalInteractionStreamEvents(turn1);
  expect(streamEvents[0].event_type).toBe("interaction.created");
  expect(streamEvents[1].event_type).toBe("step.start");
  expect(streamEvents.some((e) => e.event_type === "step.delta")).toBe(true);
  expect(streamEvents[streamEvents.length - 2].event_type).toBe("step.stop");
  expect(streamEvents[streamEvents.length - 1].event_type).toBe("interaction.completed");
}, 30_000);

test("Local provider unlocks offline SVG generateImage and buildApp without external API keys", async () => {
  const { cp } = await import("node:fs/promises");
  const modelSrc = join(process.cwd(), "models", "oshpyt_transformer_v1");
  if (!existsSync(modelSrc)) {
    return;
  }

  await cp(modelSrc, join(scratchDir, "models", "oshpyt_transformer_v1"), { recursive: true });

  const bridge = new OshpytAIBridge({ rootDir: scratchDir, provider: "local" });
  const status = bridge.getStatus();
  expect(status.activeProvider).toBe("local");
  expect(status.models.image).toContain("svg");

  const svgReqPath = join(scratchDir, "out", "local_art.png");
  const imgRes = await bridge.generateImage("Golden sunrise wave", svgReqPath);
  expect(imgRes.provider).toBe("local");
  expect(imgRes.mimeType).toBe("image/svg+xml");
  expect(imgRes.path.endsWith(".svg")).toBe(true);
  expect(existsSync(imgRes.path)).toBe(true);
  expect(readFileSync(imgRes.path, "utf8")).toContain("<svg");

  const appDir = join(scratchDir, "out", "local_app");
  const appRes = await bridge.buildApp("Simple unit calculator", appDir);
  expect(appRes.provider).toBe("local");
  expect(appRes.files).toContain("index.html");
  expect(existsSync(join(appDir, "index.html"))).toBe(true);

  try {
    const codeRes = await bridge.writeOshpyt("Print 7 in OSHPYT", join(scratchDir, "out", "local.oshpyt"));
    expect(codeRes.provider).toBe("local");
    expect(codeRes.verified).toBe(true);
  } catch (err) {
    expect((err as Error).message).toMatch(/did not pass parser verification/);
  }
}, 30_000);
