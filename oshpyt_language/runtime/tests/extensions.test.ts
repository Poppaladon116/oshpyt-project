import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { existsSync } from "node:fs";
import { rm } from "node:fs/promises";
import { join, resolve } from "node:path";
import { lex } from "../lexer";
import { Parser } from "../parser";
import { Interpreter } from "../interpreter";
import { ModuleRunner } from "../module-runner";

function parse(source: string) {
  return new Parser(lex(source)).parse();
}

const scratchDir = join(process.cwd(), ".oshpyt-test-ext");

let interpreter: Interpreter;
let logSpy: ReturnType<typeof vi.spyOn>;

beforeEach(async () => {
  await rm(scratchDir, { recursive: true, force: true });
  interpreter = new Interpreter();
  logSpy = vi.spyOn(console, "log").mockImplementation(() => undefined);
});

afterEach(async () => {
  logSpy.mockRestore();
  await rm(scratchDir, { recursive: true, force: true });
});

test("supports -- comments, escape sequences, dicts, indexing, and .length", async () => {
  const program = parse(`
    -- Header comment
    Define MakeToken(kind, text) {
      Return {"type": kind, "value": text}
    }

    Create word as String
    Set word to "a\\tb\\n\\"c\\"\\\\"
    Call Print(word.length)
    Call Print(word[0])

    Create items as List
    Set items to [Call MakeToken("ID", "foo")] + [Call MakeToken("NUM", "7")]
    Call Print(items.length)
    Call Print(items[1]["type"])
    Call Print(items[1]["value"])
  `);

  interpreter.register(program);
  await interpreter.executeTopLevelCalls(program);

  expect(logSpy).toHaveBeenNthCalledWith(1, 8);
  expect(logSpy).toHaveBeenNthCalledWith(2, "a");
  expect(logSpy).toHaveBeenNthCalledWith(3, 2);
  expect(logSpy).toHaveBeenNthCalledWith(4, "NUM");
  expect(logSpy).toHaveBeenNthCalledWith(5, "7");
});

test("supports math, string/list helpers, and file I/O built-ins", async () => {
  const filePath = join(scratchDir, "sample.txt").replace(/\\/g, "/");
  const program = parse(`
    Call Print(Floor(Sqrt(20)))
    Call Print(Abs(-7) + Pow(2, 3))
    Call Print(RoundCheck(Log(Exp(3))))

    Define RoundCheck(x) {
      Return Floor(x + 0.0001)
    }

    Create parts as List
    Set parts to Split("one,two,three", ",")
    Call Print(Join(parts, "|"))
    Call Print(Contains("oshpyt", "pyt"))
    Call Print(Slice("abcdef", 1, 4))

    Call WriteFile("${filePath}", "hello oshpyt")
    Call Print(FileExists("${filePath}"))
    Call Print(ReadFile("${filePath}"))
  `);

  interpreter.register(program);
  await interpreter.executeTopLevelCalls(program);

  expect(logSpy).toHaveBeenNthCalledWith(1, 4);
  expect(logSpy).toHaveBeenNthCalledWith(2, 15);
  expect(logSpy).toHaveBeenNthCalledWith(3, 3);
  expect(logSpy).toHaveBeenNthCalledWith(4, "one|two|three");
  expect(logSpy).toHaveBeenNthCalledWith(5, true);
  expect(logSpy).toHaveBeenNthCalledWith(6, "bcd");
  expect(logSpy).toHaveBeenNthCalledWith(7, true);
  expect(logSpy).toHaveBeenNthCalledWith(8, "hello oshpyt");
});

test("supports native Tensor built-ins via oshpyt_engine.dll", async () => {
  const program = parse(`
    Create a as Number
    Set a to TensorFromList([1, 2, 3, 4], 2, 2)
    Create b as Number
    Set b to TensorFromList([2, 0, 0, 2], 2, 2)
    Create c as Number
    Set c to TensorMatmul(a, b)
    Call TensorScale(c, 0.5)
    Call Print(TensorToList(c))
    Call TensorDestroy(a)
    Call TensorDestroy(b)
    Call TensorDestroy(c)
  `);

  interpreter.register(program);
  await interpreter.executeTopLevelCalls(program);

  expect(logSpy).toHaveBeenCalledWith([1, 2, 3, 4]);
});

test("runs tokenizer.oshpyt and tokenizer_tests.oshpyt via ModuleRunner", async () => {
  const runner = new ModuleRunner(interpreter);
  await runner.runFiles([
    resolve("oshpyt_language/tokenizer.oshpyt"),
    resolve("oshpyt_language/tests/tokenizer_tests.oshpyt"),
  ]);

  const calls = logSpy.mock.calls.map((c) => String(c[0]));
  const passCount = calls.filter((line) => line.startsWith("[PASS]")).length;
  const failCount = calls.filter((line) => line.startsWith("[FAIL]")).length;

  expect(passCount).toBe(15);
  expect(failCount).toBe(0);
});

test("loads and generates text with TransformerLM from OSHPYT when checkpoint exists", async () => {
  const modelDir = resolve("models/oshpyt_transformer_v1");
  if (!existsSync(modelDir)) {
    return;
  }

  const program = parse(`
    Create m as Number
    Set m to LoadModel("models/oshpyt_transformer_v1")
    Create info as Dict
    Set info to ModelInfo(m)
    Call Print(info["contextLength"])
    Create out as String
    Set out to GenerateText(m, "The sun", 6, 0.8)
    Call Print(TypeOf(out))
    Call DestroyModel(m)
  `);

  interpreter.register(program);
  await interpreter.executeTopLevelCalls(program);

  expect(typeof logSpy.mock.calls[0][0]).toBe("number");
  expect(logSpy.mock.calls[0][0] as number).toBeGreaterThan(0);
  expect(logSpy).toHaveBeenNthCalledWith(2, "String");
});
