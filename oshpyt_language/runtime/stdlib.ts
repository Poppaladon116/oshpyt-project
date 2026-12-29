import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { verifyOshpytSyntax } from "./ai-bridge";
import type { SourceLocation } from "./parser";
import {
  isOpaqueValue,
  type OpaqueValue,
  type OshpytNativeBridge,
} from "./native-llm";

export type StdlibFn = (
  args: unknown[],
  loc: SourceLocation
) => Promise<unknown> | unknown;

function reqNum(val: unknown, fnName: string, loc: SourceLocation): number {
  if (typeof val !== "number" || !Number.isFinite(val)) {
    throw new Error(`${fnName} expects finite Number at ${loc.line}:${loc.col}.`);
  }
  return val;
}

function reqStr(val: unknown, fnName: string, loc: SourceLocation): string {
  if (typeof val !== "string") {
    throw new Error(`${fnName} expects String at ${loc.line}:${loc.col}.`);
  }
  return val;
}

function reqOpaque(
  val: unknown,
  kind: OpaqueValue["__oshpytType"],
  fnName: string,
  loc: SourceLocation
): OpaqueValue {
  if (!isOpaqueValue(val) || val.__oshpytType !== kind) {
    throw new Error(`${fnName} expects ${kind} at ${loc.line}:${loc.col}.`);
  }
  return val;
}

function reqTensorOrNum(
  val: unknown,
  fnName: string,
  loc: SourceLocation
): number | OpaqueValue {
  if (typeof val === "number") return val;
  if (isOpaqueValue(val) && val.__oshpytType === "Tensor") return val;
  throw new Error(`${fnName} expects Tensor at ${loc.line}:${loc.col}.`);
}

function reqModelOrNum(
  val: unknown,
  fnName: string,
  loc: SourceLocation
): number | OpaqueValue {
  if (typeof val === "number") return val;
  if (isOpaqueValue(val) && val.__oshpytType === "Model") return val;
  if (Array.isArray(val) && val.length > 0 && isOpaqueValue(val[0]) && val[0].__oshpytType === "Model") {
    return val[0];
  }
  throw new Error(`${fnName} expects Model at ${loc.line}:${loc.col}.`);
}

export const BUILTIN_MODULE_DEFAULT_ALIASES: Record<string, string> = {
  "ml.tensor": "Tensor",
  "ml.io": "IO",
  "ml.tokenizer": "Tokenizer",
  "ml.data": "DataLoader",
  "ml.transformer": "Transformer",
  "ml.loss": "Loss",
  "ml.grad": "Grad",
  "ml.optimizer": "Optimizer",
  "ml.ai": "AI",
};

export function createBuiltinModuleNamespace(
  moduleName: string,
  bridge: OshpytNativeBridge
): Map<string, StdlibFn> | undefined {
  switch (moduleName) {
    case "ml.tensor":
      return new Map<string, StdlibFn>([
        ["Zeros", (args) => bridge.v31TensorZeros(args[0])],
        ["Ones", (args) => bridge.v31TensorOnes(args[0])],
        [
          "RandomNormal",
          (args, loc) =>
            bridge.v31TensorRandomNormal(
              args[0],
              args[1] !== undefined ? reqNum(args[1], "Tensor.RandomNormal", loc) : 0,
              args[2] !== undefined ? reqNum(args[2], "Tensor.RandomNormal", loc) : 0.02
            ),
        ],
        [
          "FromList",
          (args, loc) => {
            if (args.length === 1) {
              return bridge.v31TensorFromNested(args[0]);
            }
            if (!Array.isArray(args[0])) {
              throw new Error(`Tensor.FromList expects List at ${loc.line}:${loc.col}.`);
            }
            const flat = args[0].map((v) => reqNum(v, "Tensor.FromList", loc));
            return bridge.tensorFromList(
              flat,
              reqNum(args[1], "Tensor.FromList", loc),
              reqNum(args[2], "Tensor.FromList", loc)
            );
          },
        ],
        ["Shape", (args, loc) => bridge.v31TensorShape(reqTensorOrNum(args[0], "Tensor.Shape", loc))],
        [
          "Item",
          (args, loc) => {
            if (isOpaqueValue(args[0]) && args[0].__oshpytType === "Loss") {
              return bridge.v31TensorItem(args[0]);
            }
            return bridge.v31TensorItem(reqTensorOrNum(args[0], "Tensor.Item", loc));
          },
        ],
        [
          "Add",
          (args, loc) =>
            bridge.v31TensorBinary(
              "add",
              reqTensorOrNum(args[0], "Tensor.Add", loc),
              reqTensorOrNum(args[1], "Tensor.Add", loc)
            ),
        ],
        [
          "Sub",
          (args, loc) =>
            bridge.v31TensorBinary(
              "sub",
              reqTensorOrNum(args[0], "Tensor.Sub", loc),
              reqTensorOrNum(args[1], "Tensor.Sub", loc)
            ),
        ],
        [
          "Mul",
          (args, loc) =>
            bridge.v31TensorBinary(
              "mul",
              reqTensorOrNum(args[0], "Tensor.Mul", loc),
              reqTensorOrNum(args[1], "Tensor.Mul", loc)
            ),
        ],
        [
          "Scale",
          (args, loc) =>
            bridge.v31TensorScale(
              reqTensorOrNum(args[0], "Tensor.Scale", loc),
              reqNum(args[1], "Tensor.Scale", loc)
            ),
        ],
        [
          "MatMul",
          (args, loc) =>
            bridge.v31TensorMatmul(
              reqTensorOrNum(args[0], "Tensor.MatMul", loc),
              reqTensorOrNum(args[1], "Tensor.MatMul", loc)
            ),
        ],
        [
          "Transpose",
          (args, loc) =>
            bridge.v31TensorTranspose(reqTensorOrNum(args[0], "Tensor.Transpose", loc)),
        ],
        [
          "Reshape",
          (args, loc) =>
            bridge.v31TensorReshape(reqTensorOrNum(args[0], "Tensor.Reshape", loc), args[1]),
        ],
        [
          "Sum",
          (args, loc) => bridge.v31TensorReduce("sum", reqTensorOrNum(args[0], "Tensor.Sum", loc)),
        ],
        [
          "Mean",
          (args, loc) => bridge.v31TensorReduce("mean", reqTensorOrNum(args[0], "Tensor.Mean", loc)),
        ],
        [
          "ArgMax",
          (args, loc) => bridge.v31TensorArgMax(reqTensorOrNum(args[0], "Tensor.ArgMax", loc)),
        ],
        [
          "RowSoftmax",
          (args, loc) =>
            bridge.v31TensorUnary("rowSoftmax", reqTensorOrNum(args[0], "Tensor.RowSoftmax", loc)),
        ],
        [
          "CausalMask",
          (args, loc) => bridge.v31TensorCausalMask(reqNum(args[0], "Tensor.CausalMask", loc)),
        ],
        [
          "GELU",
          (args, loc) =>
            bridge.v31TensorUnary("gelu", reqTensorOrNum(args[0], "Tensor.GELU", loc)),
        ],
        [
          "ReLU",
          (args, loc) =>
            bridge.v31TensorUnary("relu", reqTensorOrNum(args[0], "Tensor.ReLU", loc)),
        ],
        [
          "LastRow",
          (args, loc) =>
            bridge.v31TensorLastRow(reqTensorOrNum(args[0], "Tensor.LastRow", loc)),
        ],
        [
          "TakeLast",
          (args, loc) => {
            const count = reqNum(args[1], "Tensor.TakeLast", loc);
            if (Array.isArray(args[0])) {
              return args[0].slice(-count);
            }
            const list = bridge.tensorToList(reqTensorOrNum(args[0], "Tensor.TakeLast", loc));
            return list.slice(-count);
          },
        ],
        [
          "Append",
          (args, loc) => {
            const val = args[1];
            if (Array.isArray(args[0])) {
              return [...args[0], val];
            }
            const list = bridge.tensorToList(reqTensorOrNum(args[0], "Tensor.Append", loc));
            return [...list, reqNum(val, "Tensor.Append", loc)];
          },
        ],
        [
          "TopKSample",
          (args, loc) =>
            bridge.v31TopKSample(
              reqTensorOrNum(args[0], "Tensor.TopKSample", loc),
              args[1] !== undefined ? reqNum(args[1], "Tensor.TopKSample", loc) : 0.8,
              args[2] !== undefined ? reqNum(args[2], "Tensor.TopKSample", loc) : 40
            ),
        ],
        [
          "ToList",
          (args, loc) => bridge.tensorToList(reqTensorOrNum(args[0], "Tensor.ToList", loc)),
        ],
        [
          "Destroy",
          (args, loc) => bridge.tensorDestroy(reqTensorOrNum(args[0], "Tensor.Destroy", loc)),
        ],
      ]);

    case "ml.io":
      return new Map<string, StdlibFn>([
        ["ReadText", (args, loc) => readFileSync(reqStr(args[0], "IO.ReadText", loc), "utf8")],
        [
          "WriteText",
          (args, loc) => {
            const filePath = reqStr(args[0], "IO.WriteText", loc);
            const content = reqStr(args[1], "IO.WriteText", loc);
            mkdirSync(dirname(filePath), { recursive: true });
            writeFileSync(filePath, content, "utf8");
            return true;
          },
        ],
        ["Exists", (args, loc) => existsSync(reqStr(args[0], "IO.Exists", loc))],
        ["MakeDir", (args, loc) => bridge.ioMakeDir(reqStr(args[0], "IO.MakeDir", loc))],
        ["Remove", (args, loc) => bridge.ioRemove(reqStr(args[0], "IO.Remove", loc))],
      ]);

    case "ml.tokenizer":
      return new Map<string, StdlibFn>([
        [
          "BPETrain",
          (args, loc) =>
            bridge.v31TokenizerBPETrain(
              reqStr(args[0], "Tokenizer.BPETrain", loc),
              args[1] !== undefined ? reqNum(args[1], "Tokenizer.BPETrain", loc) : 512
            ),
        ],
        ["Load", (args, loc) => bridge.v31TokenizerLoad(reqStr(args[0], "Tokenizer.Load", loc))],
        [
          "Save",
          (args, loc) =>
            bridge.v31TokenizerSave(
              reqOpaque(args[0], "Tokenizer", "Tokenizer.Save", loc),
              reqStr(args[1], "Tokenizer.Save", loc)
            ),
        ],
        [
          "Encode",
          (args, loc) =>
            bridge.v31TokenizerEncode(
              reqOpaque(args[0], "Tokenizer", "Tokenizer.Encode", loc),
              reqStr(args[1], "Tokenizer.Encode", loc),
              Boolean(args[2] ?? false)
            ),
        ],
        [
          "Decode",
          (args, loc) => {
            const tok = reqOpaque(args[0], "Tokenizer", "Tokenizer.Decode", loc);
            const ids = Array.isArray(args[1])
              ? args[1].map((v) => reqNum(v, "Tokenizer.Decode", loc))
              : bridge.tensorToList(reqTensorOrNum(args[1], "Tokenizer.Decode", loc));
            return bridge.v31TokenizerDecode(tok, ids);
          },
        ],
        [
          "EOSId",
          (args, loc) =>
            bridge.v31TokenizerSpecialId(
              reqOpaque(args[0], "Tokenizer", "Tokenizer.EOSId", loc),
              "eos"
            ),
        ],
        [
          "PadId",
          (args, loc) =>
            bridge.v31TokenizerSpecialId(
              reqOpaque(args[0], "Tokenizer", "Tokenizer.PadId", loc),
              "pad"
            ),
        ],
        [
          "UnkId",
          (args, loc) =>
            bridge.v31TokenizerSpecialId(
              reqOpaque(args[0], "Tokenizer", "Tokenizer.UnkId", loc),
              "unk"
            ),
        ],
        [
          "BOSId",
          (args, loc) =>
            bridge.v31TokenizerSpecialId(
              reqOpaque(args[0], "Tokenizer", "Tokenizer.BOSId", loc),
              "bos"
            ),
        ],
        [
          "VocabSize",
          (args, loc) =>
            bridge.v31TokenizerSpecialId(
              reqOpaque(args[0], "Tokenizer", "Tokenizer.VocabSize", loc),
              "vocabSize"
            ),
        ],
      ]);

    case "ml.data":
      return new Map<string, StdlibFn>([
        [
          "CausalLM",
          (args, loc) =>
            bridge.v31DataLoaderCausalLM(
              args[0] as number[] | OpaqueValue,
              reqNum(args[1], "DataLoader.CausalLM", loc),
              reqNum(args[2], "DataLoader.CausalLM", loc),
              Boolean(args[3] ?? false)
            ),
        ],
        [
          "Reset",
          (args, loc) =>
            bridge.v31DataLoaderReset(
              reqOpaque(args[0], "DataLoader", "DataLoader.Reset", loc)
            ),
        ],
        [
          "HasNext",
          (args, loc) =>
            bridge.v31DataLoaderHasNext(
              reqOpaque(args[0], "DataLoader", "DataLoader.HasNext", loc)
            ),
        ],
        [
          "Next",
          (args, loc) =>
            bridge.v31DataLoaderNext(
              reqOpaque(args[0], "DataLoader", "DataLoader.Next", loc)
            ),
        ],
      ]);

    case "ml.transformer":
      return new Map<string, StdlibFn>([
        [
          "CausalLM",
          (args, loc) => {
            if (typeof args[0] !== "object" || args[0] === null || Array.isArray(args[0])) {
              throw new Error(`Transformer.CausalLM expects config Dict at ${loc.line}:${loc.col}.`);
            }
            return bridge.v31TransformerCausalLM(args[0] as Record<string, unknown>);
          },
        ],
        [
          "Forward",
          (args, loc) =>
            bridge.v31TransformerForward(
              reqModelOrNum(args[0], "Transformer.Forward", loc),
              args[1] as number[] | OpaqueValue
            ),
        ],
        [
          "Parameters",
          (args, loc) => [reqModelOrNum(args[0], "Transformer.Parameters", loc)],
        ],
        [
          "Save",
          (args, loc) =>
            bridge.v31TransformerSave(
              reqModelOrNum(args[0], "Transformer.Save", loc),
              reqStr(args[1], "Transformer.Save", loc)
            ),
        ],
        [
          "Load",
          (args, loc) =>
            bridge.v31TransformerLoad(reqStr(args[0], "Transformer.Load", loc)),
        ],
        [
          "ContextLength",
          (args, loc) =>
            bridge.v31TransformerContextLength(
              reqModelOrNum(args[0], "Transformer.ContextLength", loc)
            ),
        ],
        [
          "Destroy",
          (args, loc) =>
            bridge.destroyModel(reqModelOrNum(args[0], "Transformer.Destroy", loc)),
        ],
      ]);

    case "ml.loss":
      return new Map<string, StdlibFn>([
        [
          "CrossEntropy",
          (args, loc) =>
            bridge.v31LossCrossEntropy(
              reqOpaque(args[0], "Tensor", "Loss.CrossEntropy", loc),
              args[1] as number[] | OpaqueValue
            ),
        ],
      ]);

    case "ml.grad":
      return new Map<string, StdlibFn>([
        [
          "Backward",
          (args, loc) =>
            bridge.v31GradBackward(reqOpaque(args[0], "Loss", "Grad.Backward", loc)),
        ],
        [
          "ClipGlobalNorm",
          (args, loc) => {
            const ref = reqModelOrNum(args[0], "Grad.ClipGlobalNorm", loc);
            const modelObj: OpaqueValue = isOpaqueValue(ref)
              ? ref
              : { __oshpytType: "Model", handle: ref };
            return bridge.v31ClipGlobalNorm(
              modelObj,
              reqNum(args[1], "Grad.ClipGlobalNorm", loc)
            );
          },
        ],
      ]);

    case "ml.optimizer":
      return new Map<string, StdlibFn>([
        [
          "AdamW",
          (args, loc) => {
            const ref = reqModelOrNum(args[0], "Optimizer.AdamW", loc);
            const modelObj: OpaqueValue = isOpaqueValue(ref)
              ? ref
              : { __oshpytType: "Model", handle: ref };
            return bridge.v31OptimizerCreate(
              "adamw",
              modelObj,
              reqNum(args[1], "Optimizer.AdamW", loc),
              args[2] !== undefined ? reqNum(args[2], "Optimizer.AdamW", loc) : 0.9,
              args[3] !== undefined ? reqNum(args[3], "Optimizer.AdamW", loc) : 0.999,
              args[4] !== undefined ? reqNum(args[4], "Optimizer.AdamW", loc) : 1e-8,
              args[5] !== undefined ? reqNum(args[5], "Optimizer.AdamW", loc) : 0.01
            );
          },
        ],
        [
          "SGD",
          (args, loc) => {
            const ref = reqModelOrNum(args[0], "Optimizer.SGD", loc);
            const modelObj: OpaqueValue = isOpaqueValue(ref)
              ? ref
              : { __oshpytType: "Model", handle: ref };
            return bridge.v31OptimizerCreate(
              "sgd",
              modelObj,
              reqNum(args[1], "Optimizer.SGD", loc)
            );
          },
        ],
        [
          "ZeroGrad",
          (args, loc) =>
            bridge.v31OptimizerZeroGrad(
              reqOpaque(args[0], "Optimizer", "Optimizer.ZeroGrad", loc)
            ),
        ],
        [
          "Step",
          (args, loc) =>
            bridge.v31OptimizerStep(
              reqOpaque(args[0], "Optimizer", "Optimizer.Step", loc)
            ),
        ],
      ]);

    case "ml.ai": {
      const formatStatus = (st: ReturnType<typeof bridge.ai.getStatus>) =>
        `active=${st.activeProvider} (gemini=${st.geminiConfigured}, openai=${st.openaiConfigured}, ollama=${st.ollamaUrl}, local=${st.localModelReady}, text=${st.models.text}, code=${st.models.code}, image=${st.models.image}, video=${st.models.video})`;

      return new Map<string, StdlibFn>([
        ["Status", () => formatStatus(bridge.ai.getStatus())],
        [
          "Configure",
          (args, loc) => {
            const st = bridge.ai.configure(
              reqStr(args[0], "AI.Configure", loc),
              args[1] !== undefined ? reqStr(args[1], "AI.Configure", loc) : undefined,
              args[2] !== undefined ? reqStr(args[2], "AI.Configure", loc) : undefined
            );
            return formatStatus(st);
          },
        ],
        [
          "Ask",
          async (args, loc) => {
            const res = await bridge.ai.ask(
              reqStr(args[0], "AI.Ask", loc),
              args[1] !== undefined ? reqStr(args[1], "AI.Ask", loc) : undefined,
              args[2] !== undefined ? reqStr(args[2], "AI.Ask", loc) : undefined
            );
            return res.text;
          },
        ],
        [
          "Interact",
          async (args, loc) => {
            const prevId =
              args[1] !== undefined && String(args[1]).trim() !== ""
                ? reqStr(args[1], "AI.Interact", loc)
                : bridge.ai.getLastInteractionId();
            const res = await bridge.ai.ask(
              reqStr(args[0], "AI.Interact", loc),
              args[2] !== undefined ? reqStr(args[2], "AI.Interact", loc) : undefined,
              args[3] !== undefined ? reqStr(args[3], "AI.Interact", loc) : undefined,
              undefined,
              prevId
            );
            return res.text;
          },
        ],
        ["LastId", () => bridge.ai.getLastInteractionId() ?? ""],
        [
          "ResetChat",
          () => {
            bridge.ai.resetConversation();
            return true;
          },
        ],
        [
          "WriteOshpyt",
          async (args, loc) => {
            const res = await bridge.ai.writeOshpyt(
              reqStr(args[0], "AI.WriteOshpyt", loc),
              args[1] !== undefined ? reqStr(args[1], "AI.WriteOshpyt", loc) : undefined
            );
            return res.code;
          },
        ],
        [
          "CheckOshpyt",
          (args, loc) => {
            const res = verifyOshpytSyntax(reqStr(args[0], "AI.CheckOshpyt", loc));
            return res.ok
              ? "OK"
              : `${res.phase} error at ${res.line}:${res.col}: ${res.message}`;
          },
        ],
        [
          "GenerateImage",
          async (args, loc) => {
            const res = await bridge.ai.generateImage(
              reqStr(args[0], "AI.GenerateImage", loc),
              reqStr(args[1], "AI.GenerateImage", loc),
              args[2] !== undefined ? reqStr(args[2], "AI.GenerateImage", loc) : "1:1",
              args[3] !== undefined ? reqStr(args[3], "AI.GenerateImage", loc) : "1K"
            );
            return res.path;
          },
        ],
        [
          "GenerateVideo",
          async (args, loc) => {
            const res = await bridge.ai.generateVideo(
              reqStr(args[0], "AI.GenerateVideo", loc),
              reqStr(args[1], "AI.GenerateVideo", loc),
              args[2] !== undefined ? reqNum(args[2], "AI.GenerateVideo", loc) : 6,
              args[3] !== undefined ? reqStr(args[3], "AI.GenerateVideo", loc) : "720p",
              args[4] !== undefined ? reqStr(args[4], "AI.GenerateVideo", loc) : "16:9"
            );
            return res.path;
          },
        ],
        [
          "BuildApp",
          async (args, loc) => {
            const res = await bridge.ai.buildApp(
              reqStr(args[0], "AI.BuildApp", loc),
              reqStr(args[1], "AI.BuildApp", loc)
            );
            return `${res.summary} [${res.files.join(", ")}]`;
          },
        ],
      ]);
    }

    default:
      return undefined;
  }
}
