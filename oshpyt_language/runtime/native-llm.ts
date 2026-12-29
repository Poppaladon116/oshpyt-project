import * as fs from "node:fs";
import * as path from "node:path";
import { OshpytAIBridge } from "./ai-bridge";
import type { Tensor } from "../../rnn_dev/OshpytTensor";
import type { Tokenizer } from "../../rnn_dev/New_tokenizer";
import type {
  AdamWState,
  FFNActivation,
  TransformerConfig,
  TransformerGradients,
  TransformerLM,
} from "../../rnn_dev/transformer_lm";

export type OpaqueTypeName =
  | "Tensor"
  | "Tokenizer"
  | "Model"
  | "DataLoader"
  | "Batch"
  | "Optimizer"
  | "Loss";

export interface OpaqueValue {
  __oshpytType: OpaqueTypeName;
  handle: number;
  shape?: number[];
  meta?: Record<string, unknown>;
}

export function isOpaqueValue(value: unknown): value is OpaqueValue {
  return (
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value) &&
    "__oshpytType" in value &&
    typeof (value as OpaqueValue).__oshpytType === "string"
  );
}

interface LoadedModelEntry {
  model: TransformerLM;
  tokenizer?: Tokenizer;
  lastInputIds?: number[];
  pendingGrads?: TransformerGradients;
}

interface DataLoaderEntry {
  tokens: number[];
  batchSize: number;
  seqLen: number;
  shuffle: boolean;
  windows: Array<{ inputs: number[]; targets: number[] }>;
  position: number;
}

interface OptimizerEntry {
  kind: "adamw" | "sgd";
  modelHandle: number;
  lr: number;
  beta1: number;
  beta2: number;
  eps: number;
  weightDecay: number;
  maxGradNorm: number;
  adamState?: AdamWState;
}

interface LossEntry {
  value: number;
  modelHandle?: number;
  targetIds?: number[];
}

export class OshpytNativeBridge {
  readonly ai: OshpytAIBridge;
  private nextHandle = 1;
  private readonly tensors = new Map<number, Tensor>();
  private readonly models = new Map<number, LoadedModelEntry>();
  private readonly tokenizers = new Map<number, Tokenizer>();
  private readonly loaders = new Map<number, DataLoaderEntry>();
  private readonly optimizers = new Map<number, OptimizerEntry>();
  private readonly losses = new Map<number, LossEntry>();
  private readonly logitToModel = new Map<number, number>();

  constructor(rootDir = process.cwd()) {
    this.ai = new OshpytAIBridge({ rootDir });
  }

  private async getTensorClass() {
    const mod = await import("../../rnn_dev/OshpytTensor");
    return mod.Tensor;
  }

  private async getTransformerModule() {
    return import("../../rnn_dev/transformer_lm");
  }

  private async getTokenizerModule() {
    return import("../../rnn_dev/New_tokenizer");
  }

  private async getDatasetModule() {
    return import("../../rnn_dev/New_dataset");
  }

  private resolveTensorHandle(ref: number | OpaqueValue): number {
    if (typeof ref === "number") return ref;
    if (isOpaqueValue(ref) && ref.__oshpytType === "Tensor") return ref.handle;
    throw new Error("Expected a Tensor handle.");
  }

  private resolveModelHandle(ref: number | OpaqueValue): number {
    if (typeof ref === "number") return ref;
    if (isOpaqueValue(ref) && ref.__oshpytType === "Model") return ref.handle;
    throw new Error("Expected a Model handle.");
  }

  private resolveTokenizerHandle(ref: number | OpaqueValue): number {
    if (typeof ref === "number") return ref;
    if (isOpaqueValue(ref) && ref.__oshpytType === "Tokenizer") return ref.handle;
    throw new Error("Expected a Tokenizer handle.");
  }

  private getTensor(ref: number | OpaqueValue): Tensor {
    const handle = this.resolveTensorHandle(ref);
    const tensor = this.tensors.get(handle);
    if (!tensor) {
      throw new Error(`Invalid or destroyed Tensor handle: ${handle}.`);
    }
    return tensor;
  }

  private getModelEntry(ref: number | OpaqueValue): LoadedModelEntry {
    const handle = this.resolveModelHandle(ref);
    const entry = this.models.get(handle);
    if (!entry) {
      throw new Error(`Invalid or destroyed Model handle: ${handle}.`);
    }
    return entry;
  }

  private getTokenizer(ref: number | OpaqueValue): Tokenizer {
    const handle = this.resolveTokenizerHandle(ref);
    const tok = this.tokenizers.get(handle);
    if (!tok) {
      throw new Error(`Invalid or destroyed Tokenizer handle: ${handle}.`);
    }
    return tok;
  }

  private wrapTensor(tensor: Tensor): OpaqueValue {
    const id = this.nextHandle++;
    this.tensors.set(id, tensor);
    return {
      __oshpytType: "Tensor",
      handle: id,
      shape: [tensor.rows, tensor.cols],
    };
  }

  // --- Flat Tensor Built-ins (returning numeric handle IDs for backwards compatibility) ---

  async tensorAllocate(rows: number, cols: number): Promise<number> {
    const TensorCls = await this.getTensorClass();
    const tensor = TensorCls.allocate(rows, cols);
    const id = this.nextHandle++;
    this.tensors.set(id, tensor);
    return id;
  }

  async tensorFromList(
    values: number[],
    rows: number,
    cols: number
  ): Promise<number> {
    const TensorCls = await this.getTensorClass();
    const tensor = TensorCls.fromArray(new Float32Array(values), rows, cols);
    const id = this.nextHandle++;
    this.tensors.set(id, tensor);
    return id;
  }

  tensorToList(ref: number | OpaqueValue): number[] {
    const tensor = this.getTensor(ref);
    return Array.from(tensor.download());
  }

  async tensorMatmul(
    aRef: number | OpaqueValue,
    bRef: number | OpaqueValue
  ): Promise<number> {
    const a = this.getTensor(aRef);
    const b = this.getTensor(bRef);
    const TensorCls = await this.getTensorClass();
    const result = TensorCls.allocate(a.rows, b.cols);
    a.matmulTo(b, result);
    const id = this.nextHandle++;
    this.tensors.set(id, result);
    return id;
  }

  tensorAdd(aRef: number | OpaqueValue, bRef: number | OpaqueValue): number {
    const a = this.getTensor(aRef);
    const b = this.getTensor(bRef);
    a.addInPlace(b);
    return this.resolveTensorHandle(aRef);
  }

  tensorSub(aRef: number | OpaqueValue, bRef: number | OpaqueValue): number {
    const a = this.getTensor(aRef);
    const b = this.getTensor(bRef);
    a.subInPlace(b);
    return this.resolveTensorHandle(aRef);
  }

  tensorMul(aRef: number | OpaqueValue, bRef: number | OpaqueValue): number {
    const a = this.getTensor(aRef);
    const b = this.getTensor(bRef);
    a.mulInPlace(b);
    return this.resolveTensorHandle(aRef);
  }

  tensorScale(ref: number | OpaqueValue, factor: number): number {
    const t = this.getTensor(ref);
    t.scaleInPlace(factor);
    return this.resolveTensorHandle(ref);
  }

  tensorRelu(ref: number | OpaqueValue): number {
    const t = this.getTensor(ref);
    t.relu();
    return this.resolveTensorHandle(ref);
  }

  tensorGelu(ref: number | OpaqueValue): number {
    const t = this.getTensor(ref);
    t.gelu();
    return this.resolveTensorHandle(ref);
  }

  tensorSoftmax(ref: number | OpaqueValue): number {
    const t = this.getTensor(ref);
    t.rowSoftmax();
    return this.resolveTensorHandle(ref);
  }

  tensorDestroy(ref: number | OpaqueValue): boolean {
    const handle = this.resolveTensorHandle(ref);
    const tensor = this.tensors.get(handle);
    if (!tensor) {
      return false;
    }
    tensor.destroy();
    this.tensors.delete(handle);
    this.logitToModel.delete(handle);
    return true;
  }

  // --- v3.1 Tagged Tensor Operations ---

  async v31TensorFromNested(nested: unknown): Promise<OpaqueValue> {
    const { flat, rows, cols } = this.flattenRectangular(nested);
    const TensorCls = await this.getTensorClass();
    return this.wrapTensor(TensorCls.fromArray(new Float32Array(flat), rows, cols));
  }

  private flattenRectangular(nested: unknown): {
    flat: number[];
    rows: number;
    cols: number;
  } {
    if (!Array.isArray(nested) || nested.length === 0) {
      throw new Error("Tensor literal must be a non-empty list of numbers.");
    }

    if (typeof nested[0] === "number") {
      const flat: number[] = [];
      for (const el of nested) {
        if (typeof el !== "number" || !Number.isFinite(el)) {
          throw new Error("Tensor literal elements must be finite numbers.");
        }
        flat.push(el);
      }
      return { flat, rows: 1, cols: flat.length };
    }

    if (Array.isArray(nested[0])) {
      const rows = nested.length;
      const cols = nested[0].length;
      if (cols === 0) {
        throw new Error("Tensor literal rows must not be empty.");
      }

      const flat: number[] = [];
      for (let r = 0; r < rows; r++) {
        const row = nested[r];
        if (!Array.isArray(row) || row.length !== cols) {
          throw new Error(
            `Tensor literal is ragged: row 0 has width ${cols}; row ${r} has width ${
              Array.isArray(row) ? row.length : 1
            }.`
          );
        }
        for (let c = 0; c < cols; c++) {
          const val = row[c];
          if (typeof val !== "number" || !Number.isFinite(val)) {
            throw new Error("Tensor literal elements must be finite numbers.");
          }
          flat.push(val);
        }
      }
      return { flat, rows, cols };
    }

    throw new Error("Unsupported Tensor literal nesting.");
  }

  private parseShape2D(shape: unknown): [number, number] {
    if (!Array.isArray(shape) || shape.length === 0 || shape.length > 2) {
      throw new Error("Shape must be a 1D or 2D list of positive integers.");
    }
    if (shape.length === 1) {
      return [1, Number(shape[0])];
    }
    return [Number(shape[0]), Number(shape[1])];
  }

  async v31TensorZeros(shape: unknown): Promise<OpaqueValue> {
    const [rows, cols] = this.parseShape2D(shape);
    const TensorCls = await this.getTensorClass();
    return this.wrapTensor(TensorCls.allocate(rows, cols));
  }

  async v31TensorOnes(shape: unknown): Promise<OpaqueValue> {
    const [rows, cols] = this.parseShape2D(shape);
    const TensorCls = await this.getTensorClass();
    const data = new Float32Array(rows * cols).fill(1.0);
    return this.wrapTensor(TensorCls.fromArray(data, rows, cols));
  }

  async v31TensorRandomNormal(
    shape: unknown,
    mean = 0,
    std = 0.02
  ): Promise<OpaqueValue> {
    const [rows, cols] = this.parseShape2D(shape);
    const TensorCls = await this.getTensorClass();
    const data = new Float32Array(rows * cols);
    for (let i = 0; i < data.length; i += 2) {
      const u1 = Math.max(1e-7, Math.random());
      const u2 = Math.random();
      const z0 = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      const z1 = Math.sqrt(-2 * Math.log(u1)) * Math.sin(2 * Math.PI * u2);
      data[i] = mean + std * z0;
      if (i + 1 < data.length) {
        data[i + 1] = mean + std * z1;
      }
    }
    return this.wrapTensor(TensorCls.fromArray(data, rows, cols));
  }

  v31TensorShape(ref: number | OpaqueValue): number[] {
    const t = this.getTensor(ref);
    return [t.rows, t.cols];
  }

  v31TensorItem(ref: number | OpaqueValue): number {
    if (isOpaqueValue(ref) && ref.__oshpytType === "Loss") {
      const entry = this.losses.get(ref.handle);
      if (!entry) throw new Error("Invalid Loss handle.");
      return entry.value;
    }
    const t = this.getTensor(ref);
    if (t.size !== 1) {
      throw new Error(`Tensor.Item requires single-element tensor, got ${t.rows}x${t.cols}.`);
    }
    return t.download()[0];
  }

  async v31TensorBinary(
    op: "add" | "sub" | "mul",
    aRef: number | OpaqueValue,
    bRef: number | OpaqueValue
  ): Promise<OpaqueValue> {
    const a = this.getTensor(aRef);
    const b = this.getTensor(bRef);
    const TensorCls = await this.getTensorClass();

    if (a.rows === b.rows && a.cols === b.cols) {
      const out = TensorCls.allocate(a.rows, a.cols);
      out.copyFrom(a);
      if (op === "add") out.addInPlace(b);
      else if (op === "sub") out.subInPlace(b);
      else out.mulInPlace(b);
      return this.wrapTensor(out);
    }

    // Broadcast [rows, cols] with [1, cols], [rows, 1], or [1, 1]
    const outRows = Math.max(a.rows, b.rows);
    const outCols = Math.max(a.cols, b.cols);
    const validRows = a.rows === b.rows || a.rows === 1 || b.rows === 1;
    const validCols = a.cols === b.cols || a.cols === 1 || b.cols === 1;
    if (!validRows || !validCols) {
      throw new Error(
        `Broadcast mismatch: [${a.rows}, ${a.cols}] vs [${b.rows}, ${b.cols}].`
      );
    }

    const aData = a.download();
    const bData = b.download();
    const outData = new Float32Array(outRows * outCols);

    for (let r = 0; r < outRows; r++) {
      const ar = a.rows === 1 ? 0 : r;
      const br = b.rows === 1 ? 0 : r;
      for (let c = 0; c < outCols; c++) {
        const ac = a.cols === 1 ? 0 : c;
        const bc = b.cols === 1 ? 0 : c;
        const av = aData[ar * a.cols + ac];
        const bv = bData[br * b.cols + bc];
        outData[r * outCols + c] =
          op === "add" ? av + bv : op === "sub" ? av - bv : av * bv;
      }
    }

    return this.wrapTensor(TensorCls.fromArray(outData, outRows, outCols));
  }

  async v31TensorScale(
    ref: number | OpaqueValue,
    scalar: number
  ): Promise<OpaqueValue> {
    const t = this.getTensor(ref);
    const TensorCls = await this.getTensorClass();
    const out = TensorCls.allocate(t.rows, t.cols);
    out.copyFrom(t);
    out.scaleInPlace(scalar);
    return this.wrapTensor(out);
  }

  async v31TensorMatmul(
    aRef: number | OpaqueValue,
    bRef: number | OpaqueValue
  ): Promise<OpaqueValue> {
    const a = this.getTensor(aRef);
    const b = this.getTensor(bRef);
    const TensorCls = await this.getTensorClass();
    const out = TensorCls.allocate(a.rows, b.cols);
    a.matmulTo(b, out);
    return this.wrapTensor(out);
  }

  async v31TensorTranspose(ref: number | OpaqueValue): Promise<OpaqueValue> {
    const t = this.getTensor(ref);
    const TensorCls = await this.getTensorClass();
    const out = TensorCls.allocate(t.cols, t.rows);
    t.transposeTo(out);
    return this.wrapTensor(out);
  }

  async v31TensorReshape(
    ref: number | OpaqueValue,
    shape: unknown
  ): Promise<OpaqueValue> {
    const t = this.getTensor(ref);
    const [rows, cols] = this.parseShape2D(shape);
    if (rows * cols !== t.size) {
      throw new Error(
        `Cannot reshape ${t.rows}x${t.cols} (${t.size}) to ${rows}x${cols}.`
      );
    }
    const TensorCls = await this.getTensorClass();
    return this.wrapTensor(TensorCls.fromArray(t.download(), rows, cols));
  }

  async v31TensorUnary(
    op: "relu" | "gelu" | "rowSoftmax",
    ref: number | OpaqueValue
  ): Promise<OpaqueValue> {
    const t = this.getTensor(ref);
    const TensorCls = await this.getTensorClass();
    const out = TensorCls.allocate(t.rows, t.cols);
    out.copyFrom(t);
    if (op === "relu") out.relu();
    else if (op === "gelu") out.gelu();
    else out.rowSoftmax();
    return this.wrapTensor(out);
  }

  async v31TensorReduce(
    op: "sum" | "mean",
    ref: number | OpaqueValue
  ): Promise<OpaqueValue> {
    const t = this.getTensor(ref);
    const data = t.download();
    let total = 0;
    for (let i = 0; i < data.length; i++) total += data[i];
    const val = op === "mean" ? total / data.length : total;
    const TensorCls = await this.getTensorClass();
    return this.wrapTensor(TensorCls.fromArray(new Float32Array([val]), 1, 1));
  }

  v31TensorArgMax(ref: number | OpaqueValue): number {
    const t = this.getTensor(ref);
    const data = t.download();
    let bestIdx = 0;
    let bestVal = data[0];
    for (let i = 1; i < data.length; i++) {
      if (data[i] > bestVal) {
        bestVal = data[i];
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  async v31TensorLastRow(ref: number | OpaqueValue): Promise<OpaqueValue> {
    const t = this.getTensor(ref);
    const data = t.download();
    const start = (t.rows - 1) * t.cols;
    const row = data.slice(start, start + t.cols);
    const TensorCls = await this.getTensorClass();
    return this.wrapTensor(TensorCls.fromArray(row, 1, t.cols));
  }

  async v31TensorCausalMask(length: number): Promise<OpaqueValue> {
    const TensorCls = await this.getTensorClass();
    const out = TensorCls.allocate(length, length);
    out.applyCausalMask();
    return this.wrapTensor(out);
  }

  async v31TensorSubscript(
    ref: OpaqueValue,
    subscripts: Array<{
      kind: "Index" | "Slice";
      index?: number;
      start?: number;
      stop?: number;
      stride?: number;
    }>
  ): Promise<number | OpaqueValue> {
    const t = this.getTensor(ref);
    const data = t.download();

    const expandRange = (
      dimLen: number,
      sub: {
        kind: "Index" | "Slice";
        index?: number;
        start?: number;
        stop?: number;
        stride?: number;
      }
    ): { indices: number[]; collapsed: boolean } => {
      if (sub.kind === "Index") {
        const idx = sub.index ?? 0;
        if (!Number.isInteger(idx) || idx < 0 || idx >= dimLen) {
          throw new Error(`Tensor index ${idx} out of bounds for dim ${dimLen}.`);
        }
        return { indices: [idx], collapsed: true };
      }

      const stride = sub.stride ?? 1;
      if (!Number.isInteger(stride) || stride <= 0) {
        throw new Error(`Tensor slice stride must be a positive integer, got ${stride}.`);
      }
      const start = Math.max(0, Math.min(dimLen, sub.start ?? 0));
      const stop = Math.max(0, Math.min(dimLen, sub.stop ?? dimLen));
      const indices: number[] = [];
      for (let i = start; i < stop; i += stride) {
        indices.push(i);
      }
      return { indices, collapsed: false };
    };

    const TensorCls = await this.getTensorClass();

    if (subscripts.length === 1 && t.rows === 1) {
      const colSel = expandRange(t.cols, subscripts[0]);
      if (colSel.collapsed) {
        return data[colSel.indices[0]];
      }
      const sliced = new Float32Array(colSel.indices.map((c) => data[c]));
      return this.wrapTensor(TensorCls.fromArray(sliced, 1, Math.max(1, sliced.length)));
    }

    const rowSel = expandRange(t.rows, subscripts[0]);
    const colSel =
      subscripts.length > 1
        ? expandRange(t.cols, subscripts[1])
        : { indices: Array.from({ length: t.cols }, (_, i) => i), collapsed: false };

    if (rowSel.collapsed && colSel.collapsed) {
      return data[rowSel.indices[0] * t.cols + colSel.indices[0]];
    }

    const outData = new Float32Array(rowSel.indices.length * colSel.indices.length);
    let ptr = 0;
    for (const r of rowSel.indices) {
      for (const c of colSel.indices) {
        outData[ptr++] = data[r * t.cols + c];
      }
    }

    const outRows = rowSel.collapsed ? 1 : rowSel.indices.length;
    const outCols = colSel.collapsed ? 1 : colSel.indices.length;
    return this.wrapTensor(TensorCls.fromArray(outData, outRows, outCols));
  }

  async v31TopKSample(
    logitsRef: number | OpaqueValue,
    temperature = 0.8,
    topK = 40
  ): Promise<number> {
    const t = this.getTensor(logitsRef);
    const { topKSample } = await this.getTransformerModule();
    const data = t.download();
    const lastRow = t.rows > 1 ? data.slice((t.rows - 1) * t.cols) : data;
    return topKSample(lastRow, temperature, topK);
  }

  // --- Tokenizer v3.1 API ---

  async v31TokenizerBPETrain(
    corpusPath: string,
    vocabSize = 512
  ): Promise<OpaqueValue> {
    const { bpeTrain } = await this.getTokenizerModule();
    const tok = bpeTrain(path.resolve(corpusPath), vocabSize);
    const id = this.nextHandle++;
    this.tokenizers.set(id, tok);
    return {
      __oshpytType: "Tokenizer",
      handle: id,
      meta: { vocabSize: tok.vocabSize, mode: tok.mode },
    };
  }

  async v31TokenizerLoad(dir: string): Promise<OpaqueValue> {
    const { loadTokenizer } = await this.getTokenizerModule();
    const tok = loadTokenizer(path.resolve(dir));
    const id = this.nextHandle++;
    this.tokenizers.set(id, tok);
    return {
      __oshpytType: "Tokenizer",
      handle: id,
      meta: { vocabSize: tok.vocabSize, mode: tok.mode },
    };
  }

  async v31TokenizerSave(tokRef: number | OpaqueValue, dir: string): Promise<boolean> {
    const tok = this.getTokenizer(tokRef);
    const { saveTokenizer } = await this.getTokenizerModule();
    saveTokenizer(tok, path.resolve(dir));
    return true;
  }

  async v31TokenizerEncode(
    tokRef: number | OpaqueValue,
    text: string,
    addEos = false
  ): Promise<number[]> {
    const tok = this.getTokenizer(tokRef);
    const { encodeText } = await this.getTokenizerModule();
    return encodeText(tok, text, addEos);
  }

  async v31TokenizerDecode(
    tokRef: number | OpaqueValue,
    ids: number[]
  ): Promise<string> {
    const tok = this.getTokenizer(tokRef);
    const { decodeTokens } = await this.getTokenizerModule();
    return decodeTokens(tok, ids);
  }

  v31TokenizerSpecialId(
    tokRef: number | OpaqueValue,
    which: "eos" | "pad" | "unk" | "bos" | "vocabSize"
  ): number {
    const tok = this.getTokenizer(tokRef);
    if (which === "eos") return tok.eosId;
    if (which === "pad") return tok.padId;
    if (which === "unk") return tok.unkId;
    if (which === "bos") return tok.bosId;
    return tok.vocabSize;
  }

  // --- DataLoader v3.1 API ---

  v31DataLoaderCausalLM(
    tokensInput: number[] | OpaqueValue,
    batchSize: number,
    seqLen: number,
    shuffle = false
  ): OpaqueValue {
    const tokens = Array.isArray(tokensInput)
      ? tokensInput.map((x) => Math.floor(Number(x)))
      : Array.from(this.getTensor(tokensInput).download()).map((x) => Math.floor(x));

    const windows: Array<{ inputs: number[]; targets: number[] }> = [];
    const stride = Math.max(1, Math.floor(seqLen / 2));

    for (let start = 0; start + seqLen + 1 <= tokens.length; start += stride) {
      windows.push({
        inputs: tokens.slice(start, start + seqLen),
        targets: tokens.slice(start + 1, start + seqLen + 1),
      });
    }

    if (windows.length === 0 && tokens.length >= 2) {
      windows.push({
        inputs: tokens.slice(0, tokens.length - 1),
        targets: tokens.slice(1),
      });
    }

    const id = this.nextHandle++;
    this.loaders.set(id, {
      tokens,
      batchSize: Math.max(1, batchSize),
      seqLen,
      shuffle,
      windows,
      position: 0,
    });

    return {
      __oshpytType: "DataLoader",
      handle: id,
      meta: { count: windows.length },
    };
  }

  v31DataLoaderReset(loaderRef: OpaqueValue): boolean {
    const entry = this.loaders.get(loaderRef.handle);
    if (!entry) throw new Error("Invalid DataLoader handle.");
    entry.position = 0;
    if (entry.shuffle && entry.windows.length > 1) {
      for (let i = entry.windows.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [entry.windows[i], entry.windows[j]] = [entry.windows[j], entry.windows[i]];
      }
    }
    return true;
  }

  v31DataLoaderHasNext(loaderRef: OpaqueValue): boolean {
    const entry = this.loaders.get(loaderRef.handle);
    if (!entry) throw new Error("Invalid DataLoader handle.");
    return entry.position < entry.windows.length;
  }

  v31DataLoaderNext(loaderRef: OpaqueValue): OpaqueValue {
    const entry = this.loaders.get(loaderRef.handle);
    if (!entry) throw new Error("Invalid DataLoader handle.");
    if (entry.position >= entry.windows.length) {
      throw new Error("DataLoader exhausted.");
    }
    const win = entry.windows[entry.position++];
    return {
      __oshpytType: "Batch",
      handle: this.nextHandle++,
      meta: {
        inputs: win.inputs,
        targets: win.targets,
      },
    };
  }

  // --- Transformer / Loss / Grad / Optimizer v3.1 API ---

  async v31TransformerCausalLM(cfgDict: Record<string, unknown>): Promise<OpaqueValue> {
    const { TransformerLM: TransformerCls } = await this.getTransformerModule();
    const config: TransformerConfig = {
      vocabSize: Number(cfgDict.vocab_size ?? cfgDict.vocabSize ?? 512),
      contextLength: Number(cfgDict.context_length ?? cfgDict.contextLength ?? 64),
      embeddingWidth: Number(cfgDict.embedding_width ?? cfgDict.embeddingWidth ?? 64),
      attentionHeads: Number(cfgDict.attention_heads ?? cfgDict.attentionHeads ?? 4),
      layerCount: Number(cfgDict.layer_count ?? cfgDict.layerCount ?? 2),
      feedForwardWidth: Number(
        cfgDict.feed_forward_width ?? cfgDict.feedForwardWidth ?? 256
      ),
      dropout: Number(cfgDict.dropout ?? 0),
      activation: ((cfgDict.activation as FFNActivation | undefined) ?? "gelu"),
    };

    const model = new TransformerCls(config, "engine");
    const id = this.nextHandle++;
    this.models.set(id, { model });

    return {
      __oshpytType: "Model",
      handle: id,
      meta: { vocabSize: config.vocabSize, contextLength: config.contextLength },
    };
  }

  async v31TransformerForward(
    modelRef: number | OpaqueValue,
    inputIdsOrTensor: number[] | OpaqueValue
  ): Promise<OpaqueValue> {
    const modelHandle = this.resolveModelHandle(modelRef);
    const entry = this.getModelEntry(modelHandle);
    const TensorCls = await this.getTensorClass();

    const ids = Array.isArray(inputIdsOrTensor)
      ? inputIdsOrTensor
      : Array.from(this.getTensor(inputIdsOrTensor).download());

    entry.lastInputIds = ids;

    const inputTensor = TensorCls.fromArray(new Float32Array(ids), ids.length, 1);
    const { hidden, logits } = entry.model.forward(inputTensor, true);
    inputTensor.destroy();
    hidden.destroy();

    if (!logits) {
      throw new Error("Transformer forward did not return logits.");
    }

    const wrapped = this.wrapTensor(logits);
    this.logitToModel.set(wrapped.handle, modelHandle);
    return wrapped;
  }

  v31LossCrossEntropy(
    logitsRef: OpaqueValue,
    targetIdsInput: number[] | OpaqueValue
  ): OpaqueValue {
    const logits = this.getTensor(logitsRef);
    const targets = Array.isArray(targetIdsInput)
      ? targetIdsInput
      : Array.from(this.getTensor(targetIdsInput).download());

    const data = logits.download();
    const seqLen = Math.min(logits.rows, targets.length);
    const vocab = logits.cols;
    let loss = 0;

    for (let t = 0; t < seqLen; t++) {
      const rowStart = t * vocab;
      const targetId = Math.max(0, Math.min(Math.floor(targets[t]), vocab - 1));
      let maxVal = data[rowStart];
      for (let v = 1; v < vocab; v++) {
        if (data[rowStart + v] > maxVal) maxVal = data[rowStart + v];
      }
      let sumExp = 0;
      for (let v = 0; v < vocab; v++) {
        sumExp += Math.exp(data[rowStart + v] - maxVal);
      }
      const prob = Math.exp(data[rowStart + targetId] - maxVal) / sumExp;
      loss -= Math.log(Math.max(prob, 1e-9));
    }

    loss /= Math.max(1, seqLen);

    const id = this.nextHandle++;
    const modelHandle = this.logitToModel.get(logitsRef.handle);
    this.losses.set(id, { value: loss, modelHandle, targetIds: targets });

    return {
      __oshpytType: "Loss",
      handle: id,
      meta: { value: loss },
    };
  }

  async v31GradBackward(lossRef: OpaqueValue): Promise<boolean> {
    const lossEntry = this.losses.get(lossRef.handle);
    if (!lossEntry || lossEntry.modelHandle === undefined || !lossEntry.targetIds) {
      throw new Error("Loss is not linked to a Transformer forward pass.");
    }
    const modelEntry = this.getModelEntry(lossEntry.modelHandle);
    if (!modelEntry.lastInputIds) {
      throw new Error("No cached input IDs for backward pass.");
    }

    const TensorCls = await this.getTensorClass();
    const inputTensor = TensorCls.fromArray(
      new Float32Array(modelEntry.lastInputIds),
      modelEntry.lastInputIds.length,
      1
    );
    const targetTensor = TensorCls.fromArray(
      new Float32Array(lossEntry.targetIds),
      lossEntry.targetIds.length,
      1
    );

    if (modelEntry.pendingGrads) {
      modelEntry.model.destroyGradients(modelEntry.pendingGrads);
    }

    const { grads } = modelEntry.model.computeLossAndGradients(
      inputTensor,
      targetTensor
    );
    modelEntry.pendingGrads = grads;

    inputTensor.destroy();
    targetTensor.destroy();
    return true;
  }

  async v31OptimizerCreate(
    kind: "adamw" | "sgd",
    modelRef: OpaqueValue,
    lr: number,
    beta1 = 0.9,
    beta2 = 0.999,
    eps = 1e-8,
    weightDecay = 0.01
  ): Promise<OpaqueValue> {
    const modelHandle = this.resolveModelHandle(modelRef);
    this.getModelEntry(modelHandle);
    const { TransformerLM: TransformerCls } = await this.getTransformerModule();

    const id = this.nextHandle++;
    this.optimizers.set(id, {
      kind,
      modelHandle,
      lr,
      beta1,
      beta2,
      eps,
      weightDecay,
      maxGradNorm: 1.0,
      adamState: kind === "adamw" ? TransformerCls.createAdamWState() : undefined,
    });

    return {
      __oshpytType: "Optimizer",
      handle: id,
      meta: { kind, lr },
    };
  }

  v31OptimizerZeroGrad(optRef: OpaqueValue): boolean {
    const opt = this.optimizers.get(optRef.handle);
    if (!opt) throw new Error("Invalid Optimizer handle.");
    const modelEntry = this.getModelEntry(opt.modelHandle);
    if (modelEntry.pendingGrads) {
      modelEntry.model.destroyGradients(modelEntry.pendingGrads);
      modelEntry.pendingGrads = undefined;
    }
    return true;
  }

  v31OptimizerStep(optRef: OpaqueValue): boolean {
    const opt = this.optimizers.get(optRef.handle);
    if (!opt) throw new Error("Invalid Optimizer handle.");
    const modelEntry = this.getModelEntry(opt.modelHandle);
    if (!modelEntry.pendingGrads) {
      return false;
    }

    if (opt.kind === "adamw" && opt.adamState) {
      modelEntry.model.applyAdamW(modelEntry.pendingGrads, opt.adamState, opt.lr, {
        beta1: opt.beta1,
        beta2: opt.beta2,
        eps: opt.eps,
        weightDecay: opt.weightDecay,
        maxGradNorm: opt.maxGradNorm,
      });
    } else {
      modelEntry.model.applyGradients(modelEntry.pendingGrads, opt.lr);
    }

    modelEntry.model.destroyGradients(modelEntry.pendingGrads);
    modelEntry.pendingGrads = undefined;
    return true;
  }

  v31ClipGlobalNorm(modelRef: OpaqueValue, maxNorm: number): boolean {
    const modelHandle = this.resolveModelHandle(modelRef);
    for (const opt of this.optimizers.values()) {
      if (opt.modelHandle === modelHandle) {
        opt.maxGradNorm = maxNorm;
      }
    }
    return true;
  }

  async v31TransformerLoad(dir: string): Promise<OpaqueValue> {
    const resolvedDir = path.resolve(dir);
    const { TransformerLM: TransformerCls } = await this.getTransformerModule();
    const model = TransformerCls.loadCheckpoint(resolvedDir);
    const id = this.nextHandle++;
    this.models.set(id, { model });
    return {
      __oshpytType: "Model",
      handle: id,
      meta: {
        vocabSize: model.config.vocabSize,
        contextLength: model.config.contextLength,
      },
    };
  }

  v31TransformerSave(modelRef: number | OpaqueValue, dir: string): boolean {
    const entry = this.getModelEntry(modelRef);
    entry.model.saveCheckpoint(path.resolve(dir));
    return true;
  }

  v31TransformerContextLength(modelRef: number | OpaqueValue): number {
    return this.getModelEntry(modelRef).model.config.contextLength;
  }

  // --- Flat LLM Built-ins (for existing scripts & tests) ---

  async loadModel(modelDir: string): Promise<number> {
    const resolvedDir = path.resolve(modelDir);
    const { TransformerLM: TransformerCls } = await this.getTransformerModule();
    const { loadTokenizer } = await this.getTokenizerModule();

    const tokenizer = loadTokenizer(path.join(resolvedDir, "tokenizer"));
    const model = TransformerCls.loadCheckpoint(resolvedDir);

    const id = this.nextHandle++;
    this.models.set(id, { model, tokenizer });
    return id;
  }

  async trainModel(
    corpusPath: string,
    modelDir: string,
    epochs: number,
    learningRate: number
  ): Promise<number> {
    const { runTransformerTraining } = await import("../../rnn_dev/trainer_core");
    const result = await runTransformerTraining({
      corpusPath: path.resolve(corpusPath),
      modelDir: path.resolve(modelDir),
      epochs,
      learningRate,
    });
    result.model.destroy();
    return result.finalTrainLoss;
  }

  async generateText(
    handleRef: number | OpaqueValue,
    prompt: string,
    maxTokens: number,
    temperature: number,
    topK = 10
  ): Promise<string> {
    const entry = this.getModelEntry(handleRef);
    if (!entry.tokenizer) {
      throw new Error("Model has no attached tokenizer; use Tokenizer.Decode for raw Transformer handles.");
    }
    const { generateTextWithModel } = await this.getTransformerModule();
    return generateTextWithModel(
      entry.model,
      entry.tokenizer,
      prompt,
      maxTokens,
      temperature,
      topK
    );
  }

  async tokenizeText(
    handleRef: number | OpaqueValue,
    text: string
  ): Promise<number[]> {
    const entry = this.getModelEntry(handleRef);
    if (!entry.tokenizer) {
      throw new Error("Model has no attached tokenizer.");
    }
    const { encodePrompt } = await this.getTokenizerModule();
    return encodePrompt(entry.tokenizer, text);
  }

  async decodeTokensForModel(
    handleRef: number | OpaqueValue,
    ids: number[]
  ): Promise<string> {
    const entry = this.getModelEntry(handleRef);
    if (!entry.tokenizer) {
      throw new Error("Model has no attached tokenizer.");
    }
    const { decodeTokens } = await this.getTokenizerModule();
    return decodeTokens(entry.tokenizer, ids);
  }

  modelInfo(handleRef: number | OpaqueValue): Record<string, number | string> {
    const { model } = this.getModelEntry(handleRef);
    return {
      vocabSize: model.config.vocabSize,
      contextLength: model.config.contextLength,
      embeddingWidth: model.config.embeddingWidth,
      attentionHeads: model.config.attentionHeads,
      layerCount: model.config.layerCount,
      feedForwardWidth: model.config.feedForwardWidth,
      activation: model.config.activation ?? "gelu",
    };
  }

  destroyModel(handleRef: number | OpaqueValue): boolean {
    const handle = this.resolveModelHandle(handleRef);
    const entry = this.models.get(handle);
    if (!entry) {
      return false;
    }
    if (entry.pendingGrads) {
      entry.model.destroyGradients(entry.pendingGrads);
    }
    entry.model.destroy();
    this.models.delete(handle);
    return true;
  }

  // --- IO helpers for ml.io ---

  ioMakeDir(dirPath: string): boolean {
    fs.mkdirSync(path.resolve(dirPath), { recursive: true });
    return true;
  }

  ioRemove(targetPath: string): boolean {
    const resolved = path.resolve(targetPath);
    if (fs.existsSync(resolved)) {
      fs.rmSync(resolved, { recursive: true, force: true });
      return true;
    }
    return false;
  }
}
