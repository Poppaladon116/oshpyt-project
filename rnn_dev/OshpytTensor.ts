import koffi from "koffi";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";

const nativeNames =
  process.platform === "win32"
    ? ["oshpyt_engine_cuda.dll", "oshpyt_engine_v3_avx2.dll", "oshpyt_engine_avx2.dll", "oshpyt_engine.dll"]
    : process.platform === "darwin"
      ? ["liboshpyt_engine_cuda.dylib", "liboshpyt_engine_avx2.dylib", "liboshpyt_engine.dylib"]
      : ["liboshpyt_engine_cuda.so", "liboshpyt_engine_avx2.so", "liboshpyt_engine.so"];

const candidateLibraryPaths = nativeNames.flatMap((name) => [
  fileURLToPath(new URL(`../${name}`, import.meta.url)),
  fileURLToPath(new URL(`../../${name}`, import.meta.url)),
]);
const nativeLibraryPath =
  candidateLibraryPaths.find((p) => existsSync(p)) ?? candidateLibraryPaths[0];

const lib = koffi.load(nativeLibraryPath);

const oshpyt_init = lib.func(
  "void oshpyt_init()"
);

const oshpyt_zero = lib.func(
  "void oshpyt_zero(float *data, int size)"
);

const oshpyt_set_point = lib.func(
  "void oshpyt_set_point(float *data, int size, int index, float value)"
);

const oshpyt_malloc = lib.func(
  "float *oshpyt_malloc(int total_elements)"
);

const oshpyt_upload = lib.func(
  "void oshpyt_upload(float *host_ptr, float *engine_ptr, int size)"
);

const oshpyt_download = lib.func(
  "void oshpyt_download(void *engine_ptr, float *host_ptr, int size)"
);

const oshpyt_matmul_to = lib.func(
  "void oshpyt_matmul_to(float *A, float *B, float *C, int m, int n, int k)"
);

const oshpyt_grad_input_to = lib.func(
  "void oshpyt_grad_input_to(float *grad_output, float *weights, float *grad_input, int m, int n, int k)"
);

const oshpyt_weight_grad_to = lib.func(
  "void oshpyt_weight_grad_to(float *input, float *grad_output, float *grad_weights, int m, int n, int k)"
);

const launch_sgd = lib.func(
  "void launch_sgd(float *weights, float *gradients, int size, float learning_rate)"
);

const oshpyt_relu = lib.func(
  "void oshpyt_relu(float *data, int size)"
);

const oshpyt_relu_backward = lib.func(
  "void oshpyt_relu_backward(float *activation, float *gradient, int size)"
);

const oshpyt_add = lib.func(
  "void oshpyt_add(float *A, float *B, int size)"
);

const oshpyt_sub = lib.func(
  "void oshpyt_sub(float *A, float *B, int size)"
);

const oshpyt_mul = lib.func(
  "void oshpyt_mul(float *A, float *B, int size)"
);

const oshpyt_gelu = lib.func(
  "void oshpyt_gelu(float *data, int size)"
);

const oshpyt_gelu_backward = lib.func(
  "void oshpyt_gelu_backward(float *pre_activation, float *gradient, int size)"
);

const oshpyt_scale = lib.func(
  "void oshpyt_scale(float *data, int size, float factor)"
);

const oshpyt_copy = lib.func(
  "void oshpyt_copy(float *src, float *dst, int size)"
);

const oshpyt_transpose = lib.func(
  "void oshpyt_transpose(float *src, float *dst, int rows, int cols)"
);

const oshpyt_causal_mask = lib.func(
  "void oshpyt_causal_mask(float *scores, int rows, int cols)"
);

const oshpyt_row_softmax = lib.func(
  "void oshpyt_row_softmax(float *data, int rows, int cols)"
);

const oshpyt_row_softmax_backward = lib.func(
  "void oshpyt_row_softmax_backward(float *probs, float *grad, int rows, int cols)"
);

const oshpyt_softmax = lib.func(
  "void oshpyt_softmax(float *data, int size)"
);

const oshpyt_rmsnorm_forward = lib.func(
  "void oshpyt_rmsnorm_forward(float *x, float *gamma, float *out, float *inv_rms, int rows, int cols, float eps)"
);

const oshpyt_rmsnorm_backward = lib.func(
  "void oshpyt_rmsnorm_backward(float *x, float *gamma, float *inv_rms, float *dy, float *dx, float *dgamma, int rows, int cols)"
);

const oshpyt_slice_cols = lib.func(
  "void oshpyt_slice_cols(float *src, float *dst, int rows, int src_cols, int col_offset, int dst_cols)"
);

const oshpyt_paste_cols = lib.func(
  "void oshpyt_paste_cols(float *src, float *dst, int rows, int src_cols, int dst_cols, int col_offset)"
);

const oshpyt_slice_rows = lib.func(
  "void oshpyt_slice_rows(float *src, float *dst, int src_row_offset, int rows_to_copy, int cols)"
);

const oshpyt_paste_rows = lib.func(
  "void oshpyt_paste_rows(float *src, float *dst, int dst_row_offset, int rows_to_copy, int cols)"
);

const oshpyt_rope_forward = lib.func(
  "void oshpyt_rope_forward(float *data, int rows, int head_dim, int pos_offset, float theta_base)"
);

const oshpyt_rope_backward = lib.func(
  "void oshpyt_rope_backward(float *grad, int rows, int head_dim, int pos_offset, float theta_base)"
);

const oshpyt_is_cuda = lib.func(
  "int oshpyt_is_cuda()"
);

const oshpyt_embed_forward = lib.func(
  "void oshpyt_embed_forward(float *input_ids, float *token_emb, float *pos_emb, float *out, int seq_len, int vocab, int width)"
);

const oshpyt_embed_single_token = lib.func(
  "void oshpyt_embed_single_token(float *token_emb, float *pos_emb, float *out_row, int vocab, int width, int token_id, int pos)"
);

const oshpyt_embed_backward = lib.func(
  "void oshpyt_embed_backward(float *input_ids, float *grad_hidden, float *grad_token_emb, float *grad_pos_emb, int seq_len, int vocab, int width)"
);

const oshpyt_cross_entropy = lib.func(
  "float oshpyt_cross_entropy(float *logits, float *target_ids, float *loss_mask, float *grad_logits, int seq_len, int vocab)"
);

const oshpyt_sum_sq = lib.func(
  "float oshpyt_sum_sq(float *data, int size)"
);

const oshpyt_adamw_step = lib.func(
  "void oshpyt_adamw_step(float *param, float *grad, float *m, float *v, int size, float lr, float beta1, float beta2, float eps, float weight_decay, float grad_scale, float inv_bc1, float inv_bc2)"
);

const oshpyt_free = lib.func(
  "void oshpyt_free(void *ptr)"
);

export class Tensor {
  ptr: unknown;
  rows: number;
  cols: number;
  size: number;

  constructor(ptr: unknown, rows: number, cols: number) {
    if (!ptr) {
      throw new Error(`Tensor allocation failed for ${rows}x${cols}.`);
    }

    if (
      !Number.isInteger(rows) ||
      !Number.isInteger(cols) ||
      rows <= 0 ||
      cols <= 0
    ) {
      throw new Error(`Invalid tensor shape: ${rows}x${cols}.`);
    }

    this.ptr = ptr;
    this.rows = rows;
    this.cols = cols;
    this.size = rows * cols;
  }

  static allocate(rows: number, cols: number): Tensor {
    if (
      !Number.isInteger(rows) ||
      !Number.isInteger(cols) ||
      rows <= 0 ||
      cols <= 0
    ) {
      throw new Error(`Invalid tensor shape: ${rows}x${cols}.`);
    }

    const ptr = oshpyt_malloc(rows * cols);
    return new Tensor(ptr, rows, cols);
  }

  static fromArray(
    data: Float32Array,
    rows: number,
    cols: number
  ): Tensor {
    if (!(data instanceof Float32Array)) {
      throw new TypeError("Tensor source data must be a Float32Array.");
    }

    const expectedSize = rows * cols;

    if (data.length !== expectedSize) {
      throw new Error(
        `Tensor source mismatch: expected ${expectedSize}, got ${data.length}.`
      );
    }

    const tensor = Tensor.allocate(rows, cols);
    tensor.update(data);

    return tensor;
  }

  private assertAlive(): void {
    if (!this.ptr) {
      throw new Error("Tensor has already been destroyed.");
    }
  }

  zero(): void {
    this.assertAlive();
    oshpyt_zero(this.ptr, this.size);
  }

  update(data: Float32Array): void {
    this.assertAlive();

    if (!(data instanceof Float32Array)) {
      throw new TypeError("Tensor upload data must be a Float32Array.");
    }

    if (data.length !== this.size) {
      throw new Error(
        `Tensor upload mismatch: expected ${this.size}, got ${data.length}.`
      );
    }

    oshpyt_upload(data, this.ptr, data.length);
  }

  upload(data: Float32Array): void {
    this.update(data);
  }

  setPoint(index: number, value = 1.0): void {
    this.assertAlive();

    if (!Number.isInteger(index) || index < 0 || index >= this.size) {
      throw new RangeError(
        `Tensor index ${index} is outside 0-${this.size - 1}.`
      );
    }

    if (!Number.isFinite(value)) {
      throw new TypeError(`Tensor value must be finite; received ${value}.`);
    }

    oshpyt_set_point(this.ptr, this.size, index, value);
  }

  addInPlace(other: Tensor): void {
    this.assertAlive();
    other.assertAlive();

    if (this.rows !== other.rows || this.cols !== other.cols) {
      throw new Error(
        `Tensor add mismatch: ${this.rows}x${this.cols} vs ${other.rows}x${other.cols}.`
      );
    }

    oshpyt_add(this.ptr, other.ptr, this.size);
  }

  add(other: Tensor): void {
    this.addInPlace(other);
  }

  subInPlace(other: Tensor): void {
    this.assertAlive();
    other.assertAlive();

    if (this.rows !== other.rows || this.cols !== other.cols) {
      throw new Error(
        `Tensor sub mismatch: ${this.rows}x${this.cols} vs ${other.rows}x${other.cols}.`
      );
    }

    oshpyt_sub(this.ptr, other.ptr, this.size);
  }

  mulInPlace(other: Tensor): void {
    this.assertAlive();
    other.assertAlive();

    if (this.rows !== other.rows || this.cols !== other.cols) {
      throw new Error(
        `Tensor mul mismatch: ${this.rows}x${this.cols} vs ${other.rows}x${other.cols}.`
      );
    }

    oshpyt_mul(this.ptr, other.ptr, this.size);
  }

  scaleInPlace(factor: number): void {
    this.assertAlive();

    if (!Number.isFinite(factor)) {
      throw new TypeError(`Scale factor must be finite; received ${factor}.`);
    }

    oshpyt_scale(this.ptr, this.size, factor);
  }

  copyFrom(source: Tensor): void {
    this.assertAlive();
    source.assertAlive();

    if (this.rows !== source.rows || this.cols !== source.cols) {
      throw new Error(
        `Tensor copy mismatch: ${this.rows}x${this.cols} vs ${source.rows}x${source.cols}.`
      );
    }

    oshpyt_copy(source.ptr, this.ptr, this.size);
  }

  transposeTo(target: Tensor): void {
    this.assertAlive();
    target.assertAlive();

    if (target.rows !== this.cols || target.cols !== this.rows) {
      throw new Error(
        `Transpose mismatch: ${this.rows}x${this.cols} cannot transpose to ${target.rows}x${target.cols}.`
      );
    }

    oshpyt_transpose(this.ptr, target.ptr, this.rows, this.cols);
  }

  applyCausalMask(): void {
    this.assertAlive();
    oshpyt_causal_mask(this.ptr, this.rows, this.cols);
  }

  rowSoftmax(): void {
    this.assertAlive();
    oshpyt_row_softmax(this.ptr, this.rows, this.cols);
  }

  rowSoftmaxBackwardFrom(probs: Tensor): void {
    this.assertAlive();
    probs.assertAlive();

    if (this.rows !== probs.rows || this.cols !== probs.cols) {
      throw new Error(
        `Row-softmax backward mismatch: grad=${this.rows}x${this.cols}, probs=${probs.rows}x${probs.cols}.`
      );
    }

    oshpyt_row_softmax_backward(probs.ptr, this.ptr, this.rows, this.cols);
  }

  matmulTo(weights: Tensor, target: Tensor): void {
    this.assertAlive();
    weights.assertAlive();
    target.assertAlive();

    if (this.cols !== weights.rows) {
      throw new Error(
        `Matmul mismatch: ${this.rows}x${this.cols} cannot multiply ` +
        `${weights.rows}x${weights.cols}.`
      );
    }

    if (
      target.rows !== this.rows ||
      target.cols !== weights.cols
    ) {
      throw new Error(
        `Matmul target mismatch: expected ${this.rows}x${weights.cols}, got ` +
        `${target.rows}x${target.cols}.`
      );
    }

    oshpyt_matmul_to(
      this.ptr,
      weights.ptr,
      target.ptr,
      this.rows,
      weights.cols,
      this.cols
    );
  }

  backwardTo(input: Tensor, gradOutput: Tensor): void {
    this.assertAlive();
    input.assertAlive();
    gradOutput.assertAlive();

    if (
      input.rows !== gradOutput.rows ||
      this.rows !== input.cols ||
      this.cols !== gradOutput.cols
    ) {
      throw new Error(
        `Weight-gradient mismatch: input=${input.rows}x${input.cols}, ` +
        `gradOutput=${gradOutput.rows}x${gradOutput.cols}, ` +
        `gradWeights=${this.rows}x${this.cols}.`
      );
    }

    oshpyt_weight_grad_to(
      input.ptr,
      gradOutput.ptr,
      this.ptr,
      input.rows,
      gradOutput.cols,
      input.cols
    );
  }

  gradInputTo(weights: Tensor, gradOutput: Tensor): void {
    this.assertAlive();
    weights.assertAlive();
    gradOutput.assertAlive();

    if (
      gradOutput.cols !== weights.cols ||
      this.rows !== gradOutput.rows ||
      this.cols !== weights.rows
    ) {
      throw new Error(
        `Input-gradient mismatch: gradOutput=${gradOutput.rows}x${gradOutput.cols}, ` +
        `weights=${weights.rows}x${weights.cols}, ` +
        `gradInput=${this.rows}x${this.cols}.`
      );
    }

    oshpyt_grad_input_to(
      gradOutput.ptr,
      weights.ptr,
      this.ptr,
      gradOutput.rows,
      weights.cols,
      weights.rows
    );
  }

  relu(): void {
    this.assertAlive();
    oshpyt_relu(this.ptr, this.size);
  }

  reluBackwardFrom(activation: Tensor): void {
    this.assertAlive();
    activation.assertAlive();

    if (this.size !== activation.size) {
      throw new Error(
        `Leaky-ReLU backward mismatch: gradient=${this.size}, activation=${activation.size}.`
      );
    }

    oshpyt_relu_backward(activation.ptr, this.ptr, this.size);
  }

  reluBackward(activation: Tensor): void {
    this.reluBackwardFrom(activation);
  }

  gelu(): void {
    this.assertAlive();
    oshpyt_gelu(this.ptr, this.size);
  }

  geluBackwardFrom(preActivation: Tensor): void {
    this.assertAlive();
    preActivation.assertAlive();

    if (this.size !== preActivation.size) {
      throw new Error(
        `GELU backward mismatch: gradient=${this.size}, preActivation=${preActivation.size}.`
      );
    }

    oshpyt_gelu_backward(preActivation.ptr, this.ptr, this.size);
  }

  softmax(): void {
    this.assertAlive();
    oshpyt_softmax(this.ptr, this.size);
  }

  rmsNormTo(gamma: Tensor, output: Tensor, invRms: Tensor, eps = 1e-5): void {
    this.assertAlive();
    gamma.assertAlive();
    output.assertAlive();
    invRms.assertAlive();
    oshpyt_rmsnorm_forward(
      this.ptr,
      gamma.ptr,
      output.ptr,
      invRms.ptr,
      this.rows,
      this.cols,
      eps
    );
  }

  rmsNormBackwardTo(
    gamma: Tensor,
    invRms: Tensor,
    gradOutput: Tensor,
    gradInput: Tensor,
    gradGamma: Tensor
  ): void {
    this.assertAlive();
    gamma.assertAlive();
    invRms.assertAlive();
    gradOutput.assertAlive();
    gradInput.assertAlive();
    gradGamma.assertAlive();
    oshpyt_rmsnorm_backward(
      this.ptr,
      gamma.ptr,
      invRms.ptr,
      gradOutput.ptr,
      gradInput.ptr,
      gradGamma.ptr,
      this.rows,
      this.cols
    );
  }

  sliceColsTo(target: Tensor, colOffset: number): void {
    this.assertAlive();
    target.assertAlive();
    if (this.rows !== target.rows || colOffset < 0 || colOffset + target.cols > this.cols) {
      throw new Error(
        `sliceColsTo mismatch: ${this.rows}x${this.cols} offset=${colOffset} -> ${target.rows}x${target.cols}.`
      );
    }
    oshpyt_slice_cols(this.ptr, target.ptr, this.rows, this.cols, colOffset, target.cols);
  }

  pasteColsFrom(source: Tensor, colOffset: number): void {
    this.assertAlive();
    source.assertAlive();
    if (this.rows !== source.rows || colOffset < 0 || colOffset + source.cols > this.cols) {
      throw new Error(
        `pasteColsFrom mismatch: ${source.rows}x${source.cols} -> ${this.rows}x${this.cols} offset=${colOffset}.`
      );
    }
    oshpyt_paste_cols(source.ptr, this.ptr, this.rows, source.cols, this.cols, colOffset);
  }

  sliceRowsTo(target: Tensor, rowOffset: number): void {
    this.assertAlive();
    target.assertAlive();
    if (this.cols !== target.cols || rowOffset < 0 || rowOffset + target.rows > this.rows) {
      throw new Error(
        `sliceRowsTo mismatch: ${this.rows}x${this.cols} offset=${rowOffset} -> ${target.rows}x${target.cols}.`
      );
    }
    oshpyt_slice_rows(this.ptr, target.ptr, rowOffset, target.rows, this.cols);
  }

  pasteRowsFrom(source: Tensor, rowOffset: number): void {
    this.assertAlive();
    source.assertAlive();
    if (this.cols !== source.cols || rowOffset < 0 || rowOffset + source.rows > this.rows) {
      throw new Error(
        `pasteRowsFrom mismatch: ${source.rows}x${source.cols} -> ${this.rows}x${this.cols} offset=${rowOffset}.`
      );
    }
    oshpyt_paste_rows(source.ptr, this.ptr, rowOffset, source.rows, this.cols);
  }

  ropeForwardInPlace(posOffset = 0, thetaBase = 10000.0): void {
    this.assertAlive();
    if (this.cols < 2) return;
    oshpyt_rope_forward(this.ptr, this.rows, this.cols, posOffset, thetaBase);
  }

  ropeBackwardInPlace(posOffset = 0, thetaBase = 10000.0): void {
    this.assertAlive();
    if (this.cols < 2) return;
    oshpyt_rope_backward(this.ptr, this.rows, this.cols, posOffset, thetaBase);
  }

  static isCudaActive(): boolean {
    return oshpyt_is_cuda() === 1;
  }

  embedForwardTo(
    inputIds: Tensor,
    posEmbedding: Tensor | null,
    out: Tensor
  ): void {
    this.assertAlive();
    inputIds.assertAlive();
    out.assertAlive();
    if (posEmbedding) posEmbedding.assertAlive();
    if (out.rows !== inputIds.rows || out.cols !== this.cols) {
      throw new Error(
        `embedForwardTo mismatch: seq=${inputIds.rows}, emb=${this.rows}x${this.cols}, out=${out.rows}x${out.cols}.`
      );
    }
    oshpyt_embed_forward(
      inputIds.ptr,
      this.ptr,
      posEmbedding ? posEmbedding.ptr : null,
      out.ptr,
      inputIds.rows,
      this.rows,
      this.cols
    );
  }

  embedSingleTokenTo(
    posEmbedding: Tensor | null,
    outRow: Tensor,
    tokenId: number,
    pos: number
  ): void {
    this.assertAlive();
    outRow.assertAlive();
    if (posEmbedding) posEmbedding.assertAlive();
    if (outRow.rows !== 1 || outRow.cols !== this.cols) {
      throw new Error(
        `embedSingleTokenTo mismatch: outRow=${outRow.rows}x${outRow.cols}, width=${this.cols}.`
      );
    }
    oshpyt_embed_single_token(
      this.ptr,
      posEmbedding ? posEmbedding.ptr : null,
      outRow.ptr,
      this.rows,
      this.cols,
      Math.floor(tokenId),
      Math.floor(pos)
    );
  }

  embedBackwardFrom(
    inputIds: Tensor,
    gradHidden: Tensor,
    gradPosEmbedding: Tensor | null
  ): void {
    this.assertAlive();
    inputIds.assertAlive();
    gradHidden.assertAlive();
    if (gradPosEmbedding) gradPosEmbedding.assertAlive();
    if (gradHidden.rows !== inputIds.rows || gradHidden.cols !== this.cols) {
      throw new Error(
        `embedBackwardFrom mismatch: gradHidden=${gradHidden.rows}x${gradHidden.cols}, emb=${this.rows}x${this.cols}.`
      );
    }
    oshpyt_embed_backward(
      inputIds.ptr,
      gradHidden.ptr,
      this.ptr,
      gradPosEmbedding ? gradPosEmbedding.ptr : null,
      inputIds.rows,
      this.rows,
      this.cols
    );
  }

  crossEntropyLossTo(
    targetIds: Tensor,
    lossMask: Tensor | null,
    gradLogits: Tensor | null
  ): number {
    this.assertAlive();
    targetIds.assertAlive();
    if (lossMask) lossMask.assertAlive();
    if (gradLogits) {
      gradLogits.assertAlive();
      if (gradLogits.rows !== this.rows || gradLogits.cols !== this.cols) {
        throw new Error(
          `crossEntropyLossTo grad mismatch: logits=${this.rows}x${this.cols}, grad=${gradLogits.rows}x${gradLogits.cols}.`
        );
      }
    }
    return oshpyt_cross_entropy(
      this.ptr,
      targetIds.ptr,
      lossMask ? lossMask.ptr : null,
      gradLogits ? gradLogits.ptr : null,
      this.rows,
      this.cols
    );
  }

  sumSq(): number {
    this.assertAlive();
    return oshpyt_sum_sq(this.ptr, this.size);
  }

  adamWStep(
    gradient: Tensor,
    m: Tensor,
    v: Tensor,
    lr: number,
    beta1: number,
    beta2: number,
    eps: number,
    weightDecay: number,
    gradScale: number,
    invBc1: number,
    invBc2: number
  ): void {
    this.assertAlive();
    gradient.assertAlive();
    m.assertAlive();
    v.assertAlive();
    oshpyt_adamw_step(
      this.ptr,
      gradient.ptr,
      m.ptr,
      v.ptr,
      this.size,
      lr,
      beta1,
      beta2,
      eps,
      weightDecay,
      gradScale,
      invBc1,
      invBc2
    );
  }

  optimizerStep(gradient: Tensor, learningRate: number): void {
    this.assertAlive();
    gradient.assertAlive();

    if (this.size !== gradient.size) {
      throw new Error(
        `SGD mismatch: weights=${this.size}, gradients=${gradient.size}.`
      );
    }

    if (!Number.isFinite(learningRate) || learningRate <= 0) {
      throw new Error(`Invalid learning rate: ${learningRate}.`);
    }

    launch_sgd(
      this.ptr,
      gradient.ptr,
      this.size,
      learningRate
    );
  }

  download(): Float32Array {
    this.assertAlive();

    const hostData = new Float32Array(this.size);
    oshpyt_download(this.ptr, hostData, this.size);

    return hostData;
  }

  destroy(): void {
    if (this.ptr) {
      oshpyt_free(this.ptr);
      this.ptr = null;
    }
  }
}

oshpyt_init();