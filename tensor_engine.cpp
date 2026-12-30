#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#ifdef OSHPYT_USE_CUDA
  #include <cuda_runtime.h>
  #include <cublas_v2.h>
#endif

#ifdef _WIN32
  #define OSHPYT_EXPORT __declspec(dllexport)
#else
  #define OSHPYT_EXPORT __attribute__((visibility("default")))
#endif

#if !defined(_MSC_VER) && !defined(__restrict)
  #define __restrict __restrict__
#endif

#ifdef OSHPYT_USE_CUDA
namespace {

cublasHandle_t g_cublas_handle = nullptr;
float* g_ce_accum = nullptr; // [0] = loss, [1] = active_weight

inline cublasHandle_t get_cublas() {
    if (g_cublas_handle == nullptr) {
        cublasCreate(&g_cublas_handle);
    }
    return g_cublas_handle;
}

inline float* get_ce_accum() {
    if (g_ce_accum == nullptr) {
        cudaMalloc(&g_ce_accum, 2 * sizeof(float));
    }
    return g_ce_accum;
}

__global__ void k_add(float* A, const float* B, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) A[i] += B[i];
}

__global__ void k_sub(float* A, const float* B, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) A[i] -= B[i];
}

__global__ void k_mul(float* A, const float* B, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) A[i] *= B[i];
}

__global__ void k_scale(float* data, int size, float factor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) data[i] *= factor;
}

__global__ void k_set_point(float* data, int size, int index, float value) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && index >= 0 && index < size) {
        data[index] = value;
    }
}

__global__ void k_sgd(float* weights, const float* grad, int size, float lr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) weights[i] -= lr * grad[i];
}

__global__ void k_relu(float* data, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size && data[i] <= 0.0f) data[i] *= 0.01f;
}

__global__ void k_relu_backward(const float* act, float* grad, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) grad[i] *= (act[i] > 0.0f ? 1.0f : 0.01f);
}

__global__ void k_gelu(float* data, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        const float x = data[i];
        const float u = 0.7978845608f * (x + 0.044715f * x * x * x);
        data[i] = 0.5f * x * (1.0f + tanhf(u));
    }
}

__global__ void k_gelu_backward(const float* pre_act, float* grad, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        const float x = pre_act[i];
        const float x2 = x * x;
        const float u = 0.7978845608f * (x + 0.044715f * x2 * x);
        const float t = tanhf(u);
        const float sech2 = 1.0f - t * t;
        const float du_dx = 0.7978845608f * (1.0f + 3.0f * 0.044715f * x2);
        grad[i] *= 0.5f * (1.0f + t) + 0.5f * x * sech2 * du_dx;
    }
}

__global__ void k_transpose(const float* src, float* dst, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int r = idx / cols;
        int c = idx % cols;
        dst[c * rows + r] = src[idx];
    }
}

__global__ void k_causal_mask(float* scores, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        int r = idx / cols;
        int c = idx % cols;
        if (c > r) scores[idx] = -1e9f;
    }
}

__global__ void k_row_softmax(float* data, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float* row = data + r * cols;
    float max_v = row[0];
    for (int c = 1; c < cols; c++) {
        if (row[c] > max_v) max_v = row[c];
    }
    float sum = 0.0f;
    for (int c = 0; c < cols; c++) {
        row[c] = expf(row[c] - max_v);
        sum += row[c];
    }
    if (!isfinite(sum) || sum <= 0.0f) {
        float uni = 1.0f / static_cast<float>(cols);
        for (int c = 0; c < cols; c++) row[c] = uni;
    } else {
        for (int c = 0; c < cols; c++) row[c] /= sum;
    }
}

__global__ void k_row_softmax_backward(const float* probs, float* grad, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* p_row = probs + r * cols;
    float* g_row = grad + r * cols;
    float dot = 0.0f;
    for (int c = 0; c < cols; c++) dot += p_row[c] * g_row[c];
    for (int c = 0; c < cols; c++) g_row[c] = p_row[c] * (g_row[c] - dot);
}

__global__ void k_rmsnorm_forward(
    const float* x, const float* gamma, float* out, float* inv_rms,
    int rows, int cols, float eps
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * cols;
    float* orow = out + r * cols;
    float mean_sq = 0.0f;
    for (int c = 0; c < cols; c++) mean_sq += xr[c] * xr[c];
    float inv = rsqrtf(mean_sq / static_cast<float>(cols) + eps);
    inv_rms[r] = inv;
    for (int c = 0; c < cols; c++) orow[c] = xr[c] * inv * gamma[c];
}

__global__ void k_rmsnorm_backward(
    const float* x, const float* gamma, const float* inv_rms,
    const float* dy, float* dx, float* dgamma, int rows, int cols
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * cols;
    const float* dyr = dy + r * cols;
    float* dxr = dx + r * cols;
    float inv = inv_rms[r];
    float dot = 0.0f;
    for (int c = 0; c < cols; c++) {
        float xh = xr[c] * inv;
        atomicAdd(&dgamma[c], dyr[c] * xh);
        dot += dyr[c] * gamma[c] * xh;
    }
    float mean_dot = dot / static_cast<float>(cols);
    for (int c = 0; c < cols; c++) {
        float xh = xr[c] * inv;
        dxr[c] = inv * (dyr[c] * gamma[c] - xh * mean_dot);
    }
}

__global__ void k_rope(
    float* data, int rows, int head_dim, int pos_offset, float theta_base, float sign
) {
    int pairs = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * pairs;
    if (idx >= total) return;
    int r = idx / pairs;
    int j = idx % pairs;
    int pos = pos_offset + r;
    float freq = powf(theta_base, -2.0f * static_cast<float>(j) / static_cast<float>(head_dim));
    float angle = static_cast<float>(pos) * freq;
    float c = cosf(angle);
    float s = sinf(angle) * sign;
    float* row = data + r * head_dim;
    float x0 = row[2 * j];
    float x1 = row[2 * j + 1];
    row[2 * j] = x0 * c - x1 * s;
    row[2 * j + 1] = x0 * s + x1 * c;
}

__global__ void k_slice_cols(
    const float* src, float* dst, int rows, int src_cols, int col_offset, int dst_cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * dst_cols) {
        int r = idx / dst_cols;
        int c = idx % dst_cols;
        dst[idx] = src[r * src_cols + col_offset + c];
    }
}

__global__ void k_paste_cols(
    const float* src, float* dst, int rows, int src_cols, int dst_cols, int col_offset
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * src_cols) {
        int r = idx / src_cols;
        int c = idx % src_cols;
        dst[r * dst_cols + col_offset + c] = src[idx];
    }
}

__global__ void k_embed_forward(
    const float* input_ids,
    const float* token_emb,
    const float* pos_emb,
    float* out,
    int seq_len,
    int vocab,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * width;
    if (idx >= total) return;
    int t = idx / width;
    int d = idx % width;
    int tok = static_cast<int>(floorf(input_ids[t]));
    if (tok < 0) tok = 0;
    if (tok >= vocab) tok = vocab - 1;
    float val = token_emb[tok * width + d];
    if (pos_emb != nullptr) {
        val += pos_emb[t * width + d];
    }
    out[idx] = val;
}

__global__ void k_embed_single_token(
    const float* token_emb,
    const float* pos_emb,
    float* out_row,
    int width,
    int safe_token_id,
    int pos
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width) return;
    float val = token_emb[safe_token_id * width + d];
    if (pos_emb != nullptr) {
        val += pos_emb[pos * width + d];
    }
    out_row[d] = val;
}

__global__ void k_embed_backward(
    const float* input_ids,
    const float* grad_hidden,
    float* grad_token_emb,
    float* grad_pos_emb,
    int seq_len,
    int vocab,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * width;
    if (idx >= total) return;
    int t = idx / width;
    int d = idx % width;
    int tok = static_cast<int>(floorf(input_ids[t]));
    if (tok < 0) tok = 0;
    if (tok >= vocab) tok = vocab - 1;
    float g = grad_hidden[idx];
    atomicAdd(&grad_token_emb[tok * width + d], g);
    if (grad_pos_emb != nullptr) {
        grad_pos_emb[idx] += g;
    }
}

__global__ void k_ce_active_weight(const float* loss_mask, float* accum, int seq_len) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < seq_len) {
        float w = loss_mask[t];
        if (w > 0.0f) {
            atomicAdd(&accum[1], w);
        }
    }
}

__global__ void k_ce_rows(
    const float* logits,
    const float* target_ids,
    const float* loss_mask,
    float* grad_logits,
    float* accum,
    int seq_len,
    int vocab
) {
    int t = blockIdx.x;
    if (t >= seq_len) return;

    const float aw = (loss_mask != nullptr) ? accum[1] : static_cast<float>(seq_len);
    const float w = (loss_mask != nullptr) ? (loss_mask[t] > 0.0f ? loss_mask[t] : 0.0f) : 1.0f;
    const float* row = logits + t * vocab;
    float* g_row = (grad_logits != nullptr) ? (grad_logits + t * vocab) : nullptr;

    if (aw <= 0.0f || w <= 0.0f) {
        if (g_row != nullptr) {
            for (int v = threadIdx.x; v < vocab; v += blockDim.x) {
                g_row[v] = 0.0f;
            }
        }
        return;
    }

    __shared__ float sdata[256];
    int tid = threadIdx.x;

    // 1. Parallel row max
    float local_max = -1e30f;
    for (int v = tid; v < vocab; v += blockDim.x) {
        float val = row[v];
        if (val > local_max) local_max = val;
    }
    sdata[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && sdata[tid + stride] > sdata[tid]) {
            sdata[tid] = sdata[tid + stride];
        }
        __syncthreads();
    }
    const float row_max = sdata[0];

    // 2. Parallel sum of exp(x - row_max)
    float local_sum = 0.0f;
    for (int v = tid; v < vocab; v += blockDim.x) {
        local_sum += expf(row[v] - row_max);
    }
    sdata[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }
    const float inv_sum = 1.0f / sdata[0];
    const float norm_w = w / aw;

    int safe_target = static_cast<int>(floorf(target_ids[t]));
    if (safe_target < 0) safe_target = 0;
    if (safe_target >= vocab) safe_target = vocab - 1;

    if (tid == 0) {
        float prob_target = expf(row[safe_target] - row_max) * inv_sum;
        atomicAdd(&accum[0], -logf(fmaxf(prob_target, 1e-9f)) * norm_w);
    }

    if (g_row != nullptr) {
        for (int v = tid; v < vocab; v += blockDim.x) {
            float prob = expf(row[v] - row_max) * inv_sum;
            g_row[v] = (prob - (v == safe_target ? 1.0f : 0.0f)) * norm_w;
        }
    }
}

__global__ void k_adamw_step(
    float* param, const float* grad, float* m, float* v, int size,
    float lr, float beta1, float beta2, float eps, float weight_decay,
    float grad_scale, float inv_bc1, float inv_bc2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    float g = grad[i] * grad_scale;
    float mi = beta1 * m[i] + (1.0f - beta1) * g;
    float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    float decay = weight_decay > 0.0f ? weight_decay * param[i] : 0.0f;
    param[i] -= lr * (m_hat / (sqrtf(v_hat) + eps) + decay);
}

inline int cuda_blocks(int n, int threads = 256) {
    return (n + threads - 1) / threads;
}

} // namespace
#endif

extern "C" {

OSHPYT_EXPORT int oshpyt_is_cuda() {
#ifdef OSHPYT_USE_CUDA
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
        return 1;
    }
#endif
    return 0;
}

OSHPYT_EXPORT void oshpyt_add(float* A, const float* B, int size) {
    if (A == nullptr || B == nullptr || size <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_add<<<cuda_blocks(size), 256>>>(A, B, size);
#else
    #pragma omp parallel for if(size > 32768)
    for (int i = 0; i < size; i++) {
        A[i] += B[i];
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_init() {
#ifdef OSHPYT_USE_CUDA
    get_cublas();
    get_ce_accum();
    printf("OSHPYT: CUDA + cuBLAS Engine v3.1 (Async GPU Pipeline) Active.\n");
#else
    printf("OSHPYT: CPU Engine v2.1 Active.\n");
#endif
}

OSHPYT_EXPORT
float* oshpyt_malloc(int total_elements) {
    if (total_elements <= 0) {
        return nullptr;
    }
#ifdef OSHPYT_USE_CUDA
    float* d_ptr = nullptr;
    size_t bytes = static_cast<size_t>(total_elements) * sizeof(float);
    if (cudaMalloc(&d_ptr, bytes) != cudaSuccess) {
        return nullptr;
    }
    cudaMemsetAsync(d_ptr, 0, bytes);
    return d_ptr;
#else
    return static_cast<float*>(
        calloc(static_cast<size_t>(total_elements), sizeof(float))
    );
#endif
}

OSHPYT_EXPORT
void oshpyt_free(void* ptr) {
    if (ptr != nullptr) {
#ifdef OSHPYT_USE_CUDA
        cudaFree(ptr);
#else
        free(ptr);
#endif
    }
}

OSHPYT_EXPORT
void oshpyt_zero(float* data, int size) {
    if (data != nullptr && size > 0) {
#ifdef OSHPYT_USE_CUDA
        cudaMemsetAsync(data, 0, static_cast<size_t>(size) * sizeof(float));
#else
        memset(data, 0, static_cast<size_t>(size) * sizeof(float));
#endif
    }
}

OSHPYT_EXPORT
void oshpyt_set_point(
    float* data,
    int size,
    int index,
    float value
) {
    if (data != nullptr && index >= 0 && index < size) {
#ifdef OSHPYT_USE_CUDA
        k_set_point<<<1, 1>>>(data, size, index, value);
#else
        data[index] = value;
#endif
    }
}

OSHPYT_EXPORT
void oshpyt_upload(
    const float* host_ptr,
    float* engine_ptr,
    int size
) {
    if (host_ptr != nullptr && engine_ptr != nullptr && size > 0) {
#ifdef OSHPYT_USE_CUDA
        cudaMemcpy(engine_ptr, host_ptr, static_cast<size_t>(size) * sizeof(float), cudaMemcpyHostToDevice);
#else
        memcpy(engine_ptr, host_ptr, static_cast<size_t>(size) * sizeof(float));
#endif
    }
}

OSHPYT_EXPORT
void oshpyt_download(
    const float* engine_ptr,
    float* host_ptr,
    int size
) {
    if (engine_ptr != nullptr && host_ptr != nullptr && size > 0) {
#ifdef OSHPYT_USE_CUDA
        cudaMemcpy(host_ptr, engine_ptr, static_cast<size_t>(size) * sizeof(float), cudaMemcpyDeviceToHost);
#else
        memcpy(host_ptr, engine_ptr, static_cast<size_t>(size) * sizeof(float));
#endif
    }
}

/*
 * C[m, n] = A[m, k] x B[k, n]
 */
OSHPYT_EXPORT
void oshpyt_matmul_to(
    const float* __restrict A,
    const float* __restrict B,
    float* __restrict C,
    int m,
    int n,
    int k
) {
    if (A == nullptr || B == nullptr || C == nullptr || m <= 0 || n <= 0 || k <= 0) {
        return;
    }

#ifdef OSHPYT_USE_CUDA
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, B, n, A, k, &beta, C, n);
#else
    const long long work = static_cast<long long>(m) * n * k;

    #pragma omp parallel for if(work > 131072)
    for (int row = 0; row < m; row++) {
        float* __restrict c_row = C + row * n;
        memset(c_row, 0, static_cast<size_t>(n) * sizeof(float));

        for (int inner = 0; inner < k; inner++) {
            const float a_val = A[row * k + inner];
            const float* __restrict b_row = B + inner * n;

            for (int col = 0; col < n; col++) {
                c_row[col] += a_val * b_row[col];
            }
        }
    }
#endif
}

/*
 * gradInput[m, k] = gradOutput[m, n] x weights[k, n]^T
 */
OSHPYT_EXPORT
void oshpyt_grad_input_to(
    const float* __restrict grad_output,
    const float* __restrict weights,
    float* __restrict grad_input,
    int m,
    int n,
    int k
) {
    if (grad_output == nullptr || weights == nullptr || grad_input == nullptr || m <= 0 || n <= 0 || k <= 0) {
        return;
    }

#ifdef OSHPYT_USE_CUDA
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasSgemm(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, k, m, n, &alpha, weights, n, grad_output, n, &beta, grad_input, k);
#else
    const long long work = static_cast<long long>(m) * n * k;

    #pragma omp parallel for if(work > 131072)
    for (int row = 0; row < m; row++) {
        const float* __restrict g_row = grad_output + row * n;
        float* __restrict gi_row = grad_input + row * k;

        for (int input_col = 0; input_col < k; input_col++) {
            const float* __restrict w_row = weights + input_col * n;
            float sum = 0.0f;

            for (int output_col = 0; output_col < n; output_col++) {
                sum += g_row[output_col] * w_row[output_col];
            }

            gi_row[input_col] = sum;
        }
    }
#endif
}

/*
 * gradWeights[k, n] = input[m, k]^T x gradOutput[m, n]
 */
OSHPYT_EXPORT
void oshpyt_weight_grad_to(
    const float* __restrict input,
    const float* __restrict grad_output,
    float* __restrict grad_weights,
    int m,
    int n,
    int k
) {
    if (input == nullptr || grad_output == nullptr || grad_weights == nullptr || m <= 0 || n <= 0 || k <= 0) {
        return;
    }

#ifdef OSHPYT_USE_CUDA
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, n, k, m, &alpha, grad_output, n, input, k, &beta, grad_weights, n);
#else
    const long long work = static_cast<long long>(m) * n * k;

    #pragma omp parallel for if(work > 131072)
    for (int input_col = 0; input_col < k; input_col++) {
        float* __restrict gw_row = grad_weights + input_col * n;
        memset(gw_row, 0, static_cast<size_t>(n) * sizeof(float));

        for (int row = 0; row < m; row++) {
            const float in_val = input[row * k + input_col];
            const float* __restrict go_row = grad_output + row * n;

            for (int output_col = 0; output_col < n; output_col++) {
                gw_row[output_col] += in_val * go_row[output_col];
            }
        }
    }
#endif
}

OSHPYT_EXPORT
void launch_sgd(
    float* weights,
    const float* gradients,
    int size,
    float learning_rate
) {
    if (weights == nullptr || gradients == nullptr || size <= 0 || !isfinite(learning_rate)) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_sgd<<<cuda_blocks(size), 256>>>(weights, gradients, size, learning_rate);
#else
    #pragma omp parallel for
    for (int index = 0; index < size; index++) {
        weights[index] -= learning_rate * gradients[index];
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_relu(float* data, int size) {
    if (data == nullptr || size <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_relu<<<cuda_blocks(size), 256>>>(data, size);
#else
    constexpr float NEGATIVE_SLOPE = 0.01f;

    #pragma omp parallel for if(size > 32768)
    for (int index = 0; index < size; index++) {
        if (data[index] <= 0.0f) {
            data[index] *= NEGATIVE_SLOPE;
        }
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_relu_backward(
    const float* activation,
    float* gradient,
    int size
) {
    if (activation == nullptr || gradient == nullptr || size <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_relu_backward<<<cuda_blocks(size), 256>>>(activation, gradient, size);
#else
    constexpr float NEGATIVE_SLOPE = 0.01f;

    #pragma omp parallel for if(size > 32768)
    for (int index = 0; index < size; index++) {
        gradient[index] *= activation[index] > 0.0f ? 1.0f : NEGATIVE_SLOPE;
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_scale(float* data, int size, float factor) {
    if (data == nullptr || size <= 0 || !isfinite(factor)) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_scale<<<cuda_blocks(size), 256>>>(data, size, factor);
#else
    #pragma omp parallel for if(size > 32768)
    for (int index = 0; index < size; index++) {
        data[index] *= factor;
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_copy(const float* src, float* dst, int size) {
    if (src == nullptr || dst == nullptr || size <= 0 || src == dst) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    cudaMemcpyAsync(dst, src, static_cast<size_t>(size) * sizeof(float), cudaMemcpyDeviceToDevice);
#else
    memcpy(dst, src, static_cast<size_t>(size) * sizeof(float));
#endif
}

OSHPYT_EXPORT
void oshpyt_transpose(const float* src, float* dst, int rows, int cols) {
    if (src == nullptr || dst == nullptr || rows <= 0 || cols <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_transpose<<<cuda_blocks(rows * cols), 256>>>(src, dst, rows, cols);
#else
    #pragma omp parallel for if(rows * cols > 32768)
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_causal_mask(float* scores, int rows, int cols) {
    if (scores == nullptr || rows <= 0 || cols <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_causal_mask<<<cuda_blocks(rows * cols), 256>>>(scores, rows, cols);
#else
    #pragma omp parallel for if(rows * cols > 32768)
    for (int r = 0; r < rows; r++) {
        for (int c = r + 1; c < cols; c++) {
            scores[r * cols + c] = -1e9f;
        }
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_row_softmax(float* data, int rows, int cols) {
    if (data == nullptr || rows <= 0 || cols <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_row_softmax<<<cuda_blocks(rows), 256>>>(data, rows, cols);
#else
    #pragma omp parallel for if(rows * cols > 16384)
    for (int r = 0; r < rows; r++) {
        float* row = data + r * cols;
        float max_value = row[0];

        for (int c = 1; c < cols; c++) {
            if (row[c] > max_value) {
                max_value = row[c];
            }
        }

        float sum = 0.0f;
        for (int c = 0; c < cols; c++) {
            row[c] = expf(row[c] - max_value);
            sum += row[c];
        }

        if (!isfinite(sum) || sum <= 0.0f) {
            const float uniform_prob = 1.0f / static_cast<float>(cols);
            for (int c = 0; c < cols; c++) {
                row[c] = uniform_prob;
            }
        } else {
            for (int c = 0; c < cols; c++) {
                row[c] /= sum;
            }
        }
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_row_softmax_backward(
    const float* probs,
    float* grad,
    int rows,
    int cols
) {
    if (probs == nullptr || grad == nullptr || rows <= 0 || cols <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_row_softmax_backward<<<cuda_blocks(rows), 256>>>(probs, grad, rows, cols);
#else
    #pragma omp parallel for if(rows * cols > 16384)
    for (int r = 0; r < rows; r++) {
        const float* p_row = probs + r * cols;
        float* g_row = grad + r * cols;

        float dot = 0.0f;
        for (int c = 0; c < cols; c++) {
            dot += p_row[c] * g_row[c];
        }

        for (int c = 0; c < cols; c++) {
            g_row[c] = p_row[c] * (g_row[c] - dot);
        }
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_softmax(float* data, int size) {
    if (data == nullptr || size <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    oshpyt_row_softmax(data, 1, size);
#else
    float max_value = data[0];

    for (int index = 1; index < size; index++) {
        if (data[index] > max_value) {
            max_value = data[index];
        }
    }

    float sum = 0.0f;

    for (int index = 0; index < size; index++) {
        data[index] = expf(data[index] - max_value);
        sum += data[index];
    }

    if (!isfinite(sum) || sum <= 0.0f) {
        const float uniform_probability = 1.0f / static_cast<float>(size);
        for (int index = 0; index < size; index++) {
            data[index] = uniform_probability;
        }
        return;
    }

    for (int index = 0; index < size; index++) {
        data[index] /= sum;
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_sub(float* A, const float* B, int size) {
    if (A == nullptr || B == nullptr || size <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_sub<<<cuda_blocks(size), 256>>>(A, B, size);
#else
    #pragma omp parallel for if(size > 32768)
    for (int i = 0; i < size; i++) {
        A[i] -= B[i];
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_mul(float* A, const float* B, int size) {
    if (A == nullptr || B == nullptr || size <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_mul<<<cuda_blocks(size), 256>>>(A, B, size);
#else
    #pragma omp parallel for if(size > 32768)
    for (int i = 0; i < size; i++) {
        A[i] *= B[i];
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_gelu(float* data, int size) {
    if (data == nullptr || size <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_gelu<<<cuda_blocks(size), 256>>>(data, size);
#else
    constexpr float SQRT_2_OVER_PI = 0.7978845608f;
    constexpr float GELU_COEFF = 0.044715f;

    #pragma omp parallel for if(size > 16384)
    for (int i = 0; i < size; i++) {
        const float x = data[i];
        const float x3 = x * x * x;
        const float u = SQRT_2_OVER_PI * (x + GELU_COEFF * x3);
        data[i] = 0.5f * x * (1.0f + tanhf(u));
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_gelu_backward(
    const float* pre_activation,
    float* gradient,
    int size
) {
    if (pre_activation == nullptr || gradient == nullptr || size <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_gelu_backward<<<cuda_blocks(size), 256>>>(pre_activation, gradient, size);
#else
    constexpr float SQRT_2_OVER_PI = 0.7978845608f;
    constexpr float GELU_COEFF = 0.044715f;

    #pragma omp parallel for if(size > 32768)
    for (int i = 0; i < size; i++) {
        const float x = pre_activation[i];
        const float x2 = x * x;
        const float u = SQRT_2_OVER_PI * (x + GELU_COEFF * x2 * x);
        const float t = tanhf(u);
        const float sech2 = 1.0f - t * t;
        const float du_dx = SQRT_2_OVER_PI * (1.0f + 3.0f * GELU_COEFF * x2);
        const float deriv = 0.5f * (1.0f + t) + 0.5f * x * sech2 * du_dx;
        gradient[i] *= deriv;
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_rmsnorm_forward(
    const float* __restrict x,
    const float* __restrict gamma,
    float* __restrict out,
    float* __restrict inv_rms,
    int rows,
    int cols,
    float eps
) {
    if (!x || !gamma || !out || !inv_rms || rows <= 0 || cols <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_rmsnorm_forward<<<cuda_blocks(rows), 256>>>(x, gamma, out, inv_rms, rows, cols, eps);
#else
    for (int r = 0; r < rows; r++) {
        const float* x_row = x + r * cols;
        float* o_row = out + r * cols;

        float mean_sq = 0.0f;
        for (int c = 0; c < cols; c++) {
            mean_sq += x_row[c] * x_row[c];
        }

        const float inv = 1.0f / sqrtf(mean_sq / static_cast<float>(cols) + eps);
        inv_rms[r] = inv;

        for (int c = 0; c < cols; c++) {
            o_row[c] = x_row[c] * inv * gamma[c];
        }
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_rmsnorm_backward(
    const float* __restrict x,
    const float* __restrict gamma,
    const float* __restrict inv_rms,
    const float* __restrict dy,
    float* __restrict dx,
    float* __restrict dgamma,
    int rows,
    int cols
) {
    if (!x || !gamma || !inv_rms || !dy || !dx || !dgamma || rows <= 0 || cols <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_rmsnorm_backward<<<cuda_blocks(rows), 256>>>(x, gamma, inv_rms, dy, dx, dgamma, rows, cols);
#else
    for (int r = 0; r < rows; r++) {
        const float* x_row = x + r * cols;
        const float* dy_row = dy + r * cols;
        float* dx_row = dx + r * cols;
        const float inv = inv_rms[r];

        float dot = 0.0f;
        for (int c = 0; c < cols; c++) {
            const float x_hat = x_row[c] * inv;
            dgamma[c] += dy_row[c] * x_hat;
            dot += dy_row[c] * gamma[c] * x_hat;
        }

        const float mean_dot = dot / static_cast<float>(cols);
        for (int c = 0; c < cols; c++) {
            const float x_hat = x_row[c] * inv;
            const float u = dy_row[c] * gamma[c];
            dx_row[c] = inv * (u - x_hat * mean_dot);
        }
    }
#endif
}

/*
 * In-place Rotary Position Embedding (RoPE) forward pass on [rows, head_dim].
 */
OSHPYT_EXPORT
void oshpyt_rope_forward(
    float* data,
    int rows,
    int head_dim,
    int pos_offset,
    float theta_base
) {
    if (!data || rows <= 0 || head_dim < 2) {
        return;
    }
    const float base = theta_base > 1.0f ? theta_base : 10000.0f;
#ifdef OSHPYT_USE_CUDA
    int total_pairs = rows * (head_dim / 2);
    k_rope<<<cuda_blocks(total_pairs), 256>>>(data, rows, head_dim, pos_offset, base, 1.0f);
#else
    const int pairs = head_dim / 2;
    #pragma omp parallel for if(rows * head_dim > 8192)
    for (int r = 0; r < rows; r++) {
        float* row = data + r * head_dim;
        const float pos = static_cast<float>(pos_offset + r);
        for (int j = 0; j < pairs; j++) {
            const float freq = powf(base, -2.0f * static_cast<float>(j) / static_cast<float>(head_dim));
            const float angle = pos * freq;
            const float c = cosf(angle);
            const float s = sinf(angle);
            const float x0 = row[2 * j];
            const float x1 = row[2 * j + 1];
            row[2 * j] = x0 * c - x1 * s;
            row[2 * j + 1] = x0 * s + x1 * c;
        }
    }
#endif
}

/*
 * In-place RoPE backward pass: inverse orthogonal rotation R(-theta).
 */
OSHPYT_EXPORT
void oshpyt_rope_backward(
    float* grad,
    int rows,
    int head_dim,
    int pos_offset,
    float theta_base
) {
    if (!grad || rows <= 0 || head_dim < 2) {
        return;
    }
    const float base = theta_base > 1.0f ? theta_base : 10000.0f;
#ifdef OSHPYT_USE_CUDA
    int total_pairs = rows * (head_dim / 2);
    k_rope<<<cuda_blocks(total_pairs), 256>>>(grad, rows, head_dim, pos_offset, base, -1.0f);
#else
    const int pairs = head_dim / 2;
    #pragma omp parallel for if(rows * head_dim > 8192)
    for (int r = 0; r < rows; r++) {
        float* row = grad + r * head_dim;
        const float pos = static_cast<float>(pos_offset + r);
        for (int j = 0; j < pairs; j++) {
            const float freq = powf(base, -2.0f * static_cast<float>(j) / static_cast<float>(head_dim));
            const float angle = pos * freq;
            const float c = cosf(angle);
            const float s = sinf(angle);
            const float g0 = row[2 * j];
            const float g1 = row[2 * j + 1];
            row[2 * j] = g0 * c + g1 * s;
            row[2 * j + 1] = -g0 * s + g1 * c;
        }
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_slice_cols(
    const float* __restrict src,
    float* __restrict dst,
    int rows,
    int src_cols,
    int col_offset,
    int dst_cols
) {
    if (!src || !dst || rows <= 0 || src_cols <= 0 || dst_cols <= 0 || col_offset < 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_slice_cols<<<cuda_blocks(rows * dst_cols), 256>>>(src, dst, rows, src_cols, col_offset, dst_cols);
#else
    for (int r = 0; r < rows; r++) {
        memcpy(
            dst + r * dst_cols,
            src + r * src_cols + col_offset,
            static_cast<size_t>(dst_cols) * sizeof(float)
        );
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_paste_cols(
    const float* __restrict src,
    float* __restrict dst,
    int rows,
    int src_cols,
    int dst_cols,
    int col_offset
) {
    if (!src || !dst || rows <= 0 || src_cols <= 0 || dst_cols <= 0 || col_offset < 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_paste_cols<<<cuda_blocks(rows * src_cols), 256>>>(src, dst, rows, src_cols, dst_cols, col_offset);
#else
    for (int r = 0; r < rows; r++) {
        memcpy(
            dst + r * dst_cols + col_offset,
            src + r * src_cols,
            static_cast<size_t>(src_cols) * sizeof(float)
        );
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_slice_rows(
    const float* __restrict src,
    float* __restrict dst,
    int src_row_offset,
    int rows_to_copy,
    int cols
) {
    if (!src || !dst || src_row_offset < 0 || rows_to_copy <= 0 || cols <= 0) {
        return;
    }
    const size_t offset = static_cast<size_t>(src_row_offset) * static_cast<size_t>(cols);
    const size_t bytes = static_cast<size_t>(rows_to_copy) * static_cast<size_t>(cols) * sizeof(float);
#ifdef OSHPYT_USE_CUDA
    cudaMemcpyAsync(dst, src + offset, bytes, cudaMemcpyDeviceToDevice);
#else
    memcpy(dst, src + offset, bytes);
#endif
}

OSHPYT_EXPORT
void oshpyt_paste_rows(
    const float* __restrict src,
    float* __restrict dst,
    int dst_row_offset,
    int rows_to_copy,
    int cols
) {
    if (!src || !dst || dst_row_offset < 0 || rows_to_copy <= 0 || cols <= 0) {
        return;
    }
    const size_t offset = static_cast<size_t>(dst_row_offset) * static_cast<size_t>(cols);
    const size_t bytes = static_cast<size_t>(rows_to_copy) * static_cast<size_t>(cols) * sizeof(float);
#ifdef OSHPYT_USE_CUDA
    cudaMemcpyAsync(dst + offset, src, bytes, cudaMemcpyDeviceToDevice);
#else
    memcpy(dst + offset, src, bytes);
#endif
}

OSHPYT_EXPORT
void oshpyt_embed_forward(
    const float* __restrict input_ids,
    const float* __restrict token_emb,
    const float* __restrict pos_emb,
    float* __restrict out,
    int seq_len,
    int vocab,
    int width
) {
    if (!input_ids || !token_emb || !out || seq_len <= 0 || vocab <= 0 || width <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_embed_forward<<<cuda_blocks(seq_len * width), 256>>>(
        input_ids, token_emb, pos_emb, out, seq_len, vocab, width
    );
#else
    for (int t = 0; t < seq_len; t++) {
        int tok = static_cast<int>(floorf(input_ids[t]));
        if (tok < 0) tok = 0;
        if (tok >= vocab) tok = vocab - 1;
        const float* t_row = token_emb + tok * width;
        const float* p_row = pos_emb ? (pos_emb + t * width) : nullptr;
        float* o_row = out + t * width;
        if (p_row) {
            for (int d = 0; d < width; d++) {
                o_row[d] = t_row[d] + p_row[d];
            }
        } else {
            memcpy(o_row, t_row, static_cast<size_t>(width) * sizeof(float));
        }
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_embed_single_token(
    const float* __restrict token_emb,
    const float* __restrict pos_emb,
    float* __restrict out_row,
    int vocab,
    int width,
    int token_id,
    int pos
) {
    if (!token_emb || !out_row || vocab <= 0 || width <= 0 || pos < 0) {
        return;
    }
    int safe_tok = token_id < 0 ? 0 : (token_id >= vocab ? vocab - 1 : token_id);
#ifdef OSHPYT_USE_CUDA
    k_embed_single_token<<<cuda_blocks(width), 256>>>(
        token_emb, pos_emb, out_row, width, safe_tok, pos
    );
#else
    const float* t_row = token_emb + safe_tok * width;
    if (pos_emb) {
        const float* p_row = pos_emb + pos * width;
        for (int d = 0; d < width; d++) {
            out_row[d] = t_row[d] + p_row[d];
        }
    } else {
        memcpy(out_row, t_row, static_cast<size_t>(width) * sizeof(float));
    }
#endif
}

OSHPYT_EXPORT
void oshpyt_embed_backward(
    const float* __restrict input_ids,
    const float* __restrict grad_hidden,
    float* __restrict grad_token_emb,
    float* __restrict grad_pos_emb,
    int seq_len,
    int vocab,
    int width
) {
    if (!input_ids || !grad_hidden || !grad_token_emb || seq_len <= 0 || vocab <= 0 || width <= 0) {
        return;
    }
#ifdef OSHPYT_USE_CUDA
    k_embed_backward<<<cuda_blocks(seq_len * width), 256>>>(
        input_ids, grad_hidden, grad_token_emb, grad_pos_emb, seq_len, vocab, width
    );
#else
    for (int t = 0; t < seq_len; t++) {
        int tok = static_cast<int>(floorf(input_ids[t]));
        if (tok < 0) tok = 0;
        if (tok >= vocab) tok = vocab - 1;
        const float* g_row = grad_hidden + t * width;
        float* gt_row = grad_token_emb + tok * width;
        if (grad_pos_emb) {
            float* gp_row = grad_pos_emb + t * width;
            for (int d = 0; d < width; d++) {
                const float g = g_row[d];
                gt_row[d] += g;
                gp_row[d] += g;
            }
        } else {
            for (int d = 0; d < width; d++) {
                gt_row[d] += g_row[d];
            }
        }
    }
#endif
}

OSHPYT_EXPORT
float oshpyt_cross_entropy(
    const float* __restrict logits,
    const float* __restrict target_ids,
    const float* __restrict loss_mask,
    float* __restrict grad_logits,
    int seq_len,
    int vocab
) {
    if (!logits || !target_ids || seq_len <= 0 || vocab <= 0) {
        return 0.0f;
    }
#ifdef OSHPYT_USE_CUDA
    float* accum = get_ce_accum();
    cudaMemsetAsync(accum, 0, 2 * sizeof(float));
    if (loss_mask != nullptr) {
        k_ce_active_weight<<<cuda_blocks(seq_len), 256>>>(loss_mask, accum, seq_len);
    }
    k_ce_rows<<<seq_len, 256>>>(logits, target_ids, loss_mask, grad_logits, accum, seq_len, vocab);
    float host_loss = 0.0f;
    cudaMemcpy(&host_loss, accum, sizeof(float), cudaMemcpyDeviceToHost);
    return host_loss;
#else
    double active_weight = 0.0;
    for (int t = 0; t < seq_len; t++) {
        const double w = loss_mask ? (loss_mask[t] > 0.0f ? static_cast<double>(loss_mask[t]) : 0.0) : 1.0;
        active_weight += w;
    }

    if (active_weight <= 0.0) {
        if (grad_logits) {
            memset(grad_logits, 0, static_cast<size_t>(seq_len) * static_cast<size_t>(vocab) * sizeof(float));
        }
        return 0.0f;
    }

    double total_loss = 0.0;
    #pragma omp parallel for reduction(+:total_loss) if(seq_len * vocab > 16384)
    for (int t = 0; t < seq_len; t++) {
        const double token_w = loss_mask ? (loss_mask[t] > 0.0f ? static_cast<double>(loss_mask[t]) : 0.0) : 1.0;
        const float* row = logits + t * vocab;
        float* g_row = grad_logits ? (grad_logits + t * vocab) : nullptr;

        if (token_w <= 0.0) {
            if (g_row) {
                memset(g_row, 0, static_cast<size_t>(vocab) * sizeof(float));
            }
            continue;
        }

        const float norm_w = static_cast<float>(token_w / active_weight);
        int safe_target = static_cast<int>(floorf(target_ids[t]));
        if (safe_target < 0) safe_target = 0;
        if (safe_target >= vocab) safe_target = vocab - 1;

        float max_v = row[0];
        for (int v = 1; v < vocab; v++) {
            if (row[v] > max_v) max_v = row[v];
        }

        double sum_exp = 0.0;
        for (int v = 0; v < vocab; v++) {
            sum_exp += static_cast<double>(expf(row[v] - max_v));
        }
        const float inv_sum = static_cast<float>(1.0 / sum_exp);
        const float prob_target = expf(row[safe_target] - max_v) * inv_sum;
        total_loss -= static_cast<double>(logf(prob_target > 1e-9f ? prob_target : 1e-9f)) * static_cast<double>(norm_w);

        if (g_row) {
            for (int v = 0; v < vocab; v++) {
                const float prob = expf(row[v] - max_v) * inv_sum;
                g_row[v] = (prob - (v == safe_target ? 1.0f : 0.0f)) * norm_w;
            }
        }
    }

    return static_cast<float>(total_loss);
#endif
}

OSHPYT_EXPORT
float oshpyt_sum_sq(const float* data, int size) {
    if (!data || size <= 0) {
        return 0.0f;
    }

#ifdef OSHPYT_USE_CUDA
    float norm_val = 0.0f;
    cublasSnrm2(get_cublas(), size, data, 1, &norm_val);
    return norm_val * norm_val;
#else
    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        const double v = static_cast<double>(data[i]);
        sum += v * v;
    }
    return static_cast<float>(sum);
#endif
}

OSHPYT_EXPORT
void oshpyt_adamw_step(
    float* __restrict param,
    const float* __restrict grad,
    float* __restrict m,
    float* __restrict v,
    int size,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float grad_scale,
    float inv_bc1,
    float inv_bc2
) {
    if (!param || !grad || !m || !v || size <= 0) {
        return;
    }

#ifdef OSHPYT_USE_CUDA
    k_adamw_step<<<cuda_blocks(size), 256>>>(
        param, grad, m, v, size, lr, beta1, beta2, eps, weight_decay, grad_scale, inv_bc1, inv_bc2
    );
#else
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;

    #pragma omp parallel for if(size > 32768)
    for (int i = 0; i < size; i++) {
        const float g = grad[i] * grad_scale;
        const float mi = beta1 * m[i] + one_minus_b1 * g;
        const float vi = beta2 * v[i] + one_minus_b2 * g * g;
        m[i] = mi;
        v[i] = vi;

        const float m_hat = mi * inv_bc1;
        const float v_hat = vi * inv_bc2;
        const float decay = weight_decay > 0.0f ? weight_decay * param[i] : 0.0f;
        param[i] -= lr * (m_hat / (sqrtf(v_hat) + eps) + decay);
    }
#endif
}

}
