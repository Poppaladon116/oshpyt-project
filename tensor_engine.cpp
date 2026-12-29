#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#ifdef _WIN32
  #define OSHPYT_EXPORT __declspec(dllexport)
#else
  #define OSHPYT_EXPORT __attribute__((visibility("default")))
#endif

#if !defined(_MSC_VER) && !defined(__restrict)
  #define __restrict __restrict__
#endif

extern "C" {
OSHPYT_EXPORT void oshpyt_add(float* A, const float* B, int size) {
    if (A == nullptr || B == nullptr || size <= 0) {
        return;
    }

    #pragma omp parallel for if(size > 32768)
    for (int i = 0; i < size; i++) {
        A[i] += B[i];
    }
}
    
OSHPYT_EXPORT
void oshpyt_init() {
    printf("OSHPYT: CPU Engine v2.1 Active.\n");
}

OSHPYT_EXPORT
float* oshpyt_malloc(int total_elements) {
    if (total_elements <= 0) {
        return nullptr;
    }

    return static_cast<float*>(
        calloc(static_cast<size_t>(total_elements), sizeof(float))
    );
}

OSHPYT_EXPORT
void oshpyt_free(void* ptr) {
    if (ptr != nullptr) {
        free(ptr);
    }
}

OSHPYT_EXPORT
void oshpyt_zero(float* data, int size) {
    if (data != nullptr && size > 0) {
        memset(
            data,
            0,
            static_cast<size_t>(size) * sizeof(float)
        );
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
        data[index] = value;
    }
}

OSHPYT_EXPORT
void oshpyt_upload(
    const float* host_ptr,
    float* engine_ptr,
    int size
) {
    if (host_ptr != nullptr && engine_ptr != nullptr && size > 0) {
        memcpy(
            engine_ptr,
            host_ptr,
            static_cast<size_t>(size) * sizeof(float)
        );
    }
}

OSHPYT_EXPORT
void oshpyt_download(
    const float* engine_ptr,
    float* host_ptr,
    int size
) {
    if (engine_ptr != nullptr && host_ptr != nullptr && size > 0) {
        memcpy(
            host_ptr,
            engine_ptr,
            static_cast<size_t>(size) * sizeof(float)
        );
    }
}

/*
 * C[m, n] = A[m, k] x B[k, n]
 * Uses cache-friendly i-k-j order for contiguous AVX2 vectorization.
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
    if (
        A == nullptr ||
        B == nullptr ||
        C == nullptr ||
        m <= 0 ||
        n <= 0 ||
        k <= 0
    ) {
        return;
    }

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
    if (
        grad_output == nullptr ||
        weights == nullptr ||
        grad_input == nullptr ||
        m <= 0 ||
        n <= 0 ||
        k <= 0
    ) {
        return;
    }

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
}

/*
 * gradWeights[k, n] = input[m, k]^T x gradOutput[m, n]
 * Uses cache-friendly k-m-n order for contiguous AVX2 accumulation.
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
    if (
        input == nullptr ||
        grad_output == nullptr ||
        grad_weights == nullptr ||
        m <= 0 ||
        n <= 0 ||
        k <= 0
    ) {
        return;
    }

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
}

OSHPYT_EXPORT
void launch_sgd(
    float* weights,
    const float* gradients,
    int size,
    float learning_rate
) {
    if (
        weights == nullptr ||
        gradients == nullptr ||
        size <= 0 ||
        !isfinite(learning_rate)
    ) {
        return;
    }

    #pragma omp parallel for
    for (int index = 0; index < size; index++) {
        weights[index] -= learning_rate * gradients[index];
    }
}

/*
 * Leaky ReLU:
 * output = input              when input > 0
 * output = 0.01 * input       when input <= 0
 */
OSHPYT_EXPORT
void oshpyt_relu(float* data, int size) {
    if (data == nullptr || size <= 0) {
        return;
    }

    constexpr float NEGATIVE_SLOPE = 0.01f;

    #pragma omp parallel for if(size > 32768)
    for (int index = 0; index < size; index++) {
        if (data[index] <= 0.0f) {
            data[index] *= NEGATIVE_SLOPE;
        }
    }
}

/*
 * In-place gradient update for Leaky ReLU.
 *
 * activation must contain the forward output AFTER oshpyt_relu().
 * For output > 0: derivative is 1.0
 * For output <= 0: derivative is 0.01
 */
OSHPYT_EXPORT
void oshpyt_relu_backward(
    const float* activation,
    float* gradient,
    int size
) {
    if (activation == nullptr || gradient == nullptr || size <= 0) {
        return;
    }

    constexpr float NEGATIVE_SLOPE = 0.01f;

    #pragma omp parallel for if(size > 32768)
    for (int index = 0; index < size; index++) {
        gradient[index] *=
            activation[index] > 0.0f ? 1.0f : NEGATIVE_SLOPE;
    }
}

OSHPYT_EXPORT
void oshpyt_scale(float* data, int size, float factor) {
    if (data == nullptr || size <= 0 || !isfinite(factor)) {
        return;
    }

    #pragma omp parallel for if(size > 32768)
    for (int index = 0; index < size; index++) {
        data[index] *= factor;
    }
}

OSHPYT_EXPORT
void oshpyt_copy(const float* src, float* dst, int size) {
    if (src == nullptr || dst == nullptr || size <= 0 || src == dst) {
        return;
    }

    memcpy(dst, src, static_cast<size_t>(size) * sizeof(float));
}

OSHPYT_EXPORT
void oshpyt_transpose(const float* src, float* dst, int rows, int cols) {
    if (src == nullptr || dst == nullptr || rows <= 0 || cols <= 0) {
        return;
    }

    #pragma omp parallel for if(rows * cols > 32768)
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
}

OSHPYT_EXPORT
void oshpyt_causal_mask(float* scores, int rows, int cols) {
    if (scores == nullptr || rows <= 0 || cols <= 0) {
        return;
    }

    #pragma omp parallel for if(rows * cols > 32768)
    for (int r = 0; r < rows; r++) {
        for (int c = r + 1; c < cols; c++) {
            scores[r * cols + c] = -1e9f;
        }
    }
}

OSHPYT_EXPORT
void oshpyt_row_softmax(float* data, int rows, int cols) {
    if (data == nullptr || rows <= 0 || cols <= 0) {
        return;
    }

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
}

OSHPYT_EXPORT
void oshpyt_softmax(float* data, int size) {
    if (data == nullptr || size <= 0) {
        return;
    }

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
        const float uniform_probability =
            1.0f / static_cast<float>(size);

        for (int index = 0; index < size; index++) {
            data[index] = uniform_probability;
        }

        return;
    }

    for (int index = 0; index < size; index++) {
        data[index] /= sum;
    }
}

OSHPYT_EXPORT
void oshpyt_sub(float* A, const float* B, int size) {
    if (A == nullptr || B == nullptr || size <= 0) {
        return;
    }

    #pragma omp parallel for if(size > 32768)
    for (int i = 0; i < size; i++) {
        A[i] -= B[i];
    }
}

OSHPYT_EXPORT
void oshpyt_mul(float* A, const float* B, int size) {
    if (A == nullptr || B == nullptr || size <= 0) {
        return;
    }

    #pragma omp parallel for if(size > 32768)
    for (int i = 0; i < size; i++) {
        A[i] *= B[i];
    }
}

OSHPYT_EXPORT
void oshpyt_gelu(float* data, int size) {
    if (data == nullptr || size <= 0) {
        return;
    }

    constexpr float SQRT_2_OVER_PI = 0.7978845608f;
    constexpr float GELU_COEFF = 0.044715f;

    #pragma omp parallel for if(size > 16384)
    for (int i = 0; i < size; i++) {
        const float x = data[i];
        const float x3 = x * x * x;
        const float u = SQRT_2_OVER_PI * (x + GELU_COEFF * x3);
        data[i] = 0.5f * x * (1.0f + tanhf(u));
    }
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

    for (int r = 0; r < rows; r++) {
        memcpy(
            dst + r * dst_cols,
            src + r * src_cols + col_offset,
            static_cast<size_t>(dst_cols) * sizeof(float)
        );
    }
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

    for (int r = 0; r < rows; r++) {
        memcpy(
            dst + r * dst_cols + col_offset,
            src + r * src_cols,
            static_cast<size_t>(src_cols) * sizeof(float)
        );
    }
}

OSHPYT_EXPORT
float oshpyt_sum_sq(const float* data, int size) {
    if (!data || size <= 0) {
        return 0.0f;
    }

    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        const double v = static_cast<double>(data[i]);
        sum += v * v;
    }
    return static_cast<float>(sum);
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
}

}