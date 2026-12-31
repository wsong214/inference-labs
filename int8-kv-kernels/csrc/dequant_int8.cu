#include <torch/extension.h>
#include <cuda_fp16.h>
#include <stdint.h>

__global__ void dequant_int8_kernel(
    const int8_t* __restrict__ q,
    const __half* __restrict__ scales,
    __half* __restrict__ out,
    int n_rows,
    int D
) {
    int row = blockIdx.x;
    if (row >= n_rows) {
        return;
    }
    float scale = __half2float(scales[row]);
    const int8_t* src = q + row * D;
    __half* dst = out + row * D;
    int vec = D / 16;
    const bool src_aligned = (reinterpret_cast<uintptr_t>(src) & 15) == 0;
    const bool dst_aligned = (reinterpret_cast<uintptr_t>(dst) & 15) == 0;
    if ((D % 16) == 0 && src_aligned && dst_aligned) {
        const int4* src4 = reinterpret_cast<const int4*>(src);
        int4* dst4 = reinterpret_cast<int4*>(dst);
        for (int i = threadIdx.x; i < vec; i += blockDim.x) {
            int4 packed = src4[i];
            const int8_t* bytes = reinterpret_cast<const int8_t*>(&packed);
            alignas(16) __half tmp[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                tmp[j] = __float2half(static_cast<float>(bytes[j]) * scale);
            }
            // 16 FP16 values are 32 bytes. One int4 store would write only half the row.
            dst4[2 * i] = *reinterpret_cast<const int4*>(tmp);
            dst4[2 * i + 1] = *reinterpret_cast<const int4*>(tmp + 8);
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            dst[i] = __float2half(static_cast<float>(src[i]) * scale);
        }
    }
}

torch::Tensor dequant_int8_cuda(torch::Tensor quantized, torch::Tensor scales) {
    TORCH_CHECK(quantized.is_cuda(), "quantized must be CUDA");
    TORCH_CHECK(scales.is_cuda(), "scales must be CUDA");
    TORCH_CHECK(quantized.dtype() == torch::kInt8, "quantized must be int8");
    TORCH_CHECK(scales.dtype() == torch::kFloat16, "scales must be float16");
    auto q = quantized.contiguous();
    auto s = scales.contiguous();
    if (s.dim() == q.dim() && s.size(-1) == 1) {
        s = s.squeeze(-1);
    }
    TORCH_CHECK(s.numel() == q.numel() / q.size(-1), "one scale per row");
    auto out = torch::empty(q.sizes(), q.options().dtype(torch::kFloat16));
    int D = q.size(-1);
    int n_rows = q.numel() / D;
    int threads = D >= 128 ? 128 : 64;
    dequant_int8_kernel<<<n_rows, threads>>>(
        q.data_ptr<int8_t>(),
        reinterpret_cast<const __half*>(s.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        n_rows,
        D
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dequant_int8", &dequant_int8_cuda, "INT8 row dequant to FP16");
}
