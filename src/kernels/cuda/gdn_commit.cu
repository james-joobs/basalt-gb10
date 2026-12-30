// Modified by the basalt-gb10 contributors.
// src/kernels/cuda/gdn_commit.cu - the plain GDN commit: see include/basalt/kernels/gdn_window.hpp.
#include "basalt/kernels/gdn_commit.cuh"

#include <cuda_runtime.h>

#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

using namespace gdn_dev;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

__global__ void gdn_conv_commit_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int C,
                                       const int32_t* __restrict__ n_keep) {
    gdn_conv_commit_n(hist, qkv, C, *n_keep, blockIdx.x * blockDim.x + threadIdx.x);
}

template <int MAXT>
__global__ void __launch_bounds__(32 * RG) gdn_commit_layers_pipe_kernel(GdnCommitLayers a, int conv_blocks) {
    const int n = min(*a.n_keep, MAXT);
    if (n <= 0) return;
    commit_layers_body<MAXT>(a, n, conv_blocks);
}

// block x: 256 channels of layer x / per_layer of segment y
__global__ void __launch_bounds__(256) gdn_defer_kernel(const SegDefer* segs, size_t state_stride, int src_rows, int C, int h_k,
                                                        int h_v, int per_layer) {
    const SegDefer d = segs[blockIdx.y];
    if (d.n <= 0) return;
    const int l = blockIdx.x / per_layer, c = (blockIdx.x % per_layer) * 256 + threadIdx.x;
    const size_t so = (size_t) l * src_rows, po = (size_t) l * kPendRows;
    gdn_conv_commit_n(d.state + (size_t) l * state_stride + (size_t) S * h_v * S, d.qkv + so * C, C, d.n, c);
    if (d.h == nullptr) return;
    if (c >= S * h_k && c < C)   // the replay reads k and v
        for (int t = 0; t < d.n; ++t) d.h[(po + t) * C + c] = d.src_h[(so + t) * C + c];
    if (c < h_v)
        for (int t = 0; t < d.n; ++t) {
            d.gate[(po + t) * h_v + c] = d.src_gate[(so + t) * h_v + c];
            d.beta[(po + t) * h_v + c] = d.src_beta[(so + t) * h_v + c];
        }
}

}  // namespace

void gdn_defer_rows(const SegDefer* segs, int S, int n_layers, size_t state_stride, int src_rows, int C, int h_k, int h_v,
                    void* stream) {
    if (S <= 0 || n_layers <= 0) return;
    const int per_layer = (C + 255) / 256;
    gdn_defer_kernel<<<dim3((unsigned) (per_layer * n_layers), (unsigned) S), 256, 0, (cudaStream_t) stream>>>(
        segs, state_stride, src_rows, C, h_k, h_v, per_layer);
    check("gdn_defer_rows");
}

void gdn_commit_layers(const GdnCommitLayers& a, void* stream, int blocks, int max_n) {
    if (a.n_layers <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    const dim3 grid((unsigned) (blocks > 0 ? blocks : 1)), block(32, RG);
    // three sizes only: the rows a solo verifier can keep, the segmented kernels' rows, and a wide window's
    if (max_n <= 8) gdn_commit_layers_pipe_kernel<8><<<grid, block, 0, (cudaStream_t) stream>>>(a, conv_blocks);
    else if (max_n <= kSegMaxT) gdn_commit_layers_pipe_kernel<kSegMaxT><<<grid, block, 0, (cudaStream_t) stream>>>(a, conv_blocks);
    else gdn_commit_layers_pipe_kernel<kRecBlockRows><<<grid, block, 0, (cudaStream_t) stream>>>(a, conv_blocks);
    check("gdn_commit_layers");
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    gdn_conv_commit_kernel<<<(unsigned) ((channels + 255) / 256), 256, 0, (cudaStream_t) stream>>>(history, qkv,
                                                                                                 channels, n_keep);
    check("gdn_conv_commit");
}

}  // namespace basalt::kernels
