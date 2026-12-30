// Modified by the basalt-gb10 contributors.
// tests/kernels/gdn_seg_split_parity.cpp - dec_gdn_gates, then dec_gdn_rec_seg_split (split kernel per segment, then
// the norm), against dec_gdn_rec_seg (a cluster per head) bitwise: h, gates, betas, the raw qkv channels, y, y16 and the q8_1 rows, over
// segment mixes up to the batch window's 16 rows, with and without SegDst, both widths and both output gates, the
// norm in place (a.o == a.y), and tree segments (a parent per row).  dec_gdn_rec_seg is itself bitwise to dec_gdn_rec per segment (dec_gdn_parity).
// Exit 77 without a GPU.
#include "basalt/kernels/gdn_window.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

std::mt19937 rng(7);
std::normal_distribution<float> nd(0.f, 1.f);
cudaStream_t S0;
int fails = 0;

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
std::vector<float> randn(size_t n, float sd) {
    std::vector<float> v(n);
    for (auto& x : v) x = sd * nd(rng);
    return v;
}
std::vector<uint16_t> randbf(size_t n, float sd) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const float f = sd * nd(rng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        x = (uint16_t) (u >> 16);
    }
    return v;
}
void* zeros(size_t bytes) {
    void* d = nullptr;
    cudaMalloc(&d, bytes);
    cudaMemset(d, 0xff, bytes);   // unwritten bytes compare too
    return d;
}
bool same(const char* what, const void* a, const void* b, size_t bytes) {
    std::vector<unsigned char> x(bytes), y(bytes);
    cudaStreamSynchronize(S0);
    cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost);
    size_t d = 0;
    for (size_t i = 0; i < bytes; ++i) d += x[i] != y[i];
    if (d) std::printf("  %s: %zu bytes differ\n", what, d);
    return d == 0;
}

struct Geo {
    int n_embd, h_k, h_v;
};

void run(const Geo& g, const std::vector<int>& seg, bool use_dst, GdnGate gate, bool in_place, bool tree = false) {
    const int SS = 128, C = 2 * g.h_k * SS + g.h_v * SS, VD = g.h_v * SS, E = g.n_embd;
    int rows = 0, max_n = 0;
    for (int n : seg) { rows += n; max_n = std::max(max_n, n); }
    const size_t sf = (size_t) SS * g.h_v * SS + (size_t) C * 3;
    std::vector<float*> states;
    std::vector<int32_t*> parents;
    std::vector<SegRow> first;
    for (size_t k = 0, r0 = 0; k < seg.size(); r0 += seg[k++]) {
        states.push_back(up(randn(sf, 0.05f)));
        int32_t* par = nullptr;
        if (tree) {   // node i's parent: one of the nodes before it
            std::vector<int32_t> p(seg[k]);
            for (int i = 0; i < seg[k]; ++i) p[i] = i == 0 ? -1 : (int32_t) (rng() % i);
            parents.push_back(par = up(p));
        }
        first.push_back(SegRow{states.back(), (int32_t) r0, 0, seg[k], seg[k], (int32_t) k, 0, par});
    }
    SegRow* d_rows = up(first);
    DecRecArgs a;
    a.qkv = up(randn((size_t) rows * C, 1.f));
    a.conv_w = up(randn((size_t) C * 4, 0.5f));
    a.x = up(randn((size_t) rows * E, 1.f));
    const std::vector<uint16_t> wa = randbf((size_t) g.h_v * E, 0.02f), wb = randbf((size_t) g.h_v * E, 0.02f);
    a.w_alpha = up(wa);
    a.w_beta = up(wb);
    a.dt = up(randn(g.h_v, 0.5f));
    a.ssm_a = up(randn(g.h_v, 0.5f));
    a.z = up(randn((size_t) rows * VD, 1.f));
    a.gamma = up(randn(SS, 1.f));
    a.C = C; a.n_embd = E; a.h_k = g.h_k; a.h_v = g.h_v; a.eps = 1e-6f; a.gate_act = gate;
    // one set of outputs per path
    struct Out {
        float *h, *gate, *beta, *y, *o, *qkv;
        uint16_t* y16;
        void* yq;
    } o[2];
    const size_t yq_bytes = (size_t) rows * (VD / 32) * 36;
    for (Out& x : o) {
        x.h = (float*) zeros((size_t) 2 * kDecMaxT * C * 4);
        x.gate = (float*) zeros((size_t) 2 * kDecMaxT * g.h_v * 4);
        x.beta = (float*) zeros((size_t) 2 * kDecMaxT * g.h_v * 4);
        x.qkv = (float*) zeros((size_t) 2 * kDecMaxT * C * 4);
        x.y = (float*) zeros((size_t) rows * VD * 4);
        x.o = in_place ? x.y : (float*) zeros((size_t) rows * VD * 4);
        x.y16 = (uint16_t*) zeros((size_t) rows * VD * 2);
        x.yq = zeros(yq_bytes);
    }
    // with SegDst, segment k's rows go to its own stretch (row 2 k kDecMaxT / seg size .. ) of each buffer
    std::vector<SegDst> dh[2];
    SegDst* dd[2] = {nullptr, nullptr};
    float* gates = (float*) zeros((size_t) 2 * rows * g.h_v * 4);
    for (int p = 0; p < 2; ++p) {
        if (!use_dst) continue;
        for (size_t k = 0; k < seg.size(); ++k) {
            const size_t r = k * (2 * kDecMaxT / seg.size());
            dh[p].push_back(SegDst{o[p].qkv + r * C, o[p].h + r * C, o[p].gate + r * g.h_v, o[p].beta + r * g.h_v});
        }
        dd[p] = up(dh[p]);
    }
    for (int p = 0; p < 2; ++p) {
        DecRecArgs b = a;
        b.h = o[p].h; b.gate = o[p].gate; b.beta = o[p].beta; b.y = o[p].y; b.y16 = o[p].y16; b.yq = o[p].yq;
        if (p == 0) dec_gdn_rec_seg(b, d_rows, 0, (int) seg.size(), max_n, S0, dd[0]);
        else {
            b.o = o[p].o;
            dec_gdn_gates(b, rows, gates, S0);
            dec_gdn_rec_seg_split(b, d_rows, 0, (int) seg.size(), max_n, rows, S0, dd[1], 0, 0, gates);
        }
    }
    bool ok = cudaStreamSynchronize(S0) == cudaSuccess;
    for (int p = 1; p < 2; ++p) {
    ok = same("h", o[0].h, o[p].h, (size_t) 2 * kDecMaxT * C * 4) && ok;
    ok = same("gate", o[0].gate, o[p].gate, (size_t) 2 * kDecMaxT * g.h_v * 4) && ok;
    ok = same("beta", o[0].beta, o[p].beta, (size_t) 2 * kDecMaxT * g.h_v * 4) && ok;
    ok = same("qkv", o[0].qkv, o[p].qkv, (size_t) 2 * kDecMaxT * C * 4) && ok;
    ok = same("y", o[0].y, o[p].y, (size_t) rows * VD * 4) && ok;
    ok = same("y16", o[0].y16, o[p].y16, (size_t) rows * VD * 2) && ok;
    ok = same("yq", o[0].yq, o[p].yq, yq_bytes) && ok;
    }
    std::printf("n_embd %d segments", E);
    for (int n : seg) std::printf(" %d", n);
    std::printf("%s%s%s%s: %s\n", use_dst ? ", dst" : "", gate == GdnGate::Silu ? ", silu" : "", in_place ? ", in place" : "",
                tree ? ", tree" : "", ok ? "bitwise" : "FAIL");
    if (!ok) ++fails;
    for (float* p : states) cudaFree(p);
    for (int32_t* p : parents) cudaFree(p);
    for (const void* p : {(const void*) d_rows, (const void*) a.qkv, (const void*) a.conv_w, (const void*) a.x, (const void*) a.w_alpha,
                          (const void*) a.w_beta, (const void*) a.dt, (const void*) a.ssm_a, (const void*) a.z, (const void*) a.gamma,
                          (const void*) dd[0], (const void*) dd[1], (const void*) gates})
        cudaFree(const_cast<void*>(p));
    for (Out& x : o) {
        for (void* p : {(void*) x.h, (void*) x.gate, (void*) x.beta, (void*) x.qkv, (void*) x.y, (void*) x.y16, x.yq}) cudaFree(p);
        if (!in_place) cudaFree(x.o);
    }
}

// A window that replays pending rows itself against one whose state had them committed first: outputs and the written
// state bitwise, and gdn_defer_rows against gdn_commit_layers' conv history.  `pend`: pending rows per segment.
void run_pending(const Geo& g, const std::vector<int>& seg, const std::vector<int>& pend, bool write) {
    const int SS = 128, C = 2 * g.h_k * SS + g.h_v * SS, VD = g.h_v * SS, E = g.n_embd, L = 2;
    int rows = 0, max_n = 0;
    for (int n : seg) { rows += n; max_n = std::max(max_n, n); }
    const size_t sf = (size_t) SS * g.h_v * SS + (size_t) C * 3, pr = (size_t) L * kPendRows;
    std::vector<SegRow> first[2];
    std::vector<SegPend> pt;
    std::vector<SegDefer> df;
    std::vector<void*> mem;
    const auto keep = [&](auto* p) { mem.push_back((void*) p); return p; };
    for (size_t k = 0, r0 = 0; k < seg.size(); r0 += seg[k++]) {
        const std::vector<float> st = randn(L * sf, 0.05f);
        float* s0 = keep(up(st));
        float* s1 = keep(up(st));
        // the source window's rows, then their two ways into the state
        float *sh = keep(up(randn(pr * C, 0.1f))), *sq = keep(up(randn(pr * C, 1.f)));
        std::vector<float> hg = randn(pr * g.h_v, 0.05f), hb = randn(pr * g.h_v, 0.3f);
        for (float& v : hg) v = -std::fabs(v);
        for (float& v : hb) v = std::fabs(v);
        float *sg = keep(up(hg)), *sb = keep(up(hb));
        float *ph = keep((float*) zeros(pr * C * 4)), *pg = keep((float*) zeros(pr * g.h_v * 4)), *pb = keep((float*) zeros(pr * g.h_v * 4));
        int32_t* nk = keep(up(std::vector<int32_t>{pend[k]}));
        GdnCommitLayers c;
        c.state = s0; c.h = sh; c.qkv = sq; c.gate = sg; c.beta = sb;
        c.state_stride = sf; c.h_stride = (size_t) kPendRows * C; c.gb_stride = (size_t) kPendRows * g.h_v;
        c.C = C; c.h_k = g.h_k; c.h_v = g.h_v; c.n_layers = L; c.n_keep = nk;
        gdn_commit_layers(c, S0, 32, std::max(1, pend[k]));
        const int a = pend[k] / 2;   // put aside in two parts, as two windows would
        SegDefer d;
        d.state = s1; d.qkv = sq; d.src_h = sh; d.src_gate = sg; d.src_beta = sb; d.h = ph; d.gate = pg; d.beta = pb; d.n = a;
        SegDefer e = d;
        e.qkv += (size_t) a * C; e.src_h += (size_t) a * C; e.src_gate += (size_t) a * g.h_v; e.src_beta += (size_t) a * g.h_v;
        e.h += (size_t) a * C; e.gate += (size_t) a * g.h_v; e.beta += (size_t) a * g.h_v; e.n = pend[k] - a;
        df.push_back(d);
        df.push_back(e);
        first[0].push_back(SegRow{s0, (int32_t) r0, 0, seg[k], seg[k], (int32_t) k, 0, nullptr});
        first[1].push_back(SegRow{s1, (int32_t) r0, 0, seg[k], seg[k], (int32_t) k, 0, nullptr});
        pt.push_back(SegPend{ph, pg, pb, pend[k], write ? 1 : 0});
    }
    for (int part = 0; part < 2; ++part) {
        std::vector<SegDefer> one;
        for (size_t k = 0; k < seg.size(); ++k) one.push_back(df[2 * k + part]);
        gdn_defer_rows(keep(up(one)), (int) one.size(), L, sf, kPendRows, C, g.h_k, g.h_v, S0);
    }
    const SegPend* d_pend = keep(up(pt));
    DecRecArgs a;
    a.qkv = keep(up(randn((size_t) rows * C, 1.f)));
    a.conv_w = keep(up(randn((size_t) C * 4, 0.5f)));
    a.x = keep(up(randn((size_t) rows * E, 1.f)));
    a.w_alpha = keep(up(randbf((size_t) g.h_v * E, 0.02f)));
    a.w_beta = keep(up(randbf((size_t) g.h_v * E, 0.02f)));
    a.dt = keep(up(randn(g.h_v, 0.5f)));
    a.ssm_a = keep(up(randn(g.h_v, 0.5f)));
    a.z = keep(up(randn((size_t) rows * VD, 1.f)));
    a.gamma = keep(up(randn(SS, 1.f)));
    a.C = C; a.n_embd = E; a.h_k = g.h_k; a.h_v = g.h_v; a.eps = 1e-6f; a.gate_act = GdnGate::Silu;
    a.single_in_place = true;
    float* gates = keep((float*) zeros((size_t) 2 * rows * g.h_v * 4));
    dec_gdn_gates(a, rows, gates, S0);
    const size_t yq_bytes = (size_t) rows * (VD / 32) * 36;
    bool ok = true;
    for (int l = 0; l < L; ++l) {
        float* y[2];
        void* yq[2];
        for (int p = 0; p < 2; ++p) {
            DecRecArgs b = a;
            b.h = keep((float*) zeros((size_t) rows * C * 4));
            b.gate = keep((float*) zeros((size_t) rows * g.h_v * 4));
            b.beta = keep((float*) zeros((size_t) rows * g.h_v * 4));
            b.y = b.o = y[p] = keep((float*) zeros((size_t) rows * VD * 4));
            b.yq = yq[p] = keep(zeros(yq_bytes));
            dec_gdn_rec_seg_split(b, keep(up(first[p])), (size_t) l * sf, (int) seg.size(), max_n, rows, S0, nullptr, 0, 0, gates,
                                  p ? d_pend : nullptr, (size_t) l * kPendRows * C, (size_t) l * kPendRows * g.h_v);
        }
        ok = same("y", y[0], y[1], (size_t) rows * VD * 4) && ok;
        ok = same("yq", yq[0], yq[1], yq_bytes) && ok;
    }
    for (size_t k = 0; k < seg.size(); ++k) {
        for (int l = 0; l < L; ++l) {
            const size_t at = (size_t) l * sf, hist = (size_t) SS * g.h_v * SS;
            if (write || seg[k] == 1) ok = same("state", first[0][k].gdn + at, first[1][k].gdn + at, hist * 4) && ok;
            ok = same("conv history", first[0][k].gdn + at + hist, first[1][k].gdn + at + hist, (size_t) C * 3 * 4) && ok;
        }
        if (!write && seg[k] != 1) {   // the fold every other reader runs
            GdnCommitLayers c;
            c.state = first[1][k].gdn; c.h = pt[k].h; c.gate = pt[k].gate; c.beta = pt[k].beta;
            c.state_stride = sf; c.h_stride = (size_t) kPendRows * C; c.gb_stride = (size_t) kPendRows * g.h_v;
            c.C = C; c.h_k = g.h_k; c.h_v = g.h_v; c.n_layers = L; c.state_only = 1;
            c.n_keep = keep(up(std::vector<int32_t>{pend[k]}));
            gdn_commit_layers(c, S0, 64, std::max(1, pend[k]));
            ok = same("folded state", first[0][k].gdn, first[1][k].gdn, L * sf * 4) && ok;
        }
    }
    std::printf("n_embd %d pending", E);
    for (size_t k = 0; k < seg.size(); ++k) std::printf(" %d+%d", pend[k], seg[k]);
    std::printf("%s: %s\n", write ? ", written" : "", ok ? "bitwise" : "FAIL");
    if (!ok) ++fails;
    cudaStreamSynchronize(S0);
    for (void* p : mem) cudaFree(p);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    cudaStreamCreate(&S0);
    const Geo big{5120, 16, 48}, small{2560, 16, 32};
    const std::vector<std::vector<int>> mixes = {{1, 1}, {5, 3}, {8, 8}, {2, 14}, {16}, {4, 4, 4}, {9, 7}};
    for (const Geo& g : {big, small})
        for (const auto& m : mixes) run(g, m, false, GdnGate::Sigmoid, false);
    for (const auto& m : mixes) run(big, m, true, GdnGate::Silu, true);
    run(small, {6, 3}, true, GdnGate::Sigmoid, true);
    for (const auto& m : mixes) run(big, m, true, GdnGate::Silu, true, true);
    run(small, {8, 5, 3}, false, GdnGate::Sigmoid, false, true);
    for (const Geo& g : {big, small})
        for (const bool w : {false, true}) {
            run_pending(g, {3, 5}, {4, 7}, w);
            run_pending(g, {2, 4, 3, 1}, {0, 16, 9, 5}, w);
            run_pending(g, {9, 7}, {1, 12}, w);
        }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
